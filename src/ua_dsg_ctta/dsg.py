"""Conversation-clustered Disparity Safety Gate (DSG) with speaker-cluster sensitivity analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .metrics import (
    paired_conversation_cluster_bootstrap,
    paired_speaker_cluster_bootstrap,
    pooled_wer_from_counts,
    resolve_conv_col,
)


@dataclass
class DsgConfig:
    alpha: float = 0.05
    n_bootstrap: int = 2000
    seed: int = 42
    cluster_unit: str = "auto"  # "auto" -> conversation when conv_id/conversation_id is present; "conversation" strict
    include_speaker_sensitivity: bool = True
    margin_vs_static: float = 0.015
    margin_vs_live: float = 0.015
    margin_stratum_reg: float = 0.035
    margin_stratum_point: float = 0.006
    margin_worst_point: float = 0.006
    margin_best_point: float = 0.005
    margin_disparity: float = 0.035

    def num_hypotheses(self, n_strata: int) -> int:
        # Overall vs Static, Overall vs Live, n_strata vs Live, n_strata vs Static, Disparity vs Live
        return 2 + (2 * n_strata) + 1

    def adjusted_alpha(self, n_strata: int) -> float:
        return self.alpha / float(self.num_hypotheses(n_strata))

    def ucb_percentile(self, n_strata: int) -> float:
        return 100.0 * (1.0 - self.adjusted_alpha(n_strata))


def _stratum_wers_from_df(df: pd.DataFrame, strata: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for g in strata:
        gdf = df[df["stratum"] == g]
        out[g] = float(pooled_wer_from_counts(gdf["subs"], gdf["dels"], gdf["ins"], gdf["ref_words"]))
    return out


def _compute_boot_ucbs(
    boot: dict[str, Any],
    strata: list[str],
    pct: float,
) -> dict[str, Any]:
    """Compute Bonferroni-adjusted bootstrap UCBs for all DSG hypotheses from aligned replicates."""
    diff_a = boot["boot_overall"]["cand"] - boot["boot_overall"]["static"]
    diff_b = boot["boot_overall"]["cand"] - boot["boot_overall"]["live"]
    diff_d = boot["boot_disparity"]["cand"] - boot["boot_disparity"]["live"]
    diff_worst_live = boot["boot_worst"]["cand"] - boot["boot_worst"]["live"]
    diff_best_live = boot["boot_best"]["cand"] - boot["boot_best"]["live"]

    ucb_c_live: dict[str, float] = {}
    ucb_c_static: dict[str, float] = {}
    for i, g in enumerate(strata):
        d_cl = boot["boot_strata"]["cand"][:, i] - boot["boot_strata"]["live"][:, i]
        d_cs = boot["boot_strata"]["cand"][:, i] - boot["boot_strata"]["static"][:, i]
        ucb_c_live[g] = float(np.nanpercentile(d_cl, pct))
        ucb_c_static[g] = float(np.nanpercentile(d_cs, pct))

    return {
        "ucb_a": float(np.nanpercentile(diff_a, pct)),
        "ucb_b": float(np.nanpercentile(diff_b, pct)),
        "ucb_d": float(np.nanpercentile(diff_d, pct)),
        "ucb_worst_live": float(np.nanpercentile(diff_worst_live, pct)),
        "ucb_best_live": float(np.nanpercentile(diff_best_live, pct)),
        "ucb_c_live": ucb_c_live,
        "ucb_c_static": ucb_c_static,
    }


def evaluate_dsg_gate(
    static_df: pd.DataFrame,
    live_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    cfg: DsgConfig | None = None,
    strata: list[str] | None = None,
) -> dict[str, Any]:
    """Run paired conversation-cluster (primary) & speaker-cluster (sensitivity) DSG evaluation.

    All three DataFrames must contain ``clip_id``, ``speaker_id``, ``stratum``,
    ``subs``, ``dels``, ``ins``, and ``ref_words`` with identical aligned rows, and
    ``conv_id``/``conversation_id`` for EDACC conversation-level resampling.
    """
    if cfg is None:
        cfg = DsgConfig()
    if strata is None:
        strata = sorted(static_df["stratum"].astype(str).unique().tolist())

    s_df = static_df.sort_values("clip_id").reset_index(drop=True)
    l_df = live_df.sort_values("clip_id").reset_index(drop=True)
    c_df = cand_df.sort_values("clip_id").reset_index(drop=True)

    has_conv = all(resolve_conv_col(df) is not None for df in (s_df, l_df, c_df))
    if cfg.cluster_unit == "conversation":
        use_conv = True
    elif cfg.cluster_unit == "speaker":
        use_conv = False
    elif cfg.cluster_unit == "auto":
        use_conv = has_conv
    else:
        raise ValueError(f"Unsupported DsgConfig.cluster_unit={cfg.cluster_unit!r}")

    arm_map = {"static": s_df, "live": l_df, "cand": c_df}
    if use_conv:
        boot = paired_conversation_cluster_bootstrap(
            arm_map, strata=strata, n_bootstrap=cfg.n_bootstrap, seed=cfg.seed
        )
    else:
        boot = paired_speaker_cluster_bootstrap(
            arm_map, strata=strata, n_bootstrap=cfg.n_bootstrap, seed=cfg.seed
        )

    n_strata = len(strata)
    pct = cfg.ucb_percentile(n_strata)
    m_hyp = cfg.num_hypotheses(n_strata)
    adj_alpha = cfg.adjusted_alpha(n_strata)

    # Point estimates
    wer_static = float(pooled_wer_from_counts(s_df["subs"], s_df["dels"], s_df["ins"], s_df["ref_words"]))
    wer_live = float(pooled_wer_from_counts(l_df["subs"], l_df["dels"], l_df["ins"], l_df["ref_words"]))
    wer_cand = float(pooled_wer_from_counts(c_df["subs"], c_df["dels"], c_df["ins"], c_df["ref_words"]))

    s_g = _stratum_wers_from_df(s_df, strata)
    l_g = _stratum_wers_from_df(l_df, strata)
    c_g = _stratum_wers_from_df(c_df, strata)

    worst_static_g = max(s_g, key=s_g.get)
    best_static_g = min(s_g, key=s_g.get)
    worst_live_g = max(l_g, key=l_g.get)
    best_live_g = min(l_g, key=l_g.get)
    worst_static, best_static = s_g[worst_static_g], s_g[best_static_g]
    worst_live, best_live = l_g[worst_live_g], l_g[best_live_g]
    worst_cand, best_cand = max(c_g.values()), min(c_g.values())

    d_static = float(worst_static - best_static)
    d_live = float(worst_live - best_live)
    d_cand = float(worst_cand - best_cand)

    # Bootstrap UCBs from primary paired cluster replicates
    ucbs = _compute_boot_ucbs(boot, strata, pct)
    ucb_a = ucbs["ucb_a"]
    ucb_b = ucbs["ucb_b"]
    ucb_d = ucbs["ucb_d"]
    ucb_c_live = ucbs["ucb_c_live"]
    ucb_c_static = ucbs["ucb_c_static"]

    point_c_live = {g: float(c_g[g] - l_g[g]) for g in strata}
    point_c_static = {g: float(c_g[g] - s_g[g]) for g in strata}
    point_a = float(wer_cand - wer_static)
    point_b = float(wer_cand - wer_live)
    point_d = float(d_cand - d_live)
    point_worst_live = float(max(worst_cand - worst_live, c_g[worst_live_g] - l_g[worst_live_g]))
    point_worst_static = float(max(worst_cand - worst_static, c_g[worst_static_g] - s_g[worst_static_g]))
    point_best_live = float(max(best_cand - best_live, c_g[best_live_g] - l_g[best_live_g]))
    point_best_static = float(max(best_cand - best_static, c_g[best_static_g] - s_g[best_static_g]))

    pass_a = (point_a <= 0.0) and (ucb_a <= cfg.margin_vs_static)
    pass_b = (point_b <= 0.0) and (ucb_b <= cfg.margin_vs_live)
    pass_c_live = all(
        (point_c_live[g] <= cfg.margin_stratum_point) and (ucb_c_live[g] <= cfg.margin_stratum_reg)
        for g in strata
    )
    pass_c_static = all(
        (point_c_static[g] <= cfg.margin_stratum_point) and (ucb_c_static[g] <= cfg.margin_stratum_reg)
        for g in strata
    )
    pass_worst = (point_worst_live <= cfg.margin_worst_point) and (point_worst_static <= cfg.margin_worst_point)
    pass_best = (point_best_live <= cfg.margin_best_point) and (point_best_static <= cfg.margin_best_point)
    pass_d = (point_d <= 0.0) and (ucb_d <= cfg.margin_disparity)

    rejection_reasons: list[str] = []
    if not pass_a:
        rejection_reasons.append(f"EventA_overall_vs_static (pt={point_a:+.4f}, ucb={ucb_a:+.4f})")
    if not pass_b:
        rejection_reasons.append(f"EventB_overall_vs_live (pt={point_b:+.4f}, ucb={ucb_b:+.4f})")
    if not pass_c_live:
        bad = [g for g in strata if point_c_live[g] > cfg.margin_stratum_point or ucb_c_live[g] > cfg.margin_stratum_reg]
        rejection_reasons.append(f"EventC_stratum_vs_live ({bad})")
    if not pass_c_static:
        bad = [g for g in strata if point_c_static[g] > cfg.margin_stratum_point or ucb_c_static[g] > cfg.margin_stratum_reg]
        rejection_reasons.append(f"EventC_stratum_vs_static ({bad})")
    if not pass_worst:
        rejection_reasons.append(f"WorstGroup_regression (vs_live={point_worst_live:+.4f}, vs_static={point_worst_static:+.4f})")
    if not pass_best:
        rejection_reasons.append(f"BestGroup_degradation (vs_live={point_best_live:+.4f}, vs_static={point_best_static:+.4f})")
    if not pass_d:
        rejection_reasons.append(f"EventD_disparity_vs_live (pt={point_d:+.4f}, ucb={ucb_d:+.4f})")

    accepted = len(rejection_reasons) == 0

    # Secondary speaker-cluster sensitivity analysis when primary is conversation-clustered
    speaker_sensitivity: dict[str, Any] | None = None
    if use_conv and cfg.include_speaker_sensitivity and all("speaker_id" in df.columns for df in (s_df, l_df, c_df)):
        spk_boot = paired_speaker_cluster_bootstrap(
            arm_map, strata=strata, n_bootstrap=cfg.n_bootstrap, seed=cfg.seed
        )
        spk_ucbs = _compute_boot_ucbs(spk_boot, strata, pct)
        spk_pass_c_live = all(
            (point_c_live[g] <= cfg.margin_stratum_point) and (spk_ucbs["ucb_c_live"][g] <= cfg.margin_stratum_reg)
            for g in strata
        )
        spk_pass_c_static = all(
            (point_c_static[g] <= cfg.margin_stratum_point) and (spk_ucbs["ucb_c_static"][g] <= cfg.margin_stratum_reg)
            for g in strata
        )
        spk_accepted = (
            (point_a <= 0.0 and spk_ucbs["ucb_a"] <= cfg.margin_vs_static)
            and (point_b <= 0.0 and spk_ucbs["ucb_b"] <= cfg.margin_vs_live)
            and spk_pass_c_live
            and spk_pass_c_static
            and pass_worst
            and pass_best
            and (point_d <= 0.0 and spk_ucbs["ucb_d"] <= cfg.margin_disparity)
        )
        speaker_sensitivity = {
            "cluster_unit": "speaker",
            "stratum_speaker_counts": spk_boot["speaker_counts"],
            "ucb_diff_vs_static": spk_ucbs["ucb_a"],
            "ucb_diff_vs_live": spk_ucbs["ucb_b"],
            "ucb_diff_disparity": spk_ucbs["ucb_d"],
            "ucb_diff_worst_live": spk_ucbs["ucb_worst_live"],
            "ucb_diff_best_live": spk_ucbs["ucb_best_live"],
            "stratum_ucb_diff_vs_live": spk_ucbs["ucb_c_live"],
            "stratum_ucb_diff_vs_static": spk_ucbs["ucb_c_static"],
            "would_accept_speaker_cluster": bool(spk_accepted),
        }

    return {
        "accepted": bool(accepted),
        "cluster_unit": boot["cluster_unit"],
        "rejection_reasons": rejection_reasons,
        "wer_static": wer_static,
        "wer_live": wer_live,
        "wer_cand": wer_cand,
        "worst_group_static": float(worst_static),
        "worst_group_live": float(worst_live),
        "worst_group_cand": float(worst_cand),
        "best_group_static": float(best_static),
        "best_group_live": float(best_live),
        "best_group_cand": float(best_cand),
        "disparity_static": d_static,
        "disparity_live": d_live,
        "disparity_cand": d_cand,
        "point_diff_vs_static": point_a,
        "ucb_diff_vs_static": ucb_a,
        "pass_event_a": bool(pass_a),
        "point_diff_vs_live": point_b,
        "ucb_diff_vs_live": ucb_b,
        "pass_event_b": bool(pass_b),
        "point_diff_worst_live": point_worst_live,
        "point_diff_worst_static": point_worst_static,
        "ucb_diff_worst_live": ucbs["ucb_worst_live"],
        "point_diff_best_live": point_best_live,
        "point_diff_best_static": point_best_static,
        "ucb_diff_best_live": ucbs["ucb_best_live"],
        "stratum_names": strata,
        "total_conversations": boot.get("total_conversations", 0),
        "stratum_conversation_counts": boot.get("conversation_counts", {}),
        "stratum_conversation_block_counts": boot.get("conversation_block_counts", {}),
        "stratum_speaker_counts": boot["speaker_counts"],
        "stratum_clip_counts": boot["clip_counts"],
        "stratum_wer_static": s_g,
        "stratum_wer_live": l_g,
        "stratum_wer_cand": c_g,
        "stratum_point_diff_vs_live": point_c_live,
        "stratum_ucb_diff_vs_live": ucb_c_live,
        "stratum_point_diff_vs_static": point_c_static,
        "stratum_ucb_diff_vs_static": ucb_c_static,
        "pass_event_c": bool(pass_c_live and pass_c_static),
        "pass_event_c_live": bool(pass_c_live),
        "pass_event_c_static": bool(pass_c_static),
        "pass_worst_group": bool(pass_worst),
        "pass_best_group": bool(pass_best),
        "point_diff_disparity": point_d,
        "ucb_diff_disparity": ucb_d,
        "pass_event_d": bool(pass_d),
        "num_hypotheses": m_hyp,
        "ucb_percentile": pct,
        "adjusted_alpha": adj_alpha,
        "n_bootstrap": int(cfg.n_bootstrap),
        "speaker_sensitivity": speaker_sensitivity,
    }
