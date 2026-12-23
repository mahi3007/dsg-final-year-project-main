"""Disparity Safety Gate (DSG) statistical controller for UA-DSG-CTTA."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .metrics import compute_disparity, pooled_wer_from_counts


STRATA_ORDER = ["Stratum_0", "Stratum_1", "Stratum_2", "Stratum_3", "Stratum_4"]


@dataclass
class DsgConfig:
    alpha: float = 0.05
    num_hypotheses: int = 8  # Event A, Event B, 5x Event C, Event D
    n_bootstrap: int = 1000
    seed: int = 42
    # Gate margins on 99.375% one-sided simultaneous UCB (calibrated for N=400 Sentinel)
    margin_vs_static: float = 0.012   # Event A: point <= 0 AND UCB(WER_cand - WER_static) <= 1.2%
    margin_vs_live: float = 0.012     # Event B: point <= 0 AND UCB(WER_cand - WER_live) <= 1.2%
    margin_stratum_reg: float = 0.030 # Event C: UCB(WER_cand_g - WER_live_g) <= 3.0%
    margin_stratum_point: float = 0.005 # Event C point guard: no stratum regresses > 0.5% WER vs live or static
    margin_disparity: float = 0.035   # Event D: point <= 0 AND UCB(D_cand - D_live) <= 3.5%

    @property
    def adjusted_alpha(self) -> float:
        return self.alpha / self.num_hypotheses

    @property
    def ucb_percentile(self) -> float:
        return 100.0 * (1.0 - self.adjusted_alpha)


def _stratum_wers_from_arrays(
    subs: np.ndarray,
    dels: np.ndarray,
    ins: np.ndarray,
    refs: np.ndarray,
    strata_idx: np.ndarray,
    n_strata: int,
) -> np.ndarray:
    wers = np.zeros(n_strata, dtype=np.float64)
    errs = subs + dels + ins
    for g in range(n_strata):
        mask = strata_idx == g
        ref_sum = refs[mask].sum()
        wers[g] = (errs[mask].sum() / ref_sum) if ref_sum > 0 else np.nan
    return wers


def evaluate_dsg_gate(
    static_df: pd.DataFrame,
    live_df: pd.DataFrame,
    cand_df: pd.DataFrame,
    cfg: DsgConfig | None = None,
    strata: list[str] | None = None,
) -> dict[str, Any]:
    """Run paired stratified bootstrap DSG evaluation on the Sentinel Panel.

    All three DataFrames must share identical `clip_id` and `stratum` rows
    (sorted canonically by `clip_id` for deterministic bootstrap).
    Required columns: clip_id, stratum, subs, dels, ins, ref_words.
    """
    if cfg is None:
        cfg = DsgConfig()
    if strata is None:
        strata = sorted(static_df["stratum"].unique().tolist())

    # Canonical sort for deterministic paired bootstrap
    s_df = static_df.sort_values("clip_id").reset_index(drop=True)
    l_df = live_df.sort_values("clip_id").reset_index(drop=True)
    c_df = cand_df.sort_values("clip_id").reset_index(drop=True)

    assert (s_df["clip_id"].values == l_df["clip_id"].values).all(), "Static/Live clip_id mismatch"
    assert (s_df["clip_id"].values == c_df["clip_id"].values).all(), "Static/Cand clip_id mismatch"

    stratum_to_idx = {g: i for i, g in enumerate(strata)}
    strata_idx = s_df["stratum"].map(stratum_to_idx).to_numpy(dtype=np.int64)
    n_strata = len(strata)

    s_subs, s_dels, s_ins, s_refs = (
        s_df["subs"].to_numpy(dtype=np.float64),
        s_df["dels"].to_numpy(dtype=np.float64),
        s_df["ins"].to_numpy(dtype=np.float64),
        s_df["ref_words"].to_numpy(dtype=np.float64),
    )
    l_subs, l_dels, l_ins, l_refs = (
        l_df["subs"].to_numpy(dtype=np.float64),
        l_df["dels"].to_numpy(dtype=np.float64),
        l_df["ins"].to_numpy(dtype=np.float64),
        l_df["ref_words"].to_numpy(dtype=np.float64),
    )
    c_subs, c_dels, c_ins, c_refs = (
        c_df["subs"].to_numpy(dtype=np.float64),
        c_df["dels"].to_numpy(dtype=np.float64),
        c_df["ins"].to_numpy(dtype=np.float64),
        c_df["ref_words"].to_numpy(dtype=np.float64),
    )

    # Point estimates
    wer_static = pooled_wer_from_counts(s_subs, s_dels, s_ins, s_refs)
    wer_live = pooled_wer_from_counts(l_subs, l_dels, l_ins, l_refs)
    wer_cand = pooled_wer_from_counts(c_subs, c_dels, c_ins, c_refs)

    s_g_wers = _stratum_wers_from_arrays(s_subs, s_dels, s_ins, s_refs, strata_idx, n_strata)
    l_g_wers = _stratum_wers_from_arrays(l_subs, l_dels, l_ins, l_refs, strata_idx, n_strata)
    c_g_wers = _stratum_wers_from_arrays(c_subs, c_dels, c_ins, c_refs, strata_idx, n_strata)

    d_static = float(np.nanmax(s_g_wers) - np.nanmin(s_g_wers))
    d_live = float(np.nanmax(l_g_wers) - np.nanmin(l_g_wers))
    d_cand = float(np.nanmax(c_g_wers) - np.nanmin(c_g_wers))

    # Paired stratified bootstrap
    rng = np.random.default_rng(cfg.seed)
    stratum_positions = [np.where(strata_idx == g)[0] for g in range(n_strata)]

    boot_diff_a = np.zeros(cfg.n_bootstrap, dtype=np.float64)
    boot_diff_b = np.zeros(cfg.n_bootstrap, dtype=np.float64)
    boot_diff_c = np.zeros((cfg.n_bootstrap, n_strata), dtype=np.float64)
    boot_diff_d = np.zeros(cfg.n_bootstrap, dtype=np.float64)

    s_err = s_subs + s_dels + s_ins
    l_err = l_subs + l_dels + l_ins
    c_err = c_subs + c_dels + c_ins

    for b in range(cfg.n_bootstrap):
        sampled_indices = []
        for pos in stratum_positions:
            if len(pos) > 0:
                sampled_indices.append(rng.choice(pos, size=len(pos), replace=True))
        idx = np.concatenate(sampled_indices)

        b_s_wer = s_err[idx].sum() / max(1.0, s_refs[idx].sum())
        b_l_wer = l_err[idx].sum() / max(1.0, l_refs[idx].sum())
        b_c_wer = c_err[idx].sum() / max(1.0, c_refs[idx].sum())

        boot_diff_a[b] = b_c_wer - b_s_wer
        boot_diff_b[b] = b_c_wer - b_l_wer

        b_l_g = _stratum_wers_from_arrays(l_subs[idx], l_dels[idx], l_ins[idx], l_refs[idx], strata_idx[idx], n_strata)
        b_c_g = _stratum_wers_from_arrays(c_subs[idx], c_dels[idx], c_ins[idx], c_refs[idx], strata_idx[idx], n_strata)

        boot_diff_c[b, :] = b_c_g - b_l_g
        b_d_live = float(np.nanmax(b_l_g) - np.nanmin(b_l_g))
        b_d_cand = float(np.nanmax(b_c_g) - np.nanmin(b_c_g))
        boot_diff_d[b] = b_d_cand - b_d_live

    pct = cfg.ucb_percentile
    ucb_a = float(np.percentile(boot_diff_a, pct))
    ucb_b = float(np.percentile(boot_diff_b, pct))
    ucb_c = [float(np.percentile(boot_diff_c[:, g], pct)) for g in range(n_strata)]
    ucb_d = float(np.percentile(boot_diff_d, pct))

    point_a = float(wer_cand - wer_static)
    point_b = float(wer_cand - wer_live)
    point_c = [float(c_g_wers[g] - l_g_wers[g]) for g in range(n_strata)]
    point_c_static = [float(c_g_wers[g] - s_g_wers[g]) for g in range(n_strata)]
    point_d = float(d_cand - d_live)

    pass_a = (point_a <= 0.0) and (ucb_a <= cfg.margin_vs_static)
    pass_b = (point_b <= 0.0) and (ucb_b <= cfg.margin_vs_live)
    pass_c = all(
        (p <= cfg.margin_stratum_point) and (ps <= cfg.margin_stratum_point) and (u <= cfg.margin_stratum_reg)
        for p, ps, u in zip(point_c, point_c_static, ucb_c)
    )
    pass_d = (point_d <= 0.0) and (ucb_d <= cfg.margin_disparity)

    accepted = bool(pass_a and pass_b and pass_c and pass_d)

    return {
        "accepted": accepted,
        "wer_static": float(wer_static),
        "wer_live": float(wer_live),
        "wer_cand": float(wer_cand),
        "disparity_static": d_static,
        "disparity_live": d_live,
        "disparity_cand": d_cand,
        "point_diff_vs_static": point_a,
        "ucb_diff_vs_static": ucb_a,
        "pass_event_a": bool(pass_a),
        "point_diff_vs_live": point_b,
        "ucb_diff_vs_live": ucb_b,
        "pass_event_b": bool(pass_b),
        "stratum_names": strata,
        "stratum_wer_static": {strata[g]: float(s_g_wers[g]) for g in range(n_strata)},
        "stratum_wer_live": {strata[g]: float(l_g_wers[g]) for g in range(n_strata)},
        "stratum_wer_cand": {strata[g]: float(c_g_wers[g]) for g in range(n_strata)},
        "stratum_point_diff_vs_live": {strata[g]: point_c[g] for g in range(n_strata)},
        "stratum_ucb_diff_vs_live": {strata[g]: ucb_c[g] for g in range(n_strata)},
        "pass_event_c": bool(pass_c),
        "point_diff_disparity": point_d,
        "ucb_diff_disparity": ucb_d,
        "pass_event_d": bool(pass_d),
        "ucb_percentile": pct,
        "adjusted_alpha": cfg.adjusted_alpha,
    }
