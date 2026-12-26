"""v2 Canary Safety Gate: m=15 UCB criteria, uniform sequential Bonferroni, and tail-stability diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ..metrics import (
    _aggregate_conversation_matrices,
    _compute_boot_metrics_from_group_matrices,
    _validate_aligned_arm_dfs,
    pooled_wer_from_counts,
    resolve_conv_col,
)


@dataclass
class V2DsgConfig:
    """Configuration for uniform sequential Bonferroni Canary gating."""

    alpha_seq: float = 0.05
    n_windows: int = 8
    n_seeds_experiment: int = 5
    error_control_scope: str = "per_trajectory"  # "per_trajectory" (online controller, 120) | "cross_seed_experiment" (research diagnostic, 600)
    gate_mode: str = "full_v2"                 # "full_v2" (m=15) | "wer_only" (m=2)
    n_bootstrap: int = 200_000                 # Locked for per_trajectory (120 hyp); cross_seed (600) uses 1,000,000
    seed: int = 42
    cluster_unit: str = "conversation"
    resampling_method: str = "unstratified_rejection"  # Primary: preserves mixed dyads; fallback sensitivity: "rarest_block"
    mc_indeterminacy_tol: float = 0.0002       # 0.02 pp borderline MC indeterminacy band -> triggers independent confirmation / fail-closed
    confirm_borderline_with_independent_seed: bool = True
    confirm_seed_offset: int = 10_007
    margin_vs_static: float = 0.015
    margin_vs_live: float = 0.015
    margin_stratum_reg: float = 0.035
    margin_stratum_point: float = 0.006
    margin_worst_point: float = 0.006
    margin_worst_live_ucb: float = 0.020
    margin_worst_static_ucb: float = 0.025
    margin_best_point: float = 0.005
    margin_best_live_ucb: float = 0.015
    margin_best_static_ucb: float = 0.015
    margin_disparity: float = 0.035

    def num_hypotheses_per_look(self, n_strata: int) -> int:
        if self.gate_mode == "wer_only":
            return 2
        if self.gate_mode == "full_v2":
            # 2 overall (static/live) + 2*K strata + 2 worst (live/static) + 2 best (live/static) + 1 disparity = 15 for K=4
            return 2 + (2 * n_strata) + 2 + 2 + 1
        raise ValueError(f"Unsupported gate_mode={self.gate_mode!r}")

    def total_family_hypotheses(self, n_strata: int) -> int:
        m = self.num_hypotheses_per_look(n_strata)
        if self.error_control_scope == "per_trajectory":
            return m * max(1, int(self.n_windows))
        if self.error_control_scope == "cross_seed_experiment":
            return m * max(1, int(self.n_windows)) * max(1, int(self.n_seeds_experiment))
        raise ValueError(f"Unsupported error_control_scope={self.error_control_scope!r}")

    def adjusted_alpha_per_look(self, n_strata: int) -> float:
        return float(self.alpha_seq) / float(self.total_family_hypotheses(n_strata))

    def adjusted_alpha_per_window(self, n_strata: int) -> float:
        return float(self.alpha_seq) / float(max(1, int(self.n_windows)))

    def ucb_percentile(self, n_strata: int) -> float:
        return 100.0 * (1.0 - self.adjusted_alpha_per_look(n_strata))

    def scope_role_disclosure(self) -> str:
        if self.error_control_scope == "per_trajectory":
            return (
                "Online per-deployment-trajectory controller rule (m * W hypotheses; "
                "does not combine independent research seeds into a single deployment family)."
            )
        return (
            "Research-level experiment-wide 5-seed diagnostic family (5 * m * W = 600 hypotheses; "
            "not used as the online controller rule and requires B >= 1,000,000 for extreme-tail precision)."
        )


def _assert_canary_only_inputs(
    *dfs: pd.DataFrame,
    forbidden_clip_ids: set[str] | None = None,
    forbidden_conv_ids: set[str] | None = None,
) -> None:
    """Architectural guard ensuring held-out / unseen test frames never enter gate evaluation."""
    forbidden_splits = {"test", "heldout", "test_heldout", "eval_heldout", "apptek_shortform", "stream"}
    forbidden_cols = (
        "heldout_wer",
        "counterfactual_wer",
        "retrospective_label",
        "is_useful_accept",
        "offline_audit_only",
        "delta_vs_live",
        "delta_vs_static",
    )
    for idx, df in enumerate(dfs):
        if "split" in df.columns:
            splits = {str(s).strip().lower() for s in df["split"].dropna().unique()}
            bad = splits & forbidden_splits
            if bad:
                raise PermissionError(
                    f"Gate boundary violation: input DataFrame #{idx} contains protected split(s) {sorted(bad)}"
                )
        for col in forbidden_cols:
            if col in df.columns:
                raise PermissionError(
                    f"Gate boundary violation: forbidden held-out column {col!r} present in Canary input"
                )
        if forbidden_clip_ids is not None and "clip_id" in df.columns:
            overlap = set(df["clip_id"].astype(str)) & forbidden_clip_ids
            if overlap:
                raise PermissionError(
                    f"Adversarial firewall violation: {len(overlap)} Held-Out clip_id(s) entered Canary gate!"
                )
        if forbidden_conv_ids is not None:
            conv_col = resolve_conv_col(df)
            if conv_col is not None:
                overlap_c = set(df[conv_col].astype(str)) & forbidden_conv_ids
                if overlap_c:
                    raise PermissionError(
                        f"Adversarial firewall violation: {len(overlap_c)} Held-Out conversation_id(s) entered Canary gate!"
                    )


def _chunked_paired_conversation_bootstrap(
    arm_dfs: dict[str, pd.DataFrame],
    strata: list[str],
    n_bootstrap: int,
    seed: int,
    chunk_size: int = 50_000,
    resampling_method: str = "unstratified_rejection",
    max_attempts_factor: int = 100,
) -> dict[str, Any]:
    """Memory-bounded paired whole-conversation bootstrap supporting up to 1M+ replicates.

    Primary method 'unstratified_rejection' draws N_conv whole conversations uniformly (1/N_conv),
    preserving mixed-stratum dyad memberships exactly while rejecting draws missing any stratum.
    Legacy 'rarest_block' assigns each conversation to its rarest stratum block (sensitivity only).
    """
    arm_names, ref_df, sorted_dfs, conv_col = _validate_aligned_arm_dfs(
        arm_dfs, require_conv=True, require_speaker=False
    )
    assert conv_col is not None
    n_strata = len(strata)
    conv_ids = sorted(ref_df[conv_col].astype(str).unique().tolist())
    n_conv = len(conv_ids)

    err_mats: dict[str, np.ndarray] = {}
    ref_mats: dict[str, np.ndarray] = {}
    for name in arm_names:
        err_mats[name], ref_mats[name] = _aggregate_conversation_matrices(sorted_dfs[name], conv_ids, conv_col, strata)

    ref_r = ref_mats[arm_names[0]]
    participating = ref_r > 0.0
    conv_counts_arr = participating.sum(axis=0).astype(np.int64)
    mixed_conv_count = int((participating.sum(axis=1) > 1).sum())

    conv_block = np.zeros(n_conv, dtype=np.int64)
    for c_idx in range(n_conv):
        active_g = np.where(participating[c_idx])[0]
        rarest_g = min(active_g.tolist(), key=lambda g: (int(conv_counts_arr[g]), strata[g]))
        conv_block[c_idx] = rarest_g

    block_positions = [np.where(conv_block == g)[0] for g in range(n_strata)]
    rng = np.random.default_rng(seed)

    boot_overall: dict[str, list[np.ndarray]] = {k: [] for k in arm_names}
    boot_strata: dict[str, list[np.ndarray]] = {k: [] for k in arm_names}
    boot_disparity: dict[str, list[np.ndarray]] = {k: [] for k in arm_names}
    boot_worst: dict[str, list[np.ndarray]] = {k: [] for k in arm_names}
    boot_best: dict[str, list[np.ndarray]] = {k: [] for k in arm_names}

    collected = 0
    total_proposed = 0
    invalid_missing_stratum_draws = 0
    extra_valid_draws_discarded = 0
    if resampling_method == "unstratified_rejection":
        max_proposed = int(n_bootstrap) * max_attempts_factor
        while collected < int(n_bootstrap) and total_proposed < max_proposed:
            rem_budget = max_proposed - total_proposed
            cur_prop = min(rem_budget, chunk_size, max(2000, int((int(n_bootstrap) - collected) * 1.25)))
            draws = rng.integers(0, n_conv, size=(cur_prop, n_conv))
            total_proposed += cur_prop
            stratum_refs = ref_r[draws].sum(axis=1)
            kept = draws[(stratum_refs > 0.0).all(axis=1)]
            n_valid_chunk = int(len(kept))
            invalid_missing_stratum_draws += int(cur_prop - n_valid_chunk)
            if n_valid_chunk == 0:
                continue
            need = min(n_valid_chunk, int(n_bootstrap) - collected)
            extra_valid_draws_discarded += int(n_valid_chunk - need)
            sampled = kept[:need]
            collected += need
            b_ov, b_st, b_dp, b_w, b_b = _compute_boot_metrics_from_group_matrices(
                arm_names, err_mats, ref_mats, sampled, need, n_strata
            )
            for name in arm_names:
                boot_overall[name].append(b_ov[name])
                boot_strata[name].append(b_st[name])
                boot_disparity[name].append(b_dp[name])
                boot_worst[name].append(b_w[name])
                boot_best[name].append(b_b[name])
        if collected < int(n_bootstrap):
            raise RuntimeError(
                f"unstratified_rejection collected only {collected}/{n_bootstrap} valid draws after {total_proposed} proposals."
            )
    elif resampling_method == "rarest_block":
        remaining = int(n_bootstrap)
        while remaining > 0:
            cur_b = min(chunk_size, remaining)
            remaining -= cur_b
            total_proposed += cur_b
            collected += cur_b
            blocks = []
            for pos in block_positions:
                if len(pos) > 0:
                    draws = rng.integers(0, len(pos), size=(cur_b, len(pos)))
                    blocks.append(pos[draws])
                else:
                    blocks.append(np.empty((cur_b, 0), dtype=np.int64))
            sampled = np.concatenate(blocks, axis=1)
            b_ov, b_st, b_dp, b_w, b_b = _compute_boot_metrics_from_group_matrices(
                arm_names, err_mats, ref_mats, sampled, cur_b, n_strata
            )
            for name in arm_names:
                boot_overall[name].append(b_ov[name])
                boot_strata[name].append(b_st[name])
                boot_disparity[name].append(b_dp[name])
                boot_worst[name].append(b_w[name])
                boot_best[name].append(b_b[name])
    else:
        raise ValueError(f"Unsupported resampling_method={resampling_method!r}")

    invalid_rej_rate = float(invalid_missing_stratum_draws / max(1, total_proposed))
    unused_valid_frac = float(extra_valid_draws_discarded / max(1, total_proposed))
    return {
        "cluster_unit": "conversation",
        "resampling_method": resampling_method,
        "strata": strata,
        "total_conversations": int(n_conv),
        "mixed_stratum_conversations": mixed_conv_count,
        "proposed_draws": int(total_proposed),
        "total_proposed_draws": int(total_proposed),
        "invalid_missing_stratum_draws": int(invalid_missing_stratum_draws),
        "valid_draws_retained": int(collected),
        "extra_valid_draws_discarded": int(extra_valid_draws_discarded),
        "rejected_draws": int(invalid_missing_stratum_draws),
        "rejection_rate": invalid_rej_rate,
        "invalid_rejection_rate": invalid_rej_rate,
        "unused_valid_draw_fraction": unused_valid_frac,
        "conversation_counts": {strata[g]: int(conv_counts_arr[g]) for g in range(n_strata)},
        "conversation_block_counts": {strata[g]: int(len(block_positions[g])) for g in range(n_strata)},
        "speaker_counts": (
            {strata[g]: int(ref_df.loc[ref_df["stratum"] == strata[g], "speaker_id"].nunique()) for g in range(n_strata)}
            if "speaker_id" in ref_df.columns
            else {strata[g]: 0 for g in range(n_strata)}
        ),
        "clip_counts": {strata[g]: int((ref_df["stratum"] == strata[g]).sum()) for g in range(n_strata)},
        "n_bootstrap": int(collected),
        "boot_overall": {k: np.concatenate(v, axis=0) for k, v in boot_overall.items()},
        "boot_strata": {k: np.concatenate(v, axis=0) for k, v in boot_strata.items()},
        "boot_disparity": {k: np.concatenate(v, axis=0) for k, v in boot_disparity.items()},
        "boot_worst": {k: np.concatenate(v, axis=0) for k, v in boot_worst.items()},
        "boot_best": {k: np.concatenate(v, axis=0) for k, v in boot_best.items()},
    }


def _extract_15_ucbs(boot: dict[str, Any], strata: list[str], pct: float) -> dict[str, Any]:
    diff_a = boot["boot_overall"]["cand"] - boot["boot_overall"]["static"]
    diff_b = boot["boot_overall"]["cand"] - boot["boot_overall"]["live"]
    diff_d = boot["boot_disparity"]["cand"] - boot["boot_disparity"]["live"]
    diff_w_live = boot["boot_worst"]["cand"] - boot["boot_worst"]["live"]
    diff_w_stat = boot["boot_worst"]["cand"] - boot["boot_worst"]["static"]
    diff_b_live = boot["boot_best"]["cand"] - boot["boot_best"]["live"]
    diff_b_stat = boot["boot_best"]["cand"] - boot["boot_best"]["static"]

    ucb_c_live, ucb_c_static = {}, {}
    for i, g in enumerate(strata):
        ucb_c_live[g] = float(np.nanpercentile(boot["boot_strata"]["cand"][:, i] - boot["boot_strata"]["live"][:, i], pct))
        ucb_c_static[g] = float(np.nanpercentile(boot["boot_strata"]["cand"][:, i] - boot["boot_strata"]["static"][:, i], pct))

    return {
        "ucb_a": float(np.nanpercentile(diff_a, pct)),
        "ucb_b": float(np.nanpercentile(diff_b, pct)),
        "ucb_c_live": ucb_c_live,
        "ucb_c_static": ucb_c_static,
        "ucb_worst_live": float(np.nanpercentile(diff_w_live, pct)),
        "ucb_worst_static": float(np.nanpercentile(diff_w_stat, pct)),
        "ucb_best_live": float(np.nanpercentile(diff_b_live, pct)),
        "ucb_best_static": float(np.nanpercentile(diff_b_stat, pct)),
        "ucb_d": float(np.nanpercentile(diff_d, pct)),
    }


def _collect_margin_slacks(ucbs: dict[str, Any], cfg: V2DsgConfig, strata: list[str]) -> dict[str, float]:
    slacks = {
        "H1_overall_vs_static": float(cfg.margin_vs_static - ucbs["ucb_a"]),
        "H2_overall_vs_live": float(cfg.margin_vs_live - ucbs["ucb_b"]),
    }
    if cfg.gate_mode == "full_v2":
        for g in strata:
            slacks[f"H3_6_stratum_vs_live:{g}"] = float(cfg.margin_stratum_reg - ucbs["ucb_c_live"][g])
            slacks[f"H7_10_stratum_vs_static:{g}"] = float(cfg.margin_stratum_reg - ucbs["ucb_c_static"][g])
        slacks["H11_worst_vs_live"] = float(cfg.margin_worst_live_ucb - ucbs["ucb_worst_live"])
        slacks["H12_worst_vs_static"] = float(cfg.margin_worst_static_ucb - ucbs["ucb_worst_static"])
        slacks["H13_best_vs_live"] = float(cfg.margin_best_live_ucb - ucbs["ucb_best_live"])
        slacks["H14_best_vs_static"] = float(cfg.margin_best_static_ucb - ucbs["ucb_best_static"])
        slacks["H15_disparity_vs_live"] = float(cfg.margin_disparity - ucbs["ucb_d"])
    return slacks


def evaluate_v2_dsg_gate(
    static_canary_df: pd.DataFrame,
    live_canary_df: pd.DataFrame,
    cand_canary_df: pd.DataFrame,
    cfg: V2DsgConfig | None = None,
    strata: list[str] | None = None,
    precomputed_boot: dict[str, Any] | None = None,
    *,
    forbidden_clip_ids: set[str] | None = None,
    forbidden_conv_ids: set[str] | None = None,
    _skip_indeterminacy_confirm: bool = False,
) -> dict[str, Any]:
    """Evaluate all 15 (or 2 in wer_only) UCB-verified Canary safety criteria with MC indeterminacy fail-closed guard."""
    _assert_canary_only_inputs(
        static_canary_df,
        live_canary_df,
        cand_canary_df,
        forbidden_clip_ids=forbidden_clip_ids,
        forbidden_conv_ids=forbidden_conv_ids,
    )
    if cfg is None:
        cfg = V2DsgConfig()
    if strata is None:
        strata = sorted(static_canary_df["stratum"].astype(str).unique().tolist())

    s_df = static_canary_df.sort_values("clip_id").reset_index(drop=True)
    l_df = live_canary_df.sort_values("clip_id").reset_index(drop=True)
    c_df = cand_canary_df.sort_values("clip_id").reset_index(drop=True)
    if any(resolve_conv_col(df) is None for df in (s_df, l_df, c_df)):
        raise ValueError("v2 Canary gate requires conv_id/conversation_id on all Canary DataFrames.")

    n_strata = len(strata)
    m_hyp = cfg.num_hypotheses_per_look(n_strata)
    m_tot = cfg.total_family_hypotheses(n_strata)
    alpha_hyp = cfg.adjusted_alpha_per_look(n_strata)
    pct = cfg.ucb_percentile(n_strata)

    boot = precomputed_boot or _chunked_paired_conversation_bootstrap(
        {"static": s_df, "live": l_df, "cand": c_df},
        strata=strata,
        n_bootstrap=cfg.n_bootstrap,
        seed=cfg.seed,
        resampling_method=cfg.resampling_method,
    )
    ucbs = _extract_15_ucbs(boot, strata, pct)

    def _st_wers(df: pd.DataFrame) -> dict[str, float]:
        return {
            g: float(pooled_wer_from_counts(df.loc[df["stratum"] == g, "subs"], df.loc[df["stratum"] == g, "dels"], df.loc[df["stratum"] == g, "ins"], df.loc[df["stratum"] == g, "ref_words"]))
            for g in strata
        }

    wer_s = float(pooled_wer_from_counts(s_df["subs"], s_df["dels"], s_df["ins"], s_df["ref_words"]))
    wer_l = float(pooled_wer_from_counts(l_df["subs"], l_df["dels"], l_df["ins"], l_df["ref_words"]))
    wer_c = float(pooled_wer_from_counts(c_df["subs"], c_df["dels"], c_df["ins"], c_df["ref_words"]))
    s_g, l_g, c_g = _st_wers(s_df), _st_wers(l_df), _st_wers(c_df)

    w_s_g, b_s_g = max(s_g, key=s_g.get), min(s_g, key=s_g.get)
    w_l_g, b_l_g = max(l_g, key=l_g.get), min(l_g, key=l_g.get)
    w_c_v, b_c_v = max(c_g.values()), min(c_g.values())
    d_s, d_l, d_c = s_g[w_s_g] - s_g[b_s_g], l_g[w_l_g] - l_g[b_l_g], w_c_v - b_c_v

    pt_a = wer_c - wer_s
    pt_b = wer_c - wer_l
    pt_c_live = {g: c_g[g] - l_g[g] for g in strata}
    pt_c_static = {g: c_g[g] - s_g[g] for g in strata}
    pt_w_live = float(max(w_c_v - l_g[w_l_g], c_g[w_l_g] - l_g[w_l_g]))
    pt_w_stat = float(max(w_c_v - s_g[w_s_g], c_g[w_s_g] - s_g[w_s_g]))
    pt_b_live = float(max(b_c_v - l_g[b_l_g], c_g[b_l_g] - l_g[b_l_g]))
    pt_b_stat = float(max(b_c_v - s_g[b_s_g], c_g[b_s_g] - s_g[b_s_g]))
    pt_d = d_c - d_l

    pass_a = (pt_a <= 0.0) and (ucbs["ucb_a"] <= cfg.margin_vs_static)
    pass_b = (pt_b <= 0.0) and (ucbs["ucb_b"] <= cfg.margin_vs_live)

    rejection_reasons: list[str] = []
    if not pass_a:
        rejection_reasons.append(f"H1_overall_vs_static (pt={pt_a:+.5f}, ucb={ucbs['ucb_a']:+.5f})")
    if not pass_b:
        rejection_reasons.append(f"H2_overall_vs_live (pt={pt_b:+.5f}, ucb={ucbs['ucb_b']:+.5f})")

    if cfg.gate_mode == "full_v2":
        pass_c_live = all((pt_c_live[g] <= cfg.margin_stratum_point) and (ucbs["ucb_c_live"][g] <= cfg.margin_stratum_reg) for g in strata)
        pass_c_static = all((pt_c_static[g] <= cfg.margin_stratum_point) and (ucbs["ucb_c_static"][g] <= cfg.margin_stratum_reg) for g in strata)
        pass_w_live = (pt_w_live <= cfg.margin_worst_point) and (ucbs["ucb_worst_live"] <= cfg.margin_worst_live_ucb)
        pass_w_static = (pt_w_stat <= cfg.margin_worst_point) and (ucbs["ucb_worst_static"] <= cfg.margin_worst_static_ucb)
        pass_b_live = (pt_b_live <= cfg.margin_best_point) and (ucbs["ucb_best_live"] <= cfg.margin_best_live_ucb)
        pass_b_static = (pt_b_stat <= cfg.margin_best_point) and (ucbs["ucb_best_static"] <= cfg.margin_best_static_ucb)
        pass_d = (pt_d <= 0.0) and (ucbs["ucb_d"] <= cfg.margin_disparity)

        if not pass_c_live:
            bad = [g for g in strata if pt_c_live[g] > cfg.margin_stratum_point or ucbs["ucb_c_live"][g] > cfg.margin_stratum_reg]
            rejection_reasons.append(f"H3_6_stratum_vs_live ({bad})")
        if not pass_c_static:
            bad = [g for g in strata if pt_c_static[g] > cfg.margin_stratum_point or ucbs["ucb_c_static"][g] > cfg.margin_stratum_reg]
            rejection_reasons.append(f"H7_10_stratum_vs_static ({bad})")
        if not pass_w_live:
            rejection_reasons.append(f"H11_worst_vs_live (pt={pt_w_live:+.5f}, ucb={ucbs['ucb_worst_live']:+.5f})")
        if not pass_w_static:
            rejection_reasons.append(f"H12_worst_vs_static (pt={pt_w_stat:+.5f}, ucb={ucbs['ucb_worst_static']:+.5f})")
        if not pass_b_live:
            rejection_reasons.append(f"H13_best_vs_live (pt={pt_b_live:+.5f}, ucb={ucbs['ucb_best_live']:+.5f})")
        if not pass_b_static:
            rejection_reasons.append(f"H14_best_vs_static (pt={pt_b_stat:+.5f}, ucb={ucbs['ucb_best_static']:+.5f})")
        if not pass_d:
            rejection_reasons.append(f"H15_disparity_vs_live (pt={pt_d:+.5f}, ucb={ucbs['ucb_d']:+.5f})")
    else:
        pass_c_live = pass_c_static = pass_w_live = pass_w_static = pass_b_live = pass_b_static = pass_d = True

    slacks = _collect_margin_slacks(ucbs, cfg, strata)
    min_slack = float(min(slacks.values())) if slacks else float("inf")
    borderline = [k for k, v in slacks.items() if 0.0 <= v < float(cfg.mc_indeterminacy_tol)]
    indeterminacy_triggered = False
    indeterminacy_rejected = False

    if (not rejection_reasons) and borderline and (not _skip_indeterminacy_confirm):
        indeterminacy_triggered = True
        if precomputed_boot is None and cfg.confirm_borderline_with_independent_seed:
            confirm_cfg = V2DsgConfig(**{**cfg.__dict__, "seed": int(cfg.seed) + int(cfg.confirm_seed_offset)})
            confirm_res = evaluate_v2_dsg_gate(
                s_df,
                l_df,
                c_df,
                cfg=confirm_cfg,
                strata=strata,
                forbidden_clip_ids=forbidden_clip_ids,
                forbidden_conv_ids=forbidden_conv_ids,
                _skip_indeterminacy_confirm=True,
            )
            if (not confirm_res["accepted"]) or confirm_res["borderline_criteria"]:
                indeterminacy_rejected = True
                rejection_reasons.append(
                    f"MC_NUMERICAL_INDETERMINACY (borderline={borderline}, min_slack={min_slack * 100.0:+.4f} pp, "
                    f"confirm_accepted={confirm_res['accepted']}, confirm_borderline={confirm_res['borderline_criteria']})"
                )
        else:
            indeterminacy_rejected = True
            rejection_reasons.append(
                f"MC_NUMERICAL_INDETERMINACY_PRECOMPUTED (borderline={borderline}, min_slack={min_slack * 100.0:+.4f} pp)"
            )

    return {
        "accepted": len(rejection_reasons) == 0,
        "gate_mode": cfg.gate_mode,
        "multiplicity_rule": "nominal_uniform_bonferroni_allocation",
        "formal_fwer_proven": False,
        "finite_cluster_coverage_caveat": (
            "Nominal alpha=0.05 allocation across W*m looks only; formal finite-sample FWER control is not "
            "guaranteed because extreme-tail quantiles (99.9583% / 99.9917%) rely on only 20 Canary conversations."
        ),
        "resampling_method": boot.get("resampling_method", cfg.resampling_method),
        "mixed_stratum_conversations": boot.get("mixed_stratum_conversations", 0),
        "total_proposed_draws": boot.get("total_proposed_draws", boot.get("proposed_draws", 0)),
        "invalid_missing_stratum_draws": boot.get("invalid_missing_stratum_draws", 0),
        "valid_draws_retained": boot.get("valid_draws_retained", boot.get("n_bootstrap", 0)),
        "extra_valid_draws_discarded": boot.get("extra_valid_draws_discarded", 0),
        "bootstrap_rejection_rate": boot.get("invalid_rejection_rate", boot.get("rejection_rate", 0.0)),
        "invalid_rejection_rate": boot.get("invalid_rejection_rate", boot.get("rejection_rate", 0.0)),
        "unused_valid_draw_fraction": boot.get("unused_valid_draw_fraction", 0.0),
        "error_control_scope": cfg.error_control_scope,
        "scope_role_disclosure": cfg.scope_role_disclosure(),
        "n_windows": int(cfg.n_windows),
        "n_hypotheses_per_look": int(m_hyp),
        "total_family_hypotheses": int(m_tot),
        "adjusted_alpha_per_look": float(alpha_hyp),
        "ucb_percentile": float(pct),
        "expected_upper_tail_draws": float(cfg.n_bootstrap * alpha_hyp),
        "n_bootstrap": int(cfg.n_bootstrap),
        "mc_indeterminacy_tol": float(cfg.mc_indeterminacy_tol),
        "min_ucb_margin_slack_pp": float(min_slack * 100.0),
        "borderline_criteria": borderline,
        "indeterminacy_triggered": indeterminacy_triggered,
        "indeterminacy_rejected": indeterminacy_rejected,
        "total_canary_conversations": int(boot["total_conversations"]),
        "stratum_conversation_block_counts": boot["conversation_block_counts"],
        "rejection_reasons": rejection_reasons,
        "point_diff_vs_static": float(pt_a),
        "point_diff_vs_live": float(pt_b),
        "point_diff_worst_live": pt_w_live,
        "point_diff_worst_static": pt_w_stat,
        "point_diff_best_live": pt_b_live,
        "point_diff_best_static": pt_b_stat,
        "point_diff_disparity": float(pt_d),
        **ucbs,
        "pass_flags": {
            "overall_vs_static": bool(pass_a),
            "overall_vs_live": bool(pass_b),
            "stratum_vs_live": bool(pass_c_live),
            "stratum_vs_static": bool(pass_c_static),
            "worst_vs_live": bool(pass_w_live),
            "worst_vs_static": bool(pass_w_static),
            "best_vs_live": bool(pass_b_live),
            "best_vs_static": bool(pass_b_static),
            "disparity_vs_live": bool(pass_d),
        },
    }


def assess_bootstrap_tail_stability(
    static_canary_df: pd.DataFrame,
    live_canary_df: pd.DataFrame,
    cand_canary_df: pd.DataFrame,
    replicate_counts: tuple[int, ...] = (50_000, 100_000, 200_000, 500_000),
    base_cfg: V2DsgConfig | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate Monte Carlo convergence of 99.9583% UCB quantiles and gate decisions across increasing B."""
    _assert_canary_only_inputs(static_canary_df, live_canary_df, cand_canary_df)
    cfg = base_cfg or V2DsgConfig()
    strata = sorted(static_canary_df["stratum"].astype(str).unique().tolist())
    max_b = max(replicate_counts)
    full_boot = _chunked_paired_conversation_bootstrap(
        {
            "static": static_canary_df.sort_values("clip_id").reset_index(drop=True),
            "live": live_canary_df.sort_values("clip_id").reset_index(drop=True),
            "cand": cand_canary_df.sort_values("clip_id").reset_index(drop=True),
        },
        strata=strata,
        n_bootstrap=max_b,
        seed=seed,
        resampling_method=cfg.resampling_method,
    )

    rows: list[dict[str, Any]] = []
    for b in sorted(replicate_counts):
        sub_boot = {
            **full_boot,
            "n_bootstrap": int(b),
            "boot_overall": {k: v[:b] for k, v in full_boot["boot_overall"].items()},
            "boot_strata": {k: v[:b] for k, v in full_boot["boot_strata"].items()},
            "boot_disparity": {k: v[:b] for k, v in full_boot["boot_disparity"].items()},
            "boot_worst": {k: v[:b] for k, v in full_boot["boot_worst"].items()},
            "boot_best": {k: v[:b] for k, v in full_boot["boot_best"].items()},
        }
        cur_cfg = V2DsgConfig(**{**cfg.__dict__, "n_bootstrap": int(b)})
        res = evaluate_v2_dsg_gate(
            static_canary_df, live_canary_df, cand_canary_df, cfg=cur_cfg, strata=strata, precomputed_boot=sub_boot
        )
        rows.append({
            "n_bootstrap": int(b),
            "expected_tail_draws": res["expected_upper_tail_draws"],
            "accepted": res["accepted"],
            "ucb_a": res["ucb_a"],
            "ucb_b": res["ucb_b"],
            "ucb_worst_live": res["ucb_worst_live"],
            "ucb_best_live": res["ucb_best_live"],
            "ucb_d": res["ucb_d"],
            "max_stratum_ucb_live": float(max(res["ucb_c_live"].values())),
        })

    ref_row = rows[-1]
    for r in rows:
        r["decision_matches_max_b"] = bool(r["accepted"] == ref_row["accepted"])
        r["max_abs_ucb_diff_vs_max_b_pp"] = float(
            max(
                abs(r["ucb_a"] - ref_row["ucb_a"]),
                abs(r["ucb_b"] - ref_row["ucb_b"]),
                abs(r["ucb_worst_live"] - ref_row["ucb_worst_live"]),
                abs(r["ucb_best_live"] - ref_row["ucb_best_live"]),
                abs(r["ucb_d"] - ref_row["ucb_d"]),
                abs(r["max_stratum_ucb_live"] - ref_row["max_stratum_ucb_live"]),
            )
            * 100.0
        )
    return {
        "ucb_percentile": rows[0]["expected_tail_draws"] and cfg.ucb_percentile(len(strata)),
        "effective_canary_conversations": int(full_boot["total_conversations"]),
        "trajectory": rows,
    }
