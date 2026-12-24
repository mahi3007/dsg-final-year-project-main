"""Evaluation metrics, text normalization, and paired speaker-cluster bootstrap inference."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

try:
    import jiwer
except ImportError:  # pragma: no cover - fallback when jiwer is not installed
    jiwer = None

import numpy as np
import pandas as pd
import torch


_TAG_RE = re.compile(r"<[^>]+>|\[[^\]]+\]")
_PUNCT_RE = re.compile(r"[^\w\s']")


def normalize_text(text: str) -> str:
    """Normalize ASR reference/hypothesis text cleanly.

    Strips bracketed nonverbal tags (e.g., ``<LAUGH>``, ``<BREATH>``) before
    punctuation removal so nonverbal markers do not become spurious words.
    """
    if not text:
        return ""
    text = _TAG_RE.sub(" ", str(text))
    text = text.lower().strip()
    text = _PUNCT_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_word_edit_counts(ref: str, hyp: str) -> tuple[int, int, int, int, int]:
    """Return (substitutions, deletions, insertions, hits, ref_words) for one utterance."""
    ref_n = normalize_text(ref)
    hyp_n = normalize_text(hyp)
    if not ref_n:
        ins = len(hyp_n.split()) if hyp_n else 0
        return (0, 0, ins, 0, 0)
    if not hyp_n:
        n_ref = len(ref_n.split())
        return (0, n_ref, 0, 0, n_ref)
    if jiwer is not None:
        out = jiwer.process_words(ref_n, hyp_n)
        ref_words = out.substitutions + out.deletions + out.hits
        return (
            int(out.substitutions),
            int(out.deletions),
            int(out.insertions),
            int(out.hits),
            int(ref_words),
        )

    ref_tokens = ref_n.split()
    hyp_tokens = hyp_n.split()
    n, m = len(ref_tokens), len(hyp_tokens)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
        back[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0][j] = 2
    for i in range(1, n + 1):
        r_tok = ref_tokens[i - 1]
        for j in range(1, m + 1):
            sub_cost = dp[i - 1][j - 1] + (0 if r_tok == hyp_tokens[j - 1] else 1)
            del_cost = dp[i - 1][j] + 1
            ins_cost = dp[i][j - 1] + 1
            best = sub_cost
            op = 0
            if del_cost < best:
                best = del_cost
                op = 1
            if ins_cost < best:
                best = ins_cost
                op = 2
            dp[i][j] = best
            back[i][j] = op

    subs = dels = ins = hits = 0
    i, j = n, m
    while i > 0 or j > 0:
        op = back[i][j]
        if op == 0 and i > 0 and j > 0:
            if ref_tokens[i - 1] == hyp_tokens[j - 1]:
                hits += 1
            else:
                subs += 1
            i -= 1
            j -= 1
        elif op == 1 and i > 0:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return (subs, dels, ins, hits, n)


def pooled_wer_from_counts(
    subs: Sequence[int] | np.ndarray,
    dels: Sequence[int] | np.ndarray,
    ins: Sequence[int] | np.ndarray,
    ref_words: Sequence[int] | np.ndarray,
) -> float:
    """Compute corpus-pooled WER = sum(S + D + I) / sum(ref_words)."""
    total_ref = float(np.sum(ref_words))
    if total_ref <= 0.0:
        return float("nan")
    total_err = float(np.sum(subs) + np.sum(dels) + np.sum(ins))
    return total_err / total_ref


def compute_disparity(stratum_wers: Mapping[str, float]) -> tuple[float, str, str]:
    """Compute max-min disparity D = max_g(WER_g) - min_g(WER_g)."""
    valid = {k: v for k, v in stratum_wers.items() if np.isfinite(v)}
    if not valid:
        return (float("nan"), "", "")
    worst_g = max(valid, key=lambda k: valid[k])
    best_g = min(valid, key=lambda k: valid[k])
    return (float(valid[worst_g] - valid[best_g]), worst_g, best_g)


def _aggregate_speaker_clusters(
    df: pd.DataFrame,
    strata: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate clip edit counts into canonically sorted (stratum, speaker_id) clusters."""
    required = {"clip_id", "speaker_id", "stratum", "subs", "dels", "ins", "ref_words"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required evaluation columns for speaker-clustered bootstrap: {sorted(missing)}")

    work = df.copy()
    work["errs"] = work["subs"].astype(np.float64) + work["dels"].astype(np.float64) + work["ins"].astype(np.float64)
    work["ref_words"] = work["ref_words"].astype(np.float64)
    grouped = (
        work.groupby(["stratum", "speaker_id"], as_index=False)[["errs", "ref_words"]]
        .sum()
        .sort_values(["stratum", "speaker_id"])
        .reset_index(drop=True)
    )
    stratum_to_idx = {g: i for i, g in enumerate(strata)}
    s_idx = grouped["stratum"].map(stratum_to_idx).to_numpy(dtype=np.int64)
    return (
        grouped["errs"].to_numpy(dtype=np.float64),
        grouped["ref_words"].to_numpy(dtype=np.float64),
        s_idx,
    )


def paired_speaker_cluster_bootstrap(
    arm_dfs: dict[str, pd.DataFrame],
    strata: list[str] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run vectorized paired stratified speaker-cluster bootstrap across aligned arms.

    Resamples independent ``speaker_id`` clusters within each stratum using identical
    sampled speaker clusters across every arm so all contrasts are strictly paired.
    """
    if not arm_dfs:
        raise ValueError("arm_dfs must be non-empty")

    arm_names = list(arm_dfs.keys())
    ref_df = arm_dfs[arm_names[0]].sort_values("clip_id").reset_index(drop=True)
    if strata is None:
        strata = sorted(ref_df["stratum"].unique().tolist())

    cluster_errs: dict[str, np.ndarray] = {}
    cluster_refs: dict[str, np.ndarray] = {}
    ref_s_idx: np.ndarray | None = None
    ref_keys: list[tuple[str, str]] | None = None

    for name in arm_names:
        adf = arm_dfs[name].sort_values("clip_id").reset_index(drop=True)
        if not (adf["clip_id"].values == ref_df["clip_id"].values).all():
            raise ValueError(f"clip_id mismatch between {arm_names[0]} and {name}")
        if not (adf["speaker_id"].astype(str).values == ref_df["speaker_id"].astype(str).values).all():
            raise ValueError(f"speaker_id mismatch between {arm_names[0]} and {name}")
        if not (adf["stratum"].astype(str).values == ref_df["stratum"].astype(str).values).all():
            raise ValueError(f"stratum mismatch between {arm_names[0]} and {name}")

        errs, refs, s_idx = _aggregate_speaker_clusters(adf, strata)
        keys = (
            adf.groupby(["stratum", "speaker_id"], as_index=False)["ref_words"]
            .sum()
            .sort_values(["stratum", "speaker_id"])[["stratum", "speaker_id"]]
            .apply(lambda r: (str(r["stratum"]), str(r["speaker_id"])), axis=1)
            .tolist()
        )
        if ref_keys is None:
            ref_keys = keys
            ref_s_idx = s_idx
        elif keys != ref_keys:
            raise ValueError(f"Cluster key mismatch between {arm_names[0]} and {name}")

        cluster_errs[name] = errs
        cluster_refs[name] = refs

    assert ref_s_idx is not None
    n_strata = len(strata)
    stratum_positions = [np.where(ref_s_idx == g)[0] for g in range(n_strata)]

    # Vectorized bootstrap index generation per stratum: (n_bootstrap, n_spk_g)
    rng = np.random.default_rng(seed)
    boot_indices_per_stratum: list[np.ndarray] = []
    for pos in stratum_positions:
        if len(pos) > 0:
            draws = rng.integers(0, len(pos), size=(n_bootstrap, len(pos)))
            boot_indices_per_stratum.append(pos[draws])
        else:
            boot_indices_per_stratum.append(np.empty((n_bootstrap, 0), dtype=np.int64))

    all_sampled = np.concatenate(boot_indices_per_stratum, axis=1)  # (B, N_clusters)

    boot_overall: dict[str, np.ndarray] = {}
    boot_strata: dict[str, np.ndarray] = {}
    boot_disparity: dict[str, np.ndarray] = {}
    boot_worst: dict[str, np.ndarray] = {}
    boot_best: dict[str, np.ndarray] = {}

    for name in arm_names:
        e = cluster_errs[name]
        r = cluster_refs[name]
        tot_e = e[all_sampled].sum(axis=1)
        tot_r = np.maximum(1.0, r[all_sampled].sum(axis=1))
        boot_overall[name] = tot_e / tot_r

        g_wers = np.full((n_bootstrap, n_strata), np.nan, dtype=np.float64)
        for g, idx_g in enumerate(boot_indices_per_stratum):
            if idx_g.shape[1] > 0:
                ge = e[idx_g].sum(axis=1)
                gr = r[idx_g].sum(axis=1)
                valid_g = gr > 0
                g_wers[valid_g, g] = ge[valid_g] / gr[valid_g]

        boot_strata[name] = g_wers
        boot_worst[name] = np.nanmax(g_wers, axis=1)
        boot_best[name] = np.nanmin(g_wers, axis=1)
        boot_disparity[name] = boot_worst[name] - boot_best[name]

    speaker_counts = {strata[g]: int(len(stratum_positions[g])) for g in range(n_strata)}
    clip_counts = {strata[g]: int((ref_df["stratum"] == strata[g]).sum()) for g in range(n_strata)}

    return {
        "strata": strata,
        "speaker_counts": speaker_counts,
        "clip_counts": clip_counts,
        "n_bootstrap": int(n_bootstrap),
        "boot_overall": boot_overall,
        "boot_strata": boot_strata,
        "boot_disparity": boot_disparity,
        "boot_worst": boot_worst,
        "boot_best": boot_best,
    }


def summarize_paired_contrast(
    cand_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    strata: list[str] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired speaker-clustered 95% CIs and one-sided p-values for Candidate vs Reference."""
    boot = paired_speaker_cluster_bootstrap(
        {"ref": ref_df, "cand": cand_df},
        strata=strata,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    d_wer = boot["boot_overall"]["cand"] - boot["boot_overall"]["ref"]
    d_disp = boot["boot_disparity"]["cand"] - boot["boot_disparity"]["ref"]
    d_worst = boot["boot_worst"]["cand"] - boot["boot_worst"]["ref"]
    d_best = boot["boot_best"]["cand"] - boot["boot_best"]["ref"]

    lo_pct = 100.0 * (alpha / 2.0)
    hi_pct = 100.0 * (1.0 - alpha / 2.0)

    def _stats(arr: np.ndarray) -> dict[str, float]:
        return {
            "boot_mean": float(np.nanmean(arr)),
            "ci_low": float(np.nanpercentile(arr, lo_pct)),
            "ci_high": float(np.nanpercentile(arr, hi_pct)),
            "p_one_sided_worse": float(np.nanmean(arr >= 0.0)),
        }

    stratum_stats = {}
    for g_idx, g_name in enumerate(boot["strata"]):
        arr_g = boot["boot_strata"]["cand"][:, g_idx] - boot["boot_strata"]["ref"][:, g_idx]
        stratum_stats[g_name] = _stats(arr_g)

    return {
        "n_bootstrap": int(n_bootstrap),
        "speaker_counts": boot["speaker_counts"],
        "clip_counts": boot["clip_counts"],
        "overall_wer_diff": _stats(d_wer),
        "disparity_diff": _stats(d_disp),
        "worst_group_diff": _stats(d_worst),
        "best_group_diff": _stats(d_best),
        "stratum_wer_diff": stratum_stats,
    }


@torch.no_grad()
def compute_ctc_uncertainty(
    logits: torch.Tensor,
    output_lengths: torch.Tensor | None = None,
    blank_id: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-utterance (mean_entropy, blank_ratio, mean_max_prob) over valid frames."""
    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)
    frame_entropy = -(probs * log_probs).sum(dim=-1)
    frame_max_prob = probs.max(dim=-1).values
    pred_ids = torch.argmax(logits, dim=-1)

    bsz, max_t, _ = logits.shape
    if output_lengths is None:
        output_lengths = torch.full((bsz,), max_t, device=logits.device, dtype=torch.long)

    entropies = np.zeros(bsz, dtype=np.float64)
    blank_ratios = np.zeros(bsz, dtype=np.float64)
    max_probs = np.zeros(bsz, dtype=np.float64)

    for i in range(bsz):
        t_len = max(1, min(int(output_lengths[i].item()), max_t))
        entropies[i] = float(frame_entropy[i, :t_len].mean().item())
        blank_ratios[i] = float((pred_ids[i, :t_len] == blank_id).float().mean().item())
        max_probs[i] = float(frame_max_prob[i, :t_len].mean().item())

    return entropies, blank_ratios, max_probs
