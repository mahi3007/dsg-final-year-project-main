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


def resolve_conv_col(df: pd.DataFrame) -> str | None:
    """Resolve conversation cluster column name ('conv_id' or 'conversation_id')."""
    if "conv_id" in df.columns:
        return "conv_id"
    if "conversation_id" in df.columns:
        return "conversation_id"
    return None


def _validate_aligned_arm_dfs(
    arm_dfs: dict[str, pd.DataFrame],
    require_conv: bool = False,
    require_speaker: bool = True,
) -> tuple[list[str], pd.DataFrame, dict[str, pd.DataFrame], str | None]:
    """Sort and verify strict paired alignment across model arm evaluation DataFrames."""
    if not arm_dfs:
        raise ValueError("arm_dfs must be non-empty")

    arm_names = list(arm_dfs.keys())
    sorted_dfs: dict[str, pd.DataFrame] = {}
    for name in arm_names:
        adf = arm_dfs[name].sort_values("clip_id").reset_index(drop=True)
        sorted_dfs[name] = adf

    ref_df = sorted_dfs[arm_names[0]]
    conv_col = resolve_conv_col(ref_df)
    if require_conv and conv_col is None:
        raise ValueError("Conversation-clustered bootstrap requires 'conv_id' or 'conversation_id' column.")

    base_req = {"clip_id", "stratum", "subs", "dels", "ins", "ref_words"}
    if require_speaker:
        base_req.add("speaker_id")

    for name, adf in sorted_dfs.items():
        missing = base_req - set(adf.columns)
        if missing:
            raise ValueError(f"Missing required evaluation columns in {name}: {sorted(missing)}")
        if require_conv:
            c_col = resolve_conv_col(adf)
            if c_col is None:
                raise ValueError(f"Missing conversation ID column in {name}")
            if (adf[c_col].isna() | (adf[c_col].astype(str).str.strip() == "")).any():
                raise ValueError(f"Empty/null {c_col} values in {name}")
            if not (adf[c_col].astype(str).values == ref_df[conv_col].astype(str).values).all():
                raise ValueError(f"conv_id mismatch between {arm_names[0]} and {name}")

        if not (adf["clip_id"].astype(str).values == ref_df["clip_id"].astype(str).values).all():
            raise ValueError(f"clip_id mismatch between {arm_names[0]} and {name}")
        if not (adf["stratum"].astype(str).values == ref_df["stratum"].astype(str).values).all():
            raise ValueError(f"stratum mismatch between {arm_names[0]} and {name}")
        if "speaker_id" in ref_df.columns and "speaker_id" in adf.columns:
            if (adf["speaker_id"].isna() | (adf["speaker_id"].astype(str).str.strip() == "")).any():
                raise ValueError(f"Empty/null speaker_id values in {name}")
            if not (adf["speaker_id"].astype(str).values == ref_df["speaker_id"].astype(str).values).all():
                raise ValueError(f"speaker_id mismatch between {arm_names[0]} and {name}")

    return arm_names, ref_df, sorted_dfs, conv_col


def _aggregate_speaker_clusters(
    df: pd.DataFrame,
    strata: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate clip edit counts into canonically sorted (stratum, speaker_id) clusters."""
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


def _aggregate_conversation_matrices(
    df: pd.DataFrame,
    conv_ids: list[str],
    conv_col: str,
    strata: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregate clip errors and ref_words into (n_convs, n_strata) matrices keeping dyads intact."""
    conv_to_idx = {c: i for i, c in enumerate(conv_ids)}
    stratum_to_idx = {g: i for i, g in enumerate(strata)}

    work = df.copy()
    work["errs"] = work["subs"].astype(np.float64) + work["dels"].astype(np.float64) + work["ins"].astype(np.float64)
    work["ref_words"] = work["ref_words"].astype(np.float64)
    grouped = work.groupby([conv_col, "stratum"], as_index=False)[["errs", "ref_words"]].sum()

    e_mat = np.zeros((len(conv_ids), len(strata)), dtype=np.float64)
    r_mat = np.zeros((len(conv_ids), len(strata)), dtype=np.float64)
    for _, row in grouped.iterrows():
        ci = conv_to_idx[str(row[conv_col])]
        gi = stratum_to_idx[str(row["stratum"])]
        e_mat[ci, gi] = float(row["errs"])
        r_mat[ci, gi] = float(row["ref_words"])
    return e_mat, r_mat


def _compute_boot_metrics_from_group_matrices(
    arm_names: list[str],
    err_mats: dict[str, np.ndarray],
    ref_mats: dict[str, np.ndarray],
    all_sampled: np.ndarray,
    n_bootstrap: int,
    n_strata: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute paired overall, per-stratum, worst, best, and disparity bootstrap distributions."""
    boot_overall: dict[str, np.ndarray] = {}
    boot_strata: dict[str, np.ndarray] = {}
    boot_disparity: dict[str, np.ndarray] = {}
    boot_worst: dict[str, np.ndarray] = {}
    boot_best: dict[str, np.ndarray] = {}

    for name in arm_names:
        g_errs = err_mats[name][all_sampled].sum(axis=1)  # (B, K)
        g_refs = ref_mats[name][all_sampled].sum(axis=1)  # (B, K)
        tot_e = g_errs.sum(axis=1)
        tot_r = np.maximum(1.0, g_refs.sum(axis=1))
        boot_overall[name] = tot_e / tot_r

        g_wers = np.full((n_bootstrap, n_strata), np.nan, dtype=np.float64)
        valid_g = g_refs > 0.0
        g_wers[valid_g] = g_errs[valid_g] / g_refs[valid_g]

        boot_strata[name] = g_wers
        boot_worst[name] = np.nanmax(g_wers, axis=1)
        boot_best[name] = np.nanmin(g_wers, axis=1)
        boot_disparity[name] = boot_worst[name] - boot_best[name]

    return boot_overall, boot_strata, boot_disparity, boot_worst, boot_best


def paired_conversation_cluster_bootstrap(
    arm_dfs: dict[str, pd.DataFrame],
    strata: list[str] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Primary inference: paired stratified conversation-cluster bootstrap.

    Resamples whole conversations with replacement within their applicable accent strata,
    keeping both dyadic participants and all of their utterances strictly together across
    all compared model arms. Mixed-stratum conversations are assigned to their rarest
    participating stratum block so whole dyads remain atomic without dropping rare strata.
    """
    arm_names, ref_df, sorted_dfs, conv_col = _validate_aligned_arm_dfs(
        arm_dfs, require_conv=True, require_speaker=False
    )
    assert conv_col is not None
    if strata is None:
        strata = sorted(ref_df["stratum"].astype(str).unique().tolist())
    n_strata = len(strata)

    conv_ids = sorted(ref_df[conv_col].astype(str).unique().tolist())
    err_mats: dict[str, np.ndarray] = {}
    ref_mats: dict[str, np.ndarray] = {}
    for name in arm_names:
        e_mat, r_mat = _aggregate_conversation_matrices(sorted_dfs[name], conv_ids, conv_col, strata)
        err_mats[name] = e_mat
        ref_mats[name] = r_mat

    ref_r = ref_mats[arm_names[0]]
    participating = ref_r > 0.0  # (N_conv, K)
    conv_counts_arr = participating.sum(axis=0).astype(np.int64)

    # Assign each conversation deterministically to its rarest participating stratum block
    conv_block = np.zeros(len(conv_ids), dtype=np.int64)
    for c_idx in range(len(conv_ids)):
        active_g = np.where(participating[c_idx])[0]
        rarest_g = min(active_g.tolist(), key=lambda g: (int(conv_counts_arr[g]), strata[g]))
        conv_block[c_idx] = rarest_g

    block_positions = [np.where(conv_block == g)[0] for g in range(n_strata)]
    rng = np.random.default_rng(seed)
    boot_blocks: list[np.ndarray] = []
    for pos in block_positions:
        if len(pos) > 0:
            draws = rng.integers(0, len(pos), size=(n_bootstrap, len(pos)))
            boot_blocks.append(pos[draws])
        else:
            boot_blocks.append(np.empty((n_bootstrap, 0), dtype=np.int64))

    all_sampled = np.concatenate(boot_blocks, axis=1)  # (B, N_conv)
    boot_overall, boot_strata, boot_disparity, boot_worst, boot_best = _compute_boot_metrics_from_group_matrices(
        arm_names, err_mats, ref_mats, all_sampled, n_bootstrap, n_strata
    )

    conversation_counts = {strata[g]: int(conv_counts_arr[g]) for g in range(n_strata)}
    conversation_block_counts = {strata[g]: int(len(block_positions[g])) for g in range(n_strata)}
    speaker_counts = (
        {strata[g]: int(ref_df.loc[ref_df["stratum"] == strata[g], "speaker_id"].nunique()) for g in range(n_strata)}
        if "speaker_id" in ref_df.columns
        else {strata[g]: 0 for g in range(n_strata)}
    )
    clip_counts = {strata[g]: int((ref_df["stratum"] == strata[g]).sum()) for g in range(n_strata)}

    return {
        "cluster_unit": "conversation",
        "strata": strata,
        "total_conversations": int(len(conv_ids)),
        "conversation_counts": conversation_counts,
        "conversation_block_counts": conversation_block_counts,
        "speaker_counts": speaker_counts,
        "clip_counts": clip_counts,
        "n_bootstrap": int(n_bootstrap),
        "boot_overall": boot_overall,
        "boot_strata": boot_strata,
        "boot_disparity": boot_disparity,
        "boot_worst": boot_worst,
        "boot_best": boot_best,
    }


def paired_speaker_cluster_bootstrap(
    arm_dfs: dict[str, pd.DataFrame],
    strata: list[str] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Secondary sensitivity inference: paired stratified speaker-cluster bootstrap.

    Resamples individual ``speaker_id`` clusters within each stratum using identical
    sampled speaker clusters across every arm.
    """
    arm_names, ref_df, sorted_dfs, conv_col = _validate_aligned_arm_dfs(
        arm_dfs, require_conv=False, require_speaker=True
    )
    if strata is None:
        strata = sorted(ref_df["stratum"].astype(str).unique().tolist())
    n_strata = len(strata)

    err_mats: dict[str, np.ndarray] = {}
    ref_mats: dict[str, np.ndarray] = {}
    ref_s_idx: np.ndarray | None = None
    ref_keys: list[tuple[str, str]] | None = None

    for name in arm_names:
        adf = sorted_dfs[name]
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

        e_mat = np.zeros((len(keys), n_strata), dtype=np.float64)
        r_mat = np.zeros((len(keys), n_strata), dtype=np.float64)
        idx_rows = np.arange(len(keys))
        e_mat[idx_rows, s_idx] = errs
        r_mat[idx_rows, s_idx] = refs
        err_mats[name] = e_mat
        ref_mats[name] = r_mat

    assert ref_s_idx is not None
    stratum_positions = [np.where(ref_s_idx == g)[0] for g in range(n_strata)]

    rng = np.random.default_rng(seed)
    boot_indices_per_stratum: list[np.ndarray] = []
    for pos in stratum_positions:
        if len(pos) > 0:
            draws = rng.integers(0, len(pos), size=(n_bootstrap, len(pos)))
            boot_indices_per_stratum.append(pos[draws])
        else:
            boot_indices_per_stratum.append(np.empty((n_bootstrap, 0), dtype=np.int64))

    all_sampled = np.concatenate(boot_indices_per_stratum, axis=1)
    boot_overall, boot_strata, boot_disparity, boot_worst, boot_best = _compute_boot_metrics_from_group_matrices(
        arm_names, err_mats, ref_mats, all_sampled, n_bootstrap, n_strata
    )

    speaker_counts = {strata[g]: int(len(stratum_positions[g])) for g in range(n_strata)}
    clip_counts = {strata[g]: int((ref_df["stratum"] == strata[g]).sum()) for g in range(n_strata)}
    conversation_counts = (
        {strata[g]: int(ref_df.loc[ref_df["stratum"] == strata[g], conv_col].nunique()) for g in range(n_strata)}
        if conv_col is not None
        else {}
    )

    return {
        "cluster_unit": "speaker",
        "strata": strata,
        "total_conversations": int(ref_df[conv_col].nunique()) if conv_col is not None else 0,
        "conversation_counts": conversation_counts,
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
    cluster_unit: str = "auto",
) -> dict[str, Any]:
    """Compute paired cluster-bootstrap 95% CIs and one-sided p-values for Candidate vs Reference.

    Uses conversation-clustered bootstrap as primary when conversation IDs are present
    (or ``cluster_unit='conversation'``), and supports ``cluster_unit='speaker'`` as
    secondary sensitivity analysis.
    """
    use_conv = False
    if cluster_unit == "conversation":
        use_conv = True
    elif cluster_unit == "speaker":
        use_conv = False
    elif cluster_unit == "auto":
        use_conv = (resolve_conv_col(cand_df) is not None) and (resolve_conv_col(ref_df) is not None)
    else:
        raise ValueError(f"Unsupported cluster_unit={cluster_unit!r}")

    boot_fn = paired_conversation_cluster_bootstrap if use_conv else paired_speaker_cluster_bootstrap
    boot = boot_fn(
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

    out = {
        "cluster_unit": boot["cluster_unit"],
        "n_bootstrap": int(n_bootstrap),
        "total_conversations": boot.get("total_conversations", 0),
        "conversation_counts": boot.get("conversation_counts", {}),
        "speaker_counts": boot["speaker_counts"],
        "clip_counts": boot["clip_counts"],
        "overall_wer_diff": _stats(d_wer),
        "disparity_diff": _stats(d_disp),
        "worst_group_diff": _stats(d_worst),
        "best_group_diff": _stats(d_best),
        "stratum_wer_diff": stratum_stats,
    }
    if "conversation_block_counts" in boot:
        out["conversation_block_counts"] = boot["conversation_block_counts"]
    return out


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
