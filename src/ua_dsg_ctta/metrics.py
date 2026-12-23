"""Evaluation metrics for ASR, CTC uncertainty, and cross-stratum disparity."""

from __future__ import annotations

import re
from typing import Iterable, Mapping, Sequence

try:
    import jiwer
except ImportError:  # pragma: no cover - fallback when jiwer is not installed
    jiwer = None

import numpy as np
import torch


_PUNCT_RE = re.compile(r"[^\w\s']")


def normalize_text(text: str) -> str:
    """Normalize ASR reference/hypothesis text for consistent WER scoring."""
    if not text:
        return ""
    text = text.lower().strip()
    text = _PUNCT_RE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def compute_word_edit_counts(ref: str, hyp: str) -> tuple[int, int, int, int, int]:
    """Return (substitutions, deletions, insertions, hits, ref_words) for one utterance."""
    ref_n = normalize_text(ref)
    hyp_n = normalize_text(hyp)
    if not ref_n:
        # Edge case: empty reference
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
    # DP table storing (total_cost, ops_tuple) where ops_tuple = (subs, dels, ins, hits)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = [[0] * (m + 1) for _ in range(n + 1)]  # 0=match/sub, 1=del, 2=ins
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


@torch.no_grad()
def compute_ctc_uncertainty(
    logits: torch.Tensor,
    output_lengths: torch.Tensor | None = None,
    blank_id: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-utterance (mean_entropy, blank_ratio, mean_max_prob) over valid frames."""
    # logits: (B, T, V)
    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)
    frame_entropy = -(probs * log_probs).sum(dim=-1)  # (B, T)
    frame_max_prob = probs.max(dim=-1).values  # (B, T)
    pred_ids = torch.argmax(logits, dim=-1)  # (B, T)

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
