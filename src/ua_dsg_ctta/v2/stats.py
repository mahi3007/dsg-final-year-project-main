"""v2 Statistical Analysis, Probability Separation, Non-Inferiority, and Architectural Held-Out Isolation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from ..metrics import (
    _aggregate_conversation_matrices,
    _compute_boot_metrics_from_group_matrices,
    _validate_aligned_arm_dfs,
    compute_disparity,
    compute_word_edit_counts,
    normalize_text,
    paired_speaker_cluster_bootstrap,
    pooled_wer_from_counts,
    resolve_conv_col,
)
from .gate import _assert_canary_only_inputs, _chunked_paired_conversation_bootstrap

_DOUBLE_PAREN_RE = re.compile(r"\(\([^)]*\)\)")
_TRANSCRIPT_COLS = frozenset(
    {"ref", "text", "transcript", "real_ref", "sentence", "target_text", "norm_ref"}
)
_STREAM_FORBIDDEN_SPLITS = frozenset(
    {"canary", "test", "heldout", "test_heldout", "eval_heldout", "apptek_shortform"}
)
_HELDOUT_FORBIDDEN_SPLITS = frozenset({"canary", "stream", "adapt", "unlabelled_stream"})
_OFFLINE_EVAL_TOKEN = object()

NI_MARGIN_DEFAULT = 0.005  # +0.50 pp pre-registered margin relative to Static ASR
PRIMARY_NI_COMPARISON = "UA_DSG_vs_Static"


def clean_v2_text(text: str) -> str:
    """Normalize ASR/EDACC text in v2_research, stripping ((unintelligible)) markers cleanly."""
    stripped = _DOUBLE_PAREN_RE.sub(" ", str(text or ""))
    return normalize_text(stripped)


def v2_word_edit_counts(ref: str, hyp: str) -> tuple[int, int, int, int, int]:
    """Compute (subs, dels, ins, hits, ref_words) after v2 double-paren tag cleaning."""
    return compute_word_edit_counts(clean_v2_text(ref), clean_v2_text(hyp))


@dataclass(frozen=True)
class UnlabelledStreamBatch:
    """Architectural wrapper proving adaptation stream batches carry no transcripts or held-out splits."""

    window_id: int
    clips_df: pd.DataFrame

    def __post_init__(self) -> None:
        if not isinstance(self.clips_df, pd.DataFrame):
            raise TypeError("UnlabelledStreamBatch requires a pandas DataFrame.")
        present_transcripts = sorted(_TRANSCRIPT_COLS & set(self.clips_df.columns))
        if present_transcripts:
            raise PermissionError(
                f"Stream adaptation boundary violation: transcript column(s) {present_transcripts} forbidden."
            )
        if "split" in self.clips_df.columns:
            splits = {str(s).strip().lower() for s in self.clips_df["split"].dropna().unique()}
            bad = sorted(splits & _STREAM_FORBIDDEN_SPLITS)
            if bad:
                raise PermissionError(
                    f"Stream adaptation boundary violation: split(s) {bad} cannot enter adaptation stream."
                )
        object.__setattr__(self, "clips_df", self.clips_df.copy(deep=True))

    @classmethod
    def from_manifest(cls, df: pd.DataFrame, window_id: int) -> "UnlabelledStreamBatch":
        """Build an unlabelled stream batch after verifying split hygiene and dropping transcript columns."""
        if "split" in df.columns:
            splits = {str(s).strip().lower() for s in df["split"].dropna().unique()}
            bad = sorted(splits & _STREAM_FORBIDDEN_SPLITS)
            if bad:
                raise PermissionError(
                    f"Cannot construct UnlabelledStreamBatch from protected split(s) {bad}."
                )
        drop_cols = [c for c in df.columns if c in _TRANSCRIPT_COLS]
        cleaned = df.drop(columns=drop_cols).copy(deep=True)
        return cls(window_id=int(window_id), clips_df=cleaned)

    @property
    def clip_count(self) -> int:
        return int(len(self.clips_df))

    @property
    def clip_ids(self) -> list[str]:
        return self.clips_df["clip_id"].astype(str).tolist()

    def to_unlabelled_dataframe(self) -> pd.DataFrame:
        return self.clips_df.copy(deep=True)


class CanaryEvalFrame:
    """Architectural Canary Sentinel firewall permitting supervised gate checks only on Canary splits."""

    def __init__(self, df: pd.DataFrame, *, require_conv: bool = True, require_refs: bool = True) -> None:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("CanaryEvalFrame requires a pandas DataFrame.")
        _assert_canary_only_inputs(df)
        if "split" in df.columns:
            splits = {str(s).strip().lower() for s in df["split"].dropna().unique()}
            if "stream" in splits or "adapt" in splits:
                raise PermissionError(
                    f"Canary firewall violation: adaptation split(s) {sorted(splits)} cannot enter Canary gate."
                )
        if "stratum" not in df.columns or "clip_id" not in df.columns:
            raise ValueError("CanaryEvalFrame requires 'clip_id' and 'stratum' columns.")
        if require_conv and resolve_conv_col(df) is None:
            raise ValueError("CanaryEvalFrame requires 'conv_id' or 'conversation_id'.")
        if require_refs and "ref" not in df.columns:
            raise ValueError("CanaryEvalFrame requires 'ref' transcripts for Canary validation.")
        self._df = df.sort_values("clip_id").reset_index(drop=True).copy(deep=True)

    @property
    def clip_ids(self) -> set[str]:
        return set(self._df["clip_id"].astype(str))

    @property
    def speaker_ids(self) -> set[str]:
        if "speaker_id" not in self._df.columns:
            return set()
        return set(self._df["speaker_id"].astype(str))

    @property
    def conv_ids(self) -> set[str]:
        col = resolve_conv_col(self._df)
        return set(self._df[col].astype(str)) if col is not None else set()

    def to_dataframe(self) -> pd.DataFrame:
        return self._df.copy(deep=True)

    def assert_disjoint_from(self, vault: "SealedHeldOutVault") -> None:
        """Fail closed if any clip, speaker, or conversation overlaps between Canary and Held-Out vault."""
        overlap_clips = self.clip_ids & vault.clip_ids
        overlap_speakers = self.speaker_ids & vault.speaker_ids
        overlap_convs = self.conv_ids & vault.conv_ids
        if overlap_clips or overlap_speakers or overlap_convs:
            raise PermissionError(
                f"Canary/Held-Out partition overlap detected: clips={len(overlap_clips)}, "
                f"speakers={len(overlap_speakers)}, convs={len(overlap_convs)}"
            )


class SealedHeldOutVault:
    """Private architectural vault keeping Held-Out reference transcripts inaccessible to adaptation and DSG."""

    def __init__(self, heldout_df: pd.DataFrame, *, split_label: str = "test_heldout", require_conv: bool = True) -> None:
        if not isinstance(heldout_df, pd.DataFrame) or heldout_df.empty:
            raise ValueError("SealedHeldOutVault requires a non-empty DataFrame.")
        if "split" in heldout_df.columns:
            splits = {str(s).strip().lower() for s in heldout_df["split"].dropna().unique()}
            bad = sorted(splits & _HELDOUT_FORBIDDEN_SPLITS)
            if bad:
                raise PermissionError(
                    f"SealedHeldOutVault cannot contain Canary/stream split(s) {bad}."
                )
        for req in ("clip_id", "stratum", "ref"):
            if req not in heldout_df.columns:
                raise ValueError(f"SealedHeldOutVault missing required column {req!r}.")
        conv_col = resolve_conv_col(heldout_df)
        if require_conv and conv_col is None:
            raise ValueError("SealedHeldOutVault requires 'conv_id' or 'conversation_id'.")

        clean = heldout_df.sort_values("clip_id").reset_index(drop=True).copy(deep=True)
        if clean["clip_id"].astype(str).duplicated().any():
            raise ValueError("SealedHeldOutVault requires unique 'clip_id' entries.")
        clean["split"] = str(split_label)

        self._split_label = str(split_label)
        self._conv_col = conv_col
        self.__refs: dict[str, str] = dict(
            zip(clean["clip_id"].astype(str), clean["ref"].astype(str))
        )
        drop_cols = [c for c in clean.columns if c in _TRANSCRIPT_COLS]
        self._public_manifest = clean.drop(columns=drop_cols).copy(deep=True)

    @property
    def split_label(self) -> str:
        return self._split_label

    @property
    def clip_ids(self) -> set[str]:
        return set(self._public_manifest["clip_id"].astype(str))

    @property
    def speaker_ids(self) -> set[str]:
        if "speaker_id" not in self._public_manifest.columns:
            return set()
        return set(self._public_manifest["speaker_id"].astype(str))

    @property
    def conv_ids(self) -> set[str]:
        if self._conv_col is None:
            return set()
        return set(self._public_manifest[self._conv_col].astype(str))

    def unlabelled_eval_manifest(self) -> pd.DataFrame:
        """Return transcript-free metadata for frozen model inference only (never usable by DSG or adapters)."""
        out = self._public_manifest.copy(deep=True)
        out["split"] = self._split_label
        return out

    def _score_predictions_with_token(
        self,
        pred_df: pd.DataFrame,
        token: object,
        *,
        window_id: int | None = None,
    ) -> pd.DataFrame:
        """Token-protected offline scoring callable exclusively by IsolatedOfflineEvaluator."""
        if token is not _OFFLINE_EVAL_TOKEN:
            raise PermissionError("SealedHeldOutVault transcripts are accessible only to IsolatedOfflineEvaluator.")
        if "clip_id" not in pred_df.columns or "hyp" not in pred_df.columns:
            raise ValueError("Prediction DataFrame requires 'clip_id' and 'hyp'.")

        meta = self._public_manifest.set_index("clip_id")
        rows: list[dict[str, Any]] = []
        for rec in pred_df.to_dict("records"):
            cid = str(rec["clip_id"])
            if cid not in self.__refs:
                raise KeyError(f"clip_id {cid!r} missing from SealedHeldOutVault.")
            m_row = meta.loc[cid]
            ref_txt = self.__refs[cid]
            hyp_txt = str(rec.get("hyp", ""))
            subs, dels, ins, _hits, ref_words = v2_word_edit_counts(ref_txt, hyp_txt)
            row = {
                "clip_id": cid,
                "stratum": str(m_row["stratum"]),
                "speaker_id": str(m_row["speaker_id"]) if "speaker_id" in m_row else "",
                "split": self._split_label,
                "offline_audit_only": True,
                "hyp": hyp_txt,
                "subs": int(subs),
                "dels": int(dels),
                "ins": int(ins),
                "ref_words": int(ref_words),
                "mean_entropy": float(rec.get("mean_entropy", np.nan)),
                "blank_ratio": float(rec.get("blank_ratio", np.nan)),
                "mean_max_prob": float(rec.get("mean_max_prob", np.nan)),
            }
            if self._conv_col is not None:
                row[self._conv_col] = str(m_row[self._conv_col])
            if window_id is not None:
                row["window"] = int(window_id)
            elif "window" in rec:
                row["window"] = int(rec["window"])
            rows.append(row)
        return pd.DataFrame(rows).sort_values("clip_id").reset_index(drop=True)


def classify_gate_usefulness(
    gate_accepted: bool,
    delta_wer_vs_live: float,
    ci_low: float,
    ci_high: float,
) -> dict[str, Any]:
    """Classify one counterfactual candidate window into Stage 3A/V2 usefulness outcome categories."""
    eps = 1e-12
    accepted = bool(gate_accepted)
    delta = float(delta_wer_vs_live)
    lo = float(ci_low)
    hi = float(ci_high)

    if accepted:
        if delta < -eps:
            label = "useful_accept"
            confirmed = bool(hi < -eps)
        elif delta > eps:
            if lo > eps:
                label = "confirmed_false_safe_accept"
                confirmed = True
            else:
                label = "uncertain_regression"
                confirmed = False
        else:
            label = "neutral_accept"
            confirmed = False
    else:
        if delta > eps:
            label = "useful_rejection"
            confirmed = bool(lo > eps)
        elif delta < -eps:
            label = "missed_gain_rejection"
            confirmed = bool(hi < -eps)
        else:
            label = "neutral_rejection"
            confirmed = False

    return {
        "gate_accepted": accepted,
        "usefulness_label": label,
        "confirmed_by_ci": bool(confirmed),
        "is_point_harmful": bool(delta > eps),
        "is_confirmed_harmful": bool(lo > eps),
        "is_point_beneficial": bool(delta < -eps),
        "is_confirmed_beneficial": bool(hi < -eps),
    }


def apply_holm_bonferroni(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Apply Holm-Bonferroni step-down FWER adjustment across a family of named p-values."""
    valid_items = [(k, float(v)) for k, v in p_values.items() if v is not None and np.isfinite(float(v))]
    valid_items.sort(key=lambda kv: kv[1])
    m = len(valid_items)

    adjusted_map: dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p_val) in enumerate(valid_items):
        scaled = min(1.0, p_val * float(m - idx))
        running_max = max(running_max, scaled)
        adjusted_map[name] = float(running_max)

    out: dict[str, dict[str, Any]] = {}
    for name, raw_v in p_values.items():
        raw_f = float(raw_v) if raw_v is not None else float("nan")
        if name in adjusted_map:
            adj = adjusted_map[name]
            out[name] = {
                "raw_p": raw_f,
                "holm_adjusted_p": adj,
                "reject_at_alpha": bool(adj < alpha),
                "alpha": float(alpha),
            }
        else:
            out[name] = {
                "raw_p": float("nan"),
                "holm_adjusted_p": float("nan"),
                "reject_at_alpha": False,
                "alpha": float(alpha),
            }
    return out


def aggregate_multi_seed_clip_counts(seed_dfs: dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Average (subs, dels, ins, ref_words) per clip_id across stream seeds per V2_RESEARCH_PROTOCOL_SPEC 3.1."""
    if not seed_dfs:
        raise ValueError("seed_dfs must be non-empty.")
    ordered_seeds = sorted(seed_dfs.keys())
    base = seed_dfs[ordered_seeds[0]].sort_values("clip_id").reset_index(drop=True)
    conv_col = resolve_conv_col(base)

    clip_ids = base["clip_id"].astype(str).to_numpy()
    sums = {col: np.zeros(len(base), dtype=np.float64) for col in ("subs", "dels", "ins", "ref_words")}
    for s in ordered_seeds:
        cur = seed_dfs[s].sort_values("clip_id").reset_index(drop=True)
        if not np.array_equal(cur["clip_id"].astype(str).to_numpy(), clip_ids):
            raise ValueError(f"clip_id alignment mismatch for seed {s}.")
        for col in sums:
            sums[col] += cur[col].to_numpy(dtype=np.float64)

    n_seeds = float(len(ordered_seeds))
    out = pd.DataFrame({
        "clip_id": base["clip_id"].astype(str),
        "stratum": base["stratum"].astype(str),
        "speaker_id": base["speaker_id"].astype(str) if "speaker_id" in base.columns else "",
        "subs": sums["subs"] / n_seeds,
        "dels": sums["dels"] / n_seeds,
        "ins": sums["ins"] / n_seeds,
        "ref_words": sums["ref_words"] / n_seeds,
    })
    if conv_col is not None:
        out[conv_col] = base[conv_col].astype(str)
    if "split" in base.columns:
        out["split"] = base["split"].astype(str)
    return out


def _unstratified_rejection_conv_bootstrap(
    arm_a_df: pd.DataFrame,
    arm_b_df: pd.DataFrame,
    arm_a_name: str,
    arm_b_name: str,
    strata: list[str],
    n_bootstrap: int,
    seed: int,
    max_attempts_factor: int = 50,
) -> dict[str, Any]:
    """Unstratified whole-conversation paired bootstrap rejecting draws missing any stratum."""
    arm_names, ref_df, sorted_dfs, conv_col = _validate_aligned_arm_dfs(
        {arm_b_name: arm_b_df, arm_a_name: arm_a_df},
        require_conv=True,
        require_speaker=False,
    )
    assert conv_col is not None
    conv_ids = sorted(ref_df[conv_col].astype(str).unique().tolist())
    err_mats, ref_mats = {}, {}
    for name in arm_names:
        err_mats[name], ref_mats[name] = _aggregate_conversation_matrices(sorted_dfs[name], conv_ids, conv_col, strata)

    rng = np.random.default_rng(seed)
    n_conv = len(conv_ids)
    n_strata = len(strata)
    ref_baseline = ref_mats[arm_names[0]]

    valid_draws: list[np.ndarray] = []
    collected = 0
    total_proposed = 0
    invalid_missing_stratum_draws = 0
    extra_valid_draws_discarded = 0
    max_proposed = int(n_bootstrap) * max_attempts_factor

    while collected < int(n_bootstrap) and total_proposed < max_proposed:
        batch_b = min(max(2000, (int(n_bootstrap) - collected) * 2), 50_000)
        draws = rng.integers(0, n_conv, size=(batch_b, n_conv))
        total_proposed += batch_b
        stratum_refs = ref_baseline[draws].sum(axis=1)  # (batch_b, n_strata)
        keep_mask = (stratum_refs > 0.0).all(axis=1)
        kept = draws[keep_mask]
        n_valid_chunk = int(len(kept))
        invalid_missing_stratum_draws += int(batch_b - n_valid_chunk)
        if n_valid_chunk > 0:
            need = min(n_valid_chunk, int(n_bootstrap) - collected)
            extra_valid_draws_discarded += int(n_valid_chunk - need)
            valid_draws.append(kept[:need])
            collected += need

    invalid_rej_rate = float(invalid_missing_stratum_draws / max(1, total_proposed))
    unused_valid_frac = float(extra_valid_draws_discarded / max(1, total_proposed))
    if collected == 0:
        return {
            "valid_draws": 0,
            "valid_draws_retained": 0,
            "proposed_draws": int(total_proposed),
            "total_proposed_draws": int(total_proposed),
            "invalid_missing_stratum_draws": int(invalid_missing_stratum_draws),
            "extra_valid_draws_discarded": int(extra_valid_draws_discarded),
            "rejection_rate": invalid_rej_rate,
            "invalid_rejection_rate": invalid_rej_rate,
            "unused_valid_draw_fraction": unused_valid_frac,
        }

    sampled = np.concatenate(valid_draws, axis=0)
    b_ov, _b_st, b_dp, _b_w, _b_b = _compute_boot_metrics_from_group_matrices(
        arm_names, err_mats, ref_mats, sampled, collected, n_strata
    )
    d_ov = b_ov[arm_a_name] - b_ov[arm_b_name]
    d_dp = b_dp[arm_a_name] - b_dp[arm_b_name]
    return {
        "valid_draws": int(collected),
        "valid_draws_retained": int(collected),
        "proposed_draws": int(total_proposed),
        "total_proposed_draws": int(total_proposed),
        "invalid_missing_stratum_draws": int(invalid_missing_stratum_draws),
        "extra_valid_draws_discarded": int(extra_valid_draws_discarded),
        "rejection_rate": invalid_rej_rate,
        "invalid_rejection_rate": invalid_rej_rate,
        "unused_valid_draw_fraction": unused_valid_frac,
        "overall_wer": {
            "boot_mean": float(np.nanmean(d_ov)),
            "ci_95": [float(np.nanpercentile(d_ov, 2.5)), float(np.nanpercentile(d_ov, 97.5))],
        },
        "disparity": {
            "boot_mean": float(np.nanmean(d_dp)),
            "ci_95": [float(np.nanpercentile(d_dp, 2.5)), float(np.nanpercentile(d_dp, 97.5))],
        },
    }


def _compute_observed_arm_summary(df: pd.DataFrame, strata: list[str]) -> dict[str, Any]:
    overall = pooled_wer_from_counts(df["subs"].to_numpy(), df["dels"].to_numpy(), df["ins"].to_numpy(), df["ref_words"].to_numpy())
    stratum_wers: dict[str, float] = {}
    for g in strata:
        sub = df[df["stratum"].astype(str) == g]
        stratum_wers[g] = pooled_wer_from_counts(
            sub["subs"].to_numpy(), sub["dels"].to_numpy(), sub["ins"].to_numpy(), sub["ref_words"].to_numpy()
        )
    disp, worst_g, best_g = compute_disparity(stratum_wers)
    return {
        "overall_wer": float(overall),
        "stratum_wers": stratum_wers,
        "disparity": float(disp),
        "worst_group": worst_g,
        "worst_wer": float(stratum_wers[worst_g]) if worst_g else float("nan"),
        "best_group": best_g,
        "best_wer": float(stratum_wers[best_g]) if best_g else float("nan"),
    }


def _compute_jackknife_accel_and_se(jack_diffs: np.ndarray | None) -> tuple[float, float, int]:
    """Compute leave-one-cluster-out jackknife SE and BCa acceleration constant a."""
    if jack_diffs is None or len(jack_diffs) < 2:
        return 0.0, float("nan"), 0
    vals = np.asarray(jack_diffs, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    n = len(vals)
    if n < 2:
        return 0.0, float("nan"), n
    mean_j = float(np.mean(vals))
    diff = vals - mean_j
    ssq = float(np.sum(diff * diff))
    se_jack = float(np.sqrt(((n - 1.0) / n) * ssq))
    if ssq <= 1e-24:
        return 0.0, se_jack, n
    u = mean_j - vals  # influence direction matching Efron & Tibshirani Eq. 14.15
    accel = float(np.sum(u**3) / (6.0 * (np.sum(u**2) ** 1.5)))
    return accel, se_jack, n


def _compute_conv_jackknife_diffs(
    err_a: np.ndarray,
    ref_a: np.ndarray,
    err_b: np.ndarray,
    ref_b: np.ndarray,
    strata: list[str],
    high_g: str | None = None,
    low_g: str | None = None,
) -> dict[str, Any]:
    """Exact leave-one-conversation-out vector estimates across all N_conv clusters (<1 ms)."""
    n_conv, n_strata = err_a.shape
    ea_tot, ra_tot = err_a.sum(axis=0), ref_a.sum(axis=0)
    eb_tot, rb_tot = err_b.sum(axis=0), ref_b.sum(axis=0)

    ea_loo = ea_tot[None, :] - err_a  # (N_conv, n_strata)
    ra_loo = ra_tot[None, :] - ref_a
    eb_loo = eb_tot[None, :] - err_b
    rb_loo = rb_tot[None, :] - ref_b

    with np.errstate(divide="ignore", invalid="ignore"):
        ov_a = ea_loo.sum(axis=1) / np.where(ra_loo.sum(axis=1) > 0, ra_loo.sum(axis=1), np.nan)
        ov_b = eb_loo.sum(axis=1) / np.where(rb_loo.sum(axis=1) > 0, rb_loo.sum(axis=1), np.nan)
        st_a = ea_loo / np.where(ra_loo > 0, ra_loo, np.nan)
        st_b = eb_loo / np.where(rb_loo > 0, rb_loo, np.nan)

    dp_a = np.nanmax(st_a, axis=1) - np.nanmin(st_a, axis=1)
    dp_b = np.nanmax(st_b, axis=1) - np.nanmin(st_b, axis=1)
    out = {
        "overall": ov_a - ov_b,
        "disparity": dp_a - dp_b,
        "worst": np.nanmax(st_a, axis=1) - np.nanmax(st_b, axis=1),
        "best": np.nanmin(st_a, axis=1) - np.nanmin(st_b, axis=1),
        "strata": {g: (st_a[:, idx] - st_b[:, idx]) for idx, g in enumerate(strata)},
        "fixed": None,
    }
    if high_g in strata and low_g in strata and high_g != low_g:
        ih, il = strata.index(high_g), strata.index(low_g)
        out["fixed"] = (st_a[:, ih] - st_a[:, il]) - (st_b[:, ih] - st_b[:, il])
    return out


def _summarize_metric_array(
    arr: np.ndarray,
    obs_diff: float,
    *,
    jack_diffs: np.ndarray | None = None,
    non_inferiority_margin: float | None = None,
) -> dict[str, Any]:
    from scipy.stats import norm, t as student_t

    valid = arr[np.isfinite(arr)]
    n_boot = max(1, len(valid))
    b_mean = float(np.mean(valid)) if len(valid) else float("nan")
    ci_lo = float(np.percentile(valid, 2.5)) if len(valid) else float("nan")
    ci_hi = float(np.percentile(valid, 97.5)) if len(valid) else float("nan")

    # Reflected basic / pivotal bootstrap CI (explicitly NOT BCa)
    ci_basic_lo = float(2.0 * obs_diff - ci_hi)
    ci_basic_hi = float(2.0 * obs_diff - ci_lo)

    # Genuine BCa interval via leave-one-conversation-out jackknife acceleration
    accel, se_jack, n_clusters = _compute_jackknife_accel_and_se(jack_diffs)
    if len(valid) > 10 and np.isfinite(obs_diff):
        prop_lt = float(np.mean(valid < obs_diff))
        prop_lt_clamped = float(np.clip(prop_lt, 0.5 / n_boot, 1.0 - 0.5 / n_boot))
        z0 = float(norm.ppf(prop_lt_clamped))
        bca_bounds = []
        for q_alpha in (0.025, 0.975):
            z_a = float(norm.ppf(q_alpha))
            num = z0 + z_a
            denom = 1.0 - accel * num
            if abs(denom) < 1e-8:
                adj_p = q_alpha
            else:
                adj_p = float(norm.cdf(z0 + (num / denom)))
            adj_p = float(np.clip(adj_p, 0.0, 1.0))
            bca_bounds.append(float(np.percentile(valid, 100.0 * adj_p)))
        ci_bca = [bca_bounds[0], bca_bounds[1]]
    else:
        ci_bca = [ci_lo, ci_hi]

    boot_prob_worse = float(np.mean(valid > 0.0)) if len(valid) else float("nan")
    # Hall & Wilson (1991) null-centered bootstrap two-sided test (translation calibration)
    centered_null = valid - b_mean
    p_two_sided_centered = float(np.mean(np.abs(centered_null) >= abs(float(obs_diff)))) if len(valid) else float("nan")

    # Studentized cluster-jackknife t-test (df = N_conv - 1) & studentized bootstrap p-value
    boot_se_fallback = float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0
    se_ref = se_jack if (np.isfinite(se_jack) and se_jack > 0.0) else boot_se_fallback
    if np.isfinite(se_ref) and se_ref > 1e-12 and n_clusters >= 2:
        t_stat = float(abs(obs_diff) / se_ref)
        p_two_sided_t = float(2.0 * student_t.sf(t_stat, df=n_clusters - 1))
        t_boot = np.abs(valid - b_mean) / se_ref
        p_two_sided_stud = float(np.mean(t_boot >= t_stat))
    elif abs(obs_diff) <= 1e-12:
        p_two_sided_t = 1.0
        p_two_sided_stud = 1.0
    else:
        p_two_sided_t = p_two_sided_centered
        p_two_sided_stud = p_two_sided_centered

    # Primary two-sided p-value: cluster-calibrated Student-t when cluster jackknife is defined, else Hall-Wilson centered
    p_primary = p_two_sided_t if (np.isfinite(se_jack) and n_clusters >= 2) else p_two_sided_centered
    p_disp = "< 0.001" if p_primary < 0.001 else f"{p_primary:.4f}"

    res: dict[str, Any] = {
        "observed_diff": float(obs_diff),
        "boot_mean": b_mean,
        "jensen_bias": float(b_mean - obs_diff),
        "jackknife_se": float(se_jack) if np.isfinite(se_jack) else float("nan"),
        "bca_acceleration": float(accel),
        "ci_95": [ci_lo, ci_hi],
        "ci_95_basic": [ci_basic_lo, ci_basic_hi],
        "ci_95_bca": ci_bca,
        "boot_prob_worse": boot_prob_worse,
        "boot_prob_better_or_equal": float(np.mean(valid <= 0.0)) if len(valid) else float("nan"),
        "p_two_sided": float(p_primary),
        "p_two_sided_display": p_disp,
        "p_two_sided_centered_hall_wilson": float(p_two_sided_centered),
        "p_two_sided_studentized_boot": float(p_two_sided_stud),
        "p_two_sided_cluster_t": float(p_two_sided_t),
    }
    if non_inferiority_margin is not None:
        margin = float(non_inferiority_margin)
        # Descriptive bootstrap exceedance probability (NOT labeled a frequentist p-value)
        boot_exceed = float(np.mean(valid >= margin)) if len(valid) else float("nan")
        if np.isfinite(se_jack) and se_jack > 1e-12 and n_clusters >= 2:
            t_ni = float((obs_diff - margin) / se_jack)
            ni_p_t = float(student_t.cdf(t_ni, df=n_clusters - 1))
        elif n_clusters >= 2 and obs_diff < margin:
            ni_p_t = 0.0
        elif n_clusters >= 2:
            ni_p_t = 1.0
        else:
            ni_p_t = boot_exceed

        ucb_bca = float(ci_bca[1])
        ucb_pct = float(ci_hi)
        res["non_inferiority_margin"] = margin
        res["boot_prob_exceeds_ni_margin"] = boot_exceed
        res["ni_ucb_975_pct"] = ucb_pct
        res["ni_ucb_975_bca"] = ucb_bca
        res["ni_p_value_cluster_t"] = float(ni_p_t)
        res["ni_p_value_display"] = "< 0.001" if ni_p_t < 0.001 else f"{ni_p_t:.4f}"
        # NI declared strictly when both 97.5% one-sided BCa UCB < margin AND cluster-t one-sided p < 0.025
        res["non_inferior_at_alpha_025"] = bool((ucb_bca < margin) and (ni_p_t < 0.025))
    return res


def summarize_v2_paired_contrast(
    arm_a_df: pd.DataFrame,
    arm_b_df: pd.DataFrame,
    arm_a_name: str = "cand",
    arm_b_name: str = "ref",
    *,
    strata: list[str] | None = None,
    fixed_high_stratum: str | None = None,
    fixed_low_stratum: str | None = None,
    n_bootstrap: int = 20_000,
    seed: int = 42,
    resampling_method: str = "unstratified_rejection",
    non_inferiority_margin: float = NI_MARGIN_DEFAULT,
    is_primary_non_inferiority: bool = False,
    include_rarest_block_sensitivity: bool = False,
    include_unstratified_sensitivity: bool = False,
    include_speaker_sensitivity: bool = False,
    precomputed_boot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute v2 paired cluster-bootstrap contrast (unstratified rejection primary, BCa/basic CIs, cluster-t NI)."""
    if strata is None:
        strata = sorted(arm_a_df["stratum"].astype(str).unique().tolist())
    obs_a = _compute_observed_arm_summary(arm_a_df, strata)
    obs_b = _compute_observed_arm_summary(arm_b_df, strata)

    _, ref_df, sorted_dfs, conv_col = _validate_aligned_arm_dfs(
        {arm_b_name: arm_b_df, arm_a_name: arm_a_df}, require_conv=True, require_speaker=False
    )
    assert conv_col is not None
    conv_ids = sorted(ref_df[conv_col].astype(str).unique().tolist())
    err_a, ref_a = _aggregate_conversation_matrices(sorted_dfs[arm_a_name], conv_ids, conv_col, strata)
    err_b, ref_b = _aggregate_conversation_matrices(sorted_dfs[arm_b_name], conv_ids, conv_col, strata)

    if precomputed_boot is None:
        boot = _chunked_paired_conversation_bootstrap(
            {arm_b_name: arm_b_df, arm_a_name: arm_a_df},
            strata=strata,
            n_bootstrap=n_bootstrap,
            seed=seed,
            resampling_method=resampling_method,
        )
    else:
        boot = precomputed_boot

    d_overall = boot["boot_overall"][arm_a_name] - boot["boot_overall"][arm_b_name]
    d_disp = boot["boot_disparity"][arm_a_name] - boot["boot_disparity"][arm_b_name]
    d_worst = boot["boot_worst"][arm_a_name] - boot["boot_worst"][arm_b_name]
    d_best = boot["boot_best"][arm_a_name] - boot["boot_best"][arm_b_name]

    # Quantify max/min swap frequency on boot_strata
    cand_strata_mat = boot["boot_strata"][arm_a_name]
    cand_argmax_idx = np.nanargmax(cand_strata_mat, axis=1)
    cand_argmin_idx = np.nanargmin(cand_strata_mat, axis=1)
    obs_worst_idx = strata.index(obs_a["worst_group"]) if obs_a["worst_group"] in strata else -1
    obs_best_idx = strata.index(obs_a["best_group"]) if obs_a["best_group"] in strata else -1
    worst_swap_freq = float(np.mean(cand_argmax_idx != obs_worst_idx)) if obs_worst_idx >= 0 else 0.0
    best_swap_freq = float(np.mean(cand_argmin_idx != obs_best_idx)) if obs_best_idx >= 0 else 0.0

    # Fixed-identity disparity contrast (free of max/min rank-swap bias)
    high_g = fixed_high_stratum if (fixed_high_stratum in strata) else obs_b["worst_group"]
    low_g = fixed_low_stratum if (fixed_low_stratum in strata) else obs_b["best_group"]
    jack = _compute_conv_jackknife_diffs(err_a, ref_a, err_b, ref_b, strata, high_g=high_g, low_g=low_g)

    fixed_disp_info: dict[str, Any] = {}
    if high_g in strata and low_g in strata and high_g != low_g:
        ih, il = strata.index(high_g), strata.index(low_g)
        obs_fixed_a = obs_a["stratum_wers"][high_g] - obs_a["stratum_wers"][low_g]
        obs_fixed_b = obs_b["stratum_wers"][high_g] - obs_b["stratum_wers"][low_g]
        d_fixed = (
            (boot["boot_strata"][arm_a_name][:, ih] - boot["boot_strata"][arm_a_name][:, il])
            - (boot["boot_strata"][arm_b_name][:, ih] - boot["boot_strata"][arm_b_name][:, il])
        )
        fixed_disp_info = {
            "high_stratum": high_g,
            "low_stratum": low_g,
            **_summarize_metric_array(d_fixed, obs_fixed_a - obs_fixed_b, jack_diffs=jack["fixed"]),
        }

    stratum_diffs = {}
    for idx, g in enumerate(strata):
        arr_g = boot["boot_strata"][arm_a_name][:, idx] - boot["boot_strata"][arm_b_name][:, idx]
        obs_g = obs_a["stratum_wers"][g] - obs_b["stratum_wers"][g]
        stratum_diffs[g] = _summarize_metric_array(arr_g, obs_g, jack_diffs=jack["strata"][g])

    disparity_stats = _summarize_metric_array(
        d_disp, obs_a["disparity"] - obs_b["disparity"], jack_diffs=jack["disparity"]
    )
    disparity_stats["worst_argmax_swap_freq"] = worst_swap_freq
    disparity_stats["best_argmin_swap_freq"] = best_swap_freq

    out: dict[str, Any] = {
        "contrast": f"{arm_a_name}_vs_{arm_b_name}",
        "arm_a": arm_a_name,
        "arm_b": arm_b_name,
        "cluster_unit": boot["cluster_unit"],
        "resampling_method": boot.get("resampling_method", resampling_method),
        "mixed_stratum_conversations": boot.get("mixed_stratum_conversations", 0),
        "total_proposed_draws": boot.get("total_proposed_draws", boot.get("proposed_draws", 0)),
        "invalid_missing_stratum_draws": boot.get("invalid_missing_stratum_draws", 0),
        "valid_draws_retained": boot.get("valid_draws_retained", boot.get("n_bootstrap", 0)),
        "extra_valid_draws_discarded": boot.get("extra_valid_draws_discarded", 0),
        "bootstrap_rejection_rate": boot.get("invalid_rejection_rate", boot.get("rejection_rate", 0.0)),
        "invalid_rejection_rate": boot.get("invalid_rejection_rate", boot.get("rejection_rate", 0.0)),
        "unused_valid_draw_fraction": boot.get("unused_valid_draw_fraction", 0.0),
        "n_bootstrap": int(boot["n_bootstrap"]),
        "total_conversations": int(boot.get("total_conversations", 0)),
        "conversation_counts": boot.get("conversation_counts", {}),
        "conversation_block_counts": boot.get("conversation_block_counts", {}),
        "speaker_counts": boot.get("speaker_counts", {}),
        "clip_counts": boot.get("clip_counts", {}),
        "observed_arm_a": obs_a,
        "observed_arm_b": obs_b,
        "is_primary_non_inferiority": bool(is_primary_non_inferiority),
        "non_inferiority_role": "primary" if is_primary_non_inferiority else "secondary",
        "overall_wer_diff": _summarize_metric_array(
            d_overall,
            obs_a["overall_wer"] - obs_b["overall_wer"],
            jack_diffs=jack["overall"],
            non_inferiority_margin=non_inferiority_margin,
        ),
        "disparity_diff": disparity_stats,
        "fixed_extreme_disparity_diff": fixed_disp_info,
        "worst_group_diff": _summarize_metric_array(d_worst, obs_a["worst_wer"] - obs_b["worst_wer"], jack_diffs=jack["worst"]),
        "best_group_diff": _summarize_metric_array(d_best, obs_a["best_wer"] - obs_b["best_wer"], jack_diffs=jack["best"]),
        "stratum_wer_diff": stratum_diffs,
    }

    if include_rarest_block_sensitivity or include_unstratified_sensitivity:
        rb_boot = _chunked_paired_conversation_bootstrap(
            {arm_b_name: arm_b_df, arm_a_name: arm_a_df},
            strata=strata,
            n_bootstrap=min(n_bootstrap, 20_000),
            seed=seed,
            resampling_method="rarest_block",
        )
        out["rarest_block_sensitivity"] = {
            "resampling_method": "rarest_block",
            "conversation_block_counts": rb_boot["conversation_block_counts"],
            "overall_wer": _summarize_metric_array(
                rb_boot["boot_overall"][arm_a_name] - rb_boot["boot_overall"][arm_b_name],
                obs_a["overall_wer"] - obs_b["overall_wer"],
                jack_diffs=jack["overall"],
            ),
            "disparity": _summarize_metric_array(
                rb_boot["boot_disparity"][arm_a_name] - rb_boot["boot_disparity"][arm_b_name],
                obs_a["disparity"] - obs_b["disparity"],
                jack_diffs=jack["disparity"],
            ),
        }

    if include_speaker_sensitivity and "speaker_id" in arm_a_df.columns and arm_a_df["speaker_id"].astype(str).str.strip().ne("").all():
        spk_boot = paired_speaker_cluster_bootstrap(
            {arm_b_name: arm_b_df, arm_a_name: arm_a_df},
            strata=strata,
            n_bootstrap=min(n_bootstrap, 10_000),
            seed=seed,
        )
        out["speaker_sensitivity"] = {
            "speaker_counts": spk_boot["speaker_counts"],
            "overall_wer_diff": _summarize_metric_array(
                spk_boot["boot_overall"][arm_a_name] - spk_boot["boot_overall"][arm_b_name],
                obs_a["overall_wer"] - obs_b["overall_wer"],
                non_inferiority_margin=non_inferiority_margin,
            ),
            "disparity_diff": _summarize_metric_array(
                spk_boot["boot_disparity"][arm_a_name] - spk_boot["boot_disparity"][arm_b_name],
                obs_a["disparity"] - obs_b["disparity"],
            ),
        }

    return out


class IsolatedOfflineEvaluator:
    """Offline counterfactual and held-out evaluator architecturally barred from influencing DSG or adapters."""

    def __init__(
        self,
        vault: SealedHeldOutVault,
        *,
        strata: list[str] | None = None,
        n_bootstrap: int = 5_000,
        seed: int = 42,
    ) -> None:
        if not isinstance(vault, SealedHeldOutVault):
            raise TypeError("IsolatedOfflineEvaluator requires a SealedHeldOutVault.")
        self._vault = vault
        self._strata = strata
        self._n_bootstrap = int(n_bootstrap)
        self._seed = int(seed)
        self._counterfactual_records: list[dict[str, Any]] = []

    def score_predictions(self, pred_df: pd.DataFrame, *, window_id: int | None = None) -> pd.DataFrame:
        return self._vault._score_predictions_with_token(pred_df, _OFFLINE_EVAL_TOKEN, window_id=window_id)

    def evaluate_counterfactual_window(
        self,
        static_scored_df: pd.DataFrame,
        live_scored_df: pd.DataFrame,
        cand_pred_df: pd.DataFrame,
        gate_accepted: bool,
        window_id: int,
        *,
        rejection_reason: str = "",
        n_bootstrap: int | None = None,
    ) -> dict[str, Any]:
        """Score pre-rollback candidate on SealedHeldOutVault AFTER Canary gate decision is finalized."""
        cand_scored = self.score_predictions(cand_pred_df, window_id=window_id)
        boot_b = int(n_bootstrap or self._n_bootstrap)
        contrast_live = summarize_v2_paired_contrast(
            cand_scored,
            live_scored_df,
            arm_a_name="cand",
            arm_b_name="live",
            strata=self._strata,
            n_bootstrap=boot_b,
            seed=self._seed + int(window_id),
        )
        contrast_static = summarize_v2_paired_contrast(
            cand_scored,
            static_scored_df,
            arm_a_name="cand",
            arm_b_name="static",
            strata=self._strata,
            n_bootstrap=boot_b,
            seed=self._seed + 100 + int(window_id),
        )
        ov_live = contrast_live["overall_wer_diff"]
        ov_stat = contrast_static["overall_wer_diff"]
        usefulness = classify_gate_usefulness(
            gate_accepted=bool(gate_accepted),
            delta_wer_vs_live=ov_live["observed_diff"],
            ci_low=ov_live["ci_95"][0],
            ci_high=ov_live["ci_95"][1],
        )
        rec = {
            "window": int(window_id),
            "split": self._vault.split_label,
            "offline_audit_only": True,
            "gate_accepted": bool(gate_accepted),
            "rejection_reason": str(rejection_reason),
            "counterfactual_wer": float(contrast_live["observed_arm_a"]["overall_wer"]),
            "heldout_wer": float(contrast_live["observed_arm_a"]["overall_wer"]),
            "live_heldout_wer": float(contrast_live["observed_arm_b"]["overall_wer"]),
            "static_heldout_wer": float(contrast_static["observed_arm_b"]["overall_wer"]),
            "delta_vs_live": float(ov_live["observed_diff"]),
            "delta_vs_live_ci_low": float(ov_live["ci_95"][0]),
            "delta_vs_live_ci_high": float(ov_live["ci_95"][1]),
            "delta_vs_live_boot_prob_worse": float(ov_live["boot_prob_worse"]),
            "delta_vs_static": float(ov_stat["observed_diff"]),
            "delta_vs_static_ci_low": float(ov_stat["ci_95"][0]),
            "delta_vs_static_ci_high": float(ov_stat["ci_95"][1]),
            "delta_disparity_vs_live": float(contrast_live["disparity_diff"]["observed_diff"]),
            "retrospective_label": usefulness["usefulness_label"],
            "is_useful_accept": usefulness["usefulness_label"] == "useful_accept",
            **usefulness,
        }
        self._counterfactual_records.append(rec)
        return rec

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self._counterfactual_records)

    def summarize_usefulness(self) -> dict[str, Any]:
        df = self.to_dataframe()
        if df.empty:
            return {"total_windows": 0}
        n_total = len(df)
        n_acc = int(df["gate_accepted"].sum())
        n_rej = int(n_total - n_acc)
        n_harm_pt = int(df["is_point_harmful"].sum())
        n_harm_conf = int(df["is_confirmed_harmful"].sum())

        rej_harm_pt = int((~df["gate_accepted"] & df["is_point_harmful"]).sum())
        rej_harm_conf = int((~df["gate_accepted"] & df["is_confirmed_harmful"]).sum())
        acc_safe_pt = int((df["gate_accepted"] & ~df["is_point_harmful"]).sum())
        acc_harm_pt = int((df["gate_accepted"] & df["is_point_harmful"]).sum())
        acc_harm_conf = int((df["gate_accepted"] & df["is_confirmed_harmful"]).sum())

        counts = df["usefulness_label"].value_counts().to_dict()
        return {
            "total_windows": int(n_total),
            "accepted_windows": n_acc,
            "rejected_windows": n_rej,
            "category_counts": {str(k): int(v) for k, v in counts.items()},
            "safe_accept_precision_point": float(acc_safe_pt / n_acc) if n_acc > 0 else None,
            "confirmed_safe_accept_precision": float((n_acc - acc_harm_conf) / n_acc) if n_acc > 0 else None,
            "harmful_update_recall_point": float(rej_harm_pt / n_harm_pt) if n_harm_pt > 0 else None,
            "harmful_update_recall_confirmed": float(rej_harm_conf / n_harm_conf) if n_harm_conf > 0 else None,
            "false_safe_rate_among_accepted_point": float(acc_harm_pt / n_acc) if n_acc > 0 else None,
            "false_safe_rate_among_accepted_confirmed": float(acc_harm_conf / n_acc) if n_acc > 0 else None,
            "false_safe_rate_overall_confirmed": float(acc_harm_conf / n_total),
        }

    def export_csv(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_csv(out_path, index=False)
        return out_path


def compute_ni_operating_characteristics(
    paired_se_pp_values: list[float] | tuple[float, ...],
    *,
    n_conv: int = 21,
    margin_pp: float = 0.50,
    alpha_one_sided: float = 0.025,
    true_deltas_pp: tuple[float, ...] = (-0.10, 0.00, 0.10, 0.20, 0.30, 0.50),
) -> dict[str, Any]:
    """Analytical power / operating-characteristic table using exact noncentral-t (nct) and Normal-z approx."""
    from scipy.stats import nct, norm, t as student_t

    df_t = max(1, int(n_conv) - 1)
    z_crit = float(norm.ppf(1.0 - alpha_one_sided))
    t_crit = float(student_t.ppf(1.0 - alpha_one_sided, df=df_t))
    se_max_normal_delta0 = float(margin_pp / z_crit)
    se_max_t_delta0 = float(margin_pp / t_crit)

    rows: list[dict[str, Any]] = []
    for se_pp in paired_se_pp_values:
        se = float(se_pp)
        power_norm_z: dict[str, float] = {}
        power_nct_exact: dict[str, float] = {}
        for d_true in true_deltas_pp:
            key = f"delta_{d_true:+.2f}_pp"
            power_norm_z[key] = float(norm.cdf((margin_pp - z_crit * se - d_true) / max(se, 1e-12)))
            # Under H0: T = (Delta_hat - margin_pp) / SE_hat ~ t_df(nc=0); reject left tail T < -t_crit
            # Under true delta: noncentrality parameter nc = (d_true - margin_pp) / se
            nc_param = float((d_true - margin_pp) / max(se, 1e-12))
            power_nct_exact[key] = float(nct.cdf(-t_crit, df=df_t, nc=nc_param))
        rows.append({
            "paired_se_pp": se,
            "implied_halfwidth_z95_pp": float(z_crit * se),
            "implied_halfwidth_t_df20_pp": float(t_crit * se),
            "passes_delta0_under_normal": bool(z_crit * se < margin_pp),
            "passes_delta0_under_t": bool(t_crit * se < margin_pp),
            "power_normal_z_approx": power_norm_z,
            "power_noncentral_t_exact": power_nct_exact,
        })

    return {
        "n_conv": int(n_conv),
        "df_t": int(df_t),
        "margin_pp": float(margin_pp),
        "alpha_one_sided": float(alpha_one_sided),
        "z_crit": z_crit,
        "t_crit": t_crit,
        "max_tolerable_se_at_delta0_normal_pp": se_max_normal_delta0,
        "max_tolerable_se_at_delta0_t_pp": se_max_t_delta0,
        "rows": rows,
    }

