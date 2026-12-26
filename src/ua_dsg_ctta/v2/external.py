"""v2 Sealed External Evaluations: AppTek 76-Component Guarded Inference, Westbrook By-Corpus, English Dialects."""

from __future__ import annotations

from collections import defaultdict, deque
import re
from typing import Any, Callable

import jiwer
import numpy as np
import pandas as pd
import torch

from ..metrics import paired_speaker_cluster_bootstrap, pooled_wer_from_counts
from .stats import (
    NI_MARGIN_DEFAULT,
    _summarize_metric_array,
    clean_v2_text,
    summarize_v2_paired_contrast,
)

APPTEK_COARSE_STRATA: dict[str, str] = {
    "en-US_General": "NorthAmerica",
    "en-US_Aave": "NorthAmerica",
    "en-US_Southern": "NorthAmerica",
    "en-CA": "NorthAmerica",
    "en-GB": "UK_IE_Inner",
    "en-GB_SCT": "UK_IE_Inner",
    "en-GB_WLS": "UK_IE_Inner",
    "en-IE": "UK_IE_Inner",
    "en-AU": "UK_IE_Inner",
    "en-IN": "OuterCircle",
    "en-SG": "OuterCircle",
    "en-ZA": "OuterCircle",
    "en-CN": "ExpandingCircle_L2",
    "en-MX": "ExpandingCircle_L2",
}

FORBIDDEN_EXTERNAL_ARMS = frozenset({"tier2_episodic_suta", "tier2_dsuta_full", "episodic_suta", "dsuta_full"})
_SPLIT_NUMS_RE = re.compile(r"\b\d+(?:\s+\d+)+\b")
_HALF_WORD_RE = re.compile(r"\b(\w+)~(?=\W|$)")
_OH_TOKEN_RE = re.compile(r"\boh\b", re.IGNORECASE)


def freeze_model_for_sealed_eval(model: torch.nn.Module) -> torch.nn.Module:
    """Explicitly place model in eval() mode with all parameter gradients disabled prior to external evaluation."""
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def assert_model_frozen_for_sealed_eval(model: torch.nn.Module | None, arm_id: str) -> None:
    """Fail closed if a Tier-2 target-adaptation arm, training-mode model, or trainable param enters sealed eval."""
    norm_arm = str(arm_id).strip().lower()
    if norm_arm in FORBIDDEN_EXTERNAL_ARMS or norm_arm.startswith("tier2_"):
        raise PermissionError(
            f"External benchmark scope violation: arm {arm_id!r} uses test-clip backprop, "
            "which is strictly forbidden on sealed external benchmarks (AppTek README Out-of-Scope rule)."
        )
    if model is not None:
        if model.training:
            raise PermissionError(
                f"External benchmark safety violation: model for {arm_id!r} must be in eval() mode, got training=True."
            )
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        if trainable:
            raise PermissionError(
                f"External benchmark safety violation: {len(trainable)} parameter(s) still have requires_grad=True "
                f"(first={trainable[0]!r}); call freeze_model_for_sealed_eval(model) first."
            )


def _extract_speakers(row: dict[str, Any], speaker_col: str | None) -> list[str]:
    if "speakers" in row and isinstance(row["speakers"], (list, tuple, set)):
        return [str(s).strip() for s in row["speakers"] if str(s).strip()]
    if speaker_col and speaker_col in row and str(row[speaker_col]).strip():
        raw = str(row[speaker_col]).strip()
        if "," in raw:
            return [p.strip() for p in raw.split(",") if p.strip()]
        return [raw]
    spks = []
    for k in ("speaker_id", "agent_id", "customer_id", "speaker_a", "speaker_b"):
        if k in row and str(row[k]).strip():
            spks.append(str(row[k]).strip())
    return spks


def build_apptek_connected_components(
    segments_df: pd.DataFrame,
    *,
    call_col: str | None = None,
    speaker_col: str | None = None,
    accent_col: str = "accent",
    min_components_for_confirmatory_accent: int = 20,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct bipartite connected components linking AppTek calls and speakers, setting conv_id = component_id."""
    if segments_df.empty:
        raise ValueError("AppTek segments_df cannot be empty.")

    work = segments_df.copy(deep=True)
    if call_col is None:
        for cand in ("call_id", "conversation_id", "conv_id", "dialogue_id", "recording_id"):
            if cand in work.columns:
                call_col = cand
                break
        if call_col is None:
            raise ValueError("AppTek DataFrame requires a call/conversation column (e.g., 'call_id' or 'conversation_id').")

    if speaker_col is None and "speaker_id" in work.columns:
        speaker_col = "speaker_id"

    call_to_spks: dict[str, set[str]] = defaultdict(set)
    spk_to_calls: dict[str, set[str]] = defaultdict(set)
    records = work.to_dict("records")
    for rec in records:
        cid = str(rec[call_col]).strip()
        spks = _extract_speakers(rec, speaker_col)
        if not cid or not spks:
            raise ValueError(f"AppTek row missing call ID or speaker IDs: call={cid!r}, speakers={spks!r}")
        for sp in spks:
            call_to_spks[cid].add(sp)
            spk_to_calls[sp].add(cid)

    # Connected components via BFS on bipartite graph (call <-> speaker)
    visited_calls: set[str] = set()
    visited_spks: set[str] = set()
    components: list[tuple[list[str], list[str]]] = []

    for start_call in sorted(call_to_spks.keys()):
        if start_call in visited_calls:
            continue
        comp_calls: set[str] = set()
        comp_spks: set[str] = set()
        queue: deque[tuple[str, str]] = deque([("call", start_call)])
        visited_calls.add(start_call)

        while queue:
            kind, node = queue.popleft()
            if kind == "call":
                comp_calls.add(node)
                for sp in call_to_spks[node]:
                    if sp not in visited_spks:
                        visited_spks.add(sp)
                        queue.append(("spk", sp))
            else:
                comp_spks.add(node)
                for c2 in spk_to_calls[node]:
                    if c2 not in visited_calls:
                        visited_calls.add(c2)
                        queue.append(("call", c2))
        components.append((sorted(comp_spks), sorted(comp_calls)))

    # Canonical deterministic ordering by sorted speaker members then call ID
    components.sort(key=lambda pair: (pair[0], pair[1]))
    call_to_comp_id: dict[str, str] = {}
    comp_meta: list[dict[str, Any]] = []
    for idx, (spks, calls) in enumerate(components):
        comp_id = f"apptek_comp_{idx:03d}"
        for c in calls:
            call_to_comp_id[c] = comp_id
        comp_meta.append({
            "component_id": comp_id,
            "n_speakers": len(spks),
            "n_calls": len(calls),
            "speakers": spks,
        })

    work["original_call_id"] = work[call_col].astype(str).str.strip()
    work["component_id"] = work["original_call_id"].map(call_to_comp_id)
    work["conv_id"] = work["component_id"]
    if "clip_id" not in work.columns:
        if "segment_id" in work.columns:
            work["clip_id"] = work["segment_id"].astype(str)
        elif "file_name" in work.columns:
            work["clip_id"] = work["file_name"].astype(str)
        else:
            work["clip_id"] = [f"apptek_seg_{i:06d}" for i in range(len(work))]

    if accent_col in work.columns:
        work["accent"] = work[accent_col].astype(str).str.strip()
        unmapped = sorted(set(work["accent"]) - set(APPTEK_COARSE_STRATA.keys()))
        if unmapped:
            raise ValueError(f"Unmapped AppTek accent(s) in APPTEK_COARSE_STRATA: {unmapped}")
        work["coarse_stratum"] = work["accent"].map(APPTEK_COARSE_STRATA)
        work["stratum"] = work["coarse_stratum"]
    elif "stratum" not in work.columns:
        raise ValueError("AppTek segments_df requires 'accent' or 'stratum' column.")

    work["split"] = "apptek_shortform"
    work = work.sort_values("clip_id").reset_index(drop=True)

    # Component summary checks
    coarse_counts = (
        work.groupby("coarse_stratum")["component_id"].nunique().to_dict()
        if "coarse_stratum" in work.columns
        else {}
    )
    accent_comp_counts = (
        work.groupby("accent")["component_id"].nunique().to_dict()
        if "accent" in work.columns
        else {}
    )
    summary = {
        "total_segments": int(len(work)),
        "total_calls": int(len(call_to_spks)),
        "total_speakers": int(len(spk_to_calls)),
        "total_components": int(len(components)),
        "coarse_component_counts": {str(k): int(v) for k, v in sorted(coarse_counts.items())},
        "accent_component_counts": {str(k): int(v) for k, v in sorted(accent_comp_counts.items())},
        "any_single_accent_confirmatory": bool(
            any(int(v) >= min_components_for_confirmatory_accent for v in accent_comp_counts.values())
        ),
        "components": comp_meta,
    }
    return work, summary


def load_official_apptek_word_mappings(
    repo_id: str = "apptek-com/apptek_callcenter_dialogues",
    revision: str = "8e1faa723f9b65fccc1ffb701323ec707ceb3b97",
) -> tuple[dict[str, str], str]:
    """Load official AppTek word_mappings.py pinned to an immutable dataset commit SHA."""
    import hashlib
    import importlib.util
    from huggingface_hub import hf_hub_download
    from .provenance import validate_immutable_revision

    rev = validate_immutable_revision(revision, label=f"apptek word_mappings ({repo_id})")
    mapping_path = hf_hub_download(repo_id=repo_id, filename="word_mappings.py", repo_type="dataset", revision=rev)
    with open(mapping_path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    spec = importlib.util.spec_from_file_location("apptek_official_word_mappings", mapping_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load word_mappings module from {mapping_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.word_dict_to_map), digest


def build_apptek_text_normalizer(
    word_dict_to_map: dict[str, str] | None = None,
    *,
    require_official_scorer_parity: bool = True,
) -> tuple[Callable[[str, bool], str], Any, dict[str, Any]]:
    """Build AppTek score.py normalization pipeline enforcing Whisper + word_mappings parity when required."""
    try:
        from whisper.normalizers import EnglishTextNormalizer  # type: ignore

        whisper_norm = EnglishTextNormalizer()
        backend_name = "whisper.normalizers.EnglishTextNormalizer"
        official_parity = True
    except ImportError as exc:
        if require_official_scorer_parity:
            raise RuntimeError(
                "AppTek evaluation blocked: 'openai-whisper==20250625' (whisper.normalizers.EnglishTextNormalizer) "
                "is required for official score.py parity."
            ) from exc
        whisper_norm = None
        backend_name = "fallback_english_normalizer_local"
        official_parity = False

    resolved_mappings = word_dict_to_map
    mapping_sha = ""
    if resolved_mappings is None and require_official_scorer_parity:
        resolved_mappings, mapping_sha = load_official_apptek_word_mappings()

    if require_official_scorer_parity and not resolved_mappings:
        raise RuntimeError(
            "AppTek evaluation blocked: official word_mappings.py (word_dict_to_map) could not be loaded."
        )

    pred_cleaner = jiwer.SubstituteWords({"oh": ""})
    ref_cleaner = jiwer.SubstituteRegexes({r"\b(\w+)~(?=\W|$)": ""})

    def _normalize_single(raw: str, is_prediction: bool) -> str:
        text = str(raw or "")
        text = pred_cleaner.process_string(text) if is_prediction else ref_cleaner.process_string(text)
        if whisper_norm is not None:
            norm = whisper_norm(text)
        else:
            norm = clean_v2_text(text).lower()
        norm = _SPLIT_NUMS_RE.sub(lambda m: m.group(0).replace(" ", ""), norm)
        return norm.strip()

    transforms = [
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
    ]
    if resolved_mappings:
        transforms.append(jiwer.SubstituteWords(resolved_mappings))
    transforms.append(jiwer.ReduceToListOfListOfWords())
    common_transform = jiwer.Compose(transforms)

    meta = {
        "normalizer_backend": backend_name,
        "official_whisper_parity": bool(official_parity),
        "word_mappings_loaded": bool(resolved_mappings),
        "word_mapping_count": int(len(resolved_mappings)) if resolved_mappings else 0,
        "word_mappings_sha256": mapping_sha,
    }
    return _normalize_single, common_transform, meta


def score_apptek_segments_df(
    segments_with_meta_df: pd.DataFrame,
    hypotheses_by_clip_id: dict[str, str],
    *,
    word_dict_to_map: dict[str, str] | None = None,
    require_official_scorer_parity: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score frozen predictions on AppTek shortform segments preserving component_id as conv_id."""
    if "conv_id" not in segments_with_meta_df.columns or "component_id" not in segments_with_meta_df.columns:
        raise ValueError("Run build_apptek_connected_components before scoring AppTek segments.")

    norm_fn, common_transform, norm_meta = build_apptek_text_normalizer(
        word_dict_to_map,
        require_official_scorer_parity=require_official_scorer_parity,
    )
    rows: list[dict[str, Any]] = []
    for rec in segments_with_meta_df.to_dict("records"):
        cid = str(rec["clip_id"])
        ref_raw = str(rec.get("ref", rec.get("text", rec.get("real_ref", ""))))
        pred_raw = str(hypotheses_by_clip_id.get(cid, rec.get("hyp", "")))
        ref_norm = norm_fn(ref_raw, False)
        pred_norm = norm_fn(pred_raw, True)
        out = jiwer.process_words(
            [ref_norm],
            [pred_norm],
            reference_transform=common_transform,
            hypothesis_transform=common_transform,
        )
        ref_words = int(out.hits + out.substitutions + out.deletions)
        rows.append({
            "clip_id": cid,
            "component_id": str(rec["component_id"]),
            "conv_id": str(rec["component_id"]),
            "original_call_id": str(rec.get("original_call_id", rec.get("call_id", ""))),
            "speaker_id": str(rec.get("speaker_id", "")),
            "accent": str(rec.get("accent", "")),
            "stratum": str(rec["stratum"]),
            "split": "apptek_shortform",
            "hyp": pred_raw,
            "subs": int(out.substitutions),
            "dels": int(out.deletions),
            "ins": int(out.insertions),
            "ref_words": ref_words,
        })
    scored_df = pd.DataFrame(rows).sort_values("clip_id").reset_index(drop=True)
    return scored_df, norm_meta


def summarize_apptek_sealed_evaluation(
    arm_scored_dfs: dict[str, pd.DataFrame],
    *,
    models_by_arm: dict[str, torch.nn.Module] | None = None,
    reference_arm: str = "static",
    primary_arm: str = "ua_dsg_ctta",
    n_bootstrap: int = 20_000,
    seed: int = 42,
    non_inferiority_margin: float = NI_MARGIN_DEFAULT,
) -> dict[str, Any]:
    """Summarize sealed inference-only AppTek results using 76-component bootstrap + descriptive 14-accent table."""
    for arm_id in arm_scored_dfs:
        mdl = models_by_arm.get(arm_id) if models_by_arm else None
        assert_model_frozen_for_sealed_eval(mdl, arm_id)

    if reference_arm not in arm_scored_dfs:
        raise ValueError(f"reference_arm {reference_arm!r} missing from arm_scored_dfs.")

    ref_df = arm_scored_dfs[reference_arm]
    coarse_strata = sorted(ref_df["stratum"].astype(str).unique().tolist())

    contrasts: dict[str, Any] = {}
    for arm_id, df in arm_scored_dfs.items():
        if arm_id == reference_arm:
            continue
        contrasts[f"{arm_id}_vs_{reference_arm}"] = summarize_v2_paired_contrast(
            df,
            ref_df,
            arm_a_name=arm_id,
            arm_b_name=reference_arm,
            strata=coarse_strata,
            n_bootstrap=n_bootstrap,
            seed=seed,
            non_inferiority_margin=non_inferiority_margin,
            is_primary_non_inferiority=(arm_id == primary_arm),
            include_unstratified_sensitivity=False,
            include_speaker_sensitivity=False,
        )

    # Descriptive per-accent breakdown (explicitly flagged as underpowered for 4-8 components)
    per_accent: dict[str, dict[str, Any]] = {}
    if "accent" in ref_df.columns:
        accents = sorted(ref_df["accent"].astype(str).unique().tolist())
        for acc in accents:
            ref_acc = ref_df[ref_df["accent"].astype(str) == acc]
            n_comps = int(ref_acc["component_id"].nunique()) if "component_id" in ref_acc.columns else 0
            n_spks = int(ref_acc["speaker_id"].nunique()) if "speaker_id" in ref_acc.columns else 0
            n_calls = int(ref_acc["original_call_id"].nunique()) if "original_call_id" in ref_acc.columns else 0
            arm_wers: dict[str, float] = {}
            for arm_id, df in arm_scored_dfs.items():
                sub = df[df["accent"].astype(str) == acc]
                arm_wers[arm_id] = pooled_wer_from_counts(
                    sub["subs"].to_numpy(), sub["dels"].to_numpy(), sub["ins"].to_numpy(), sub["ref_words"].to_numpy()
                )
            per_accent[acc] = {
                "n_components": n_comps,
                "n_speakers": n_spks,
                "n_calls": n_calls,
                "n_segments": int(len(ref_acc)),
                "ref_words": int(ref_acc["ref_words"].sum()),
                "underpowered_descriptive_only": bool(n_comps < 20),
                "arm_wers": arm_wers,
            }

    return {
        "benchmark": "apptek_leaderboard_shortform",
        "inference_only_sealed": True,
        "cluster_unit": "connected_component",
        "total_components": int(ref_df["component_id"].nunique()) if "component_id" in ref_df.columns else 0,
        "coarse_strata": coarse_strata,
        "contrasts_vs_reference": contrasts,
        "descriptive_per_accent": per_accent,
    }


def summarize_westbrook_by_corpus(
    arm_scored_dfs: dict[str, pd.DataFrame],
    *,
    models_by_arm: dict[str, torch.nn.Module] | None = None,
    reference_arm: str = "static",
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate Westbrook strictly separated by source corpus ('vctk', 'voxpopuli', 'edacc'); never pools corpora."""
    for arm_id in arm_scored_dfs:
        mdl = models_by_arm.get(arm_id) if models_by_arm else None
        assert_model_frozen_for_sealed_eval(mdl, arm_id)

    ref_df = arm_scored_dfs[reference_arm]
    if "corpus_src" not in ref_df.columns:
        raise ValueError("Westbrook DataFrames require 'corpus_src' for strict by-corpus separation.")
    corpora = sorted(ref_df["corpus_src"].astype(str).unique().tolist())

    by_corpus: dict[str, Any] = {}
    for corp in corpora:
        sub_arms = {
            arm_id: df[df["corpus_src"].astype(str) == corp].sort_values("clip_id").reset_index(drop=True)
            for arm_id, df in arm_scored_dfs.items()
        }
        # Prepare speaker-clustered contrast strictly inside one source corpus
        sub_arms_norm: dict[str, pd.DataFrame] = {}
        for arm_id, sdf in sub_arms.items():
            tmp = sdf.copy()
            tmp["stratum"] = corp
            sub_arms_norm[arm_id] = tmp

        spk_boot = paired_speaker_cluster_bootstrap(
            sub_arms_norm, strata=[corp], n_bootstrap=n_bootstrap, seed=seed
        )
        arm_wer = {
            arm_id: pooled_wer_from_counts(
                sdf["subs"].to_numpy(), sdf["dels"].to_numpy(), sdf["ins"].to_numpy(), sdf["ref_words"].to_numpy()
            )
            for arm_id, sdf in sub_arms_norm.items()
        }
        contrasts = {}
        for arm_id in sub_arms_norm:
            if arm_id == reference_arm:
                continue
            arr = spk_boot["boot_overall"][arm_id] - spk_boot["boot_overall"][reference_arm]
            contrasts[f"{arm_id}_vs_{reference_arm}"] = _summarize_metric_array(
                arr, arm_wer[arm_id] - arm_wer[reference_arm], non_inferiority_margin=NI_MARGIN_DEFAULT
            )
        by_corpus[corp] = {
            "corpus_src": corp,
            "n_speakers": int(sub_arms_norm[reference_arm]["speaker_id"].nunique()),
            "n_clips": int(len(sub_arms_norm[reference_arm])),
            "arm_wers": arm_wer,
            "contrasts_vs_reference": contrasts,
        }

    return {
        "benchmark": "westbrook_by_corpus",
        "pooling_across_corpora_allowed": False,
        "inference_only_sealed": True,
        "corpora": by_corpus,
    }


def summarize_english_dialects(
    arm_scored_dfs: dict[str, pd.DataFrame],
    *,
    models_by_arm: dict[str, torch.nn.Module] | None = None,
    reference_arm: str = "static",
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate scripted British Isles ylacombe/english_dialects separately from spontaneous speech."""
    for arm_id in arm_scored_dfs:
        mdl = models_by_arm.get(arm_id) if models_by_arm else None
        assert_model_frozen_for_sealed_eval(mdl, arm_id)

    ref_df = arm_scored_dfs[reference_arm]
    strata = sorted(ref_df["stratum"].astype(str).unique().tolist())
    spk_boot = paired_speaker_cluster_bootstrap(arm_scored_dfs, strata=strata, n_bootstrap=n_bootstrap, seed=seed)

    arm_wers = {}
    for arm_id, df in arm_scored_dfs.items():
        arm_wers[arm_id] = pooled_wer_from_counts(
            df["subs"].to_numpy(), df["dels"].to_numpy(), df["ins"].to_numpy(), df["ref_words"].to_numpy()
        )
    contrasts = {}
    for arm_id in arm_scored_dfs:
        if arm_id == reference_arm:
            continue
        arr = spk_boot["boot_overall"][arm_id] - spk_boot["boot_overall"][reference_arm]
        contrasts[f"{arm_id}_vs_{reference_arm}"] = _summarize_metric_array(
            arr, arm_wers[arm_id] - arm_wers[reference_arm], non_inferiority_margin=NI_MARGIN_DEFAULT
        )
    return {
        "benchmark": "ylacombe_english_dialects",
        "domain": "scripted_read_speech",
        "pooled_with_edacc_allowed": False,
        "inference_only_sealed": True,
        "strata": strata,
        "speaker_counts": spk_boot["speaker_counts"],
        "clip_counts": spk_boot["clip_counts"],
        "arm_wers": arm_wers,
        "contrasts_vs_reference": contrasts,
    }
