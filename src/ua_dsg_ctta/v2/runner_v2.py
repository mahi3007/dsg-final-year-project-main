"""Stage 3A/v2 Orchestrator: Unified 9+2 Arm Pipeline, Atomic Rollback, Counterfactual Audit & Stage 3B Guard."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata as importlib_metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import tempfile
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
import yaml

from ..data import (
    PROJECT_ROOT,
    TARGET_SR,
    load_and_resample_audio,
    load_exposed_registry,
    resolve_cv27_dir,
    sha256_file,
    verify_partition_disjointness,
)
from ..metrics import compute_ctc_uncertainty, pooled_wer_from_counts
from ..models import (
    compute_parameter_drift,
    freeze_except_layernorm,
    get_ctc_output_lengths,
    get_default_device,
    snapshot_trainable_state,
    validate_blank_id,
    verify_static_anchor_immutable,
)
from ..runner import _adapt_model_on_window, _effective_lr, _suta_cfg_from_dict, build_canonical_batches
from ..suta import SutaConfig
from .arms import ARM_MANIFEST, TIER2_REFERENCES, build_machine_readable_arm_manifest
from .baselines import (
    AWMCAdapter,
    CSUTAAdapter,
    DMSUTABankAdapter,
    DSUTAAdapter,
    EpisodicSUTARunner,
    compute_official_suta_loss,
)
from .external import (
    assert_model_frozen_for_sealed_eval,
    build_apptek_connected_components,
    freeze_model_for_sealed_eval,
    load_official_apptek_word_mappings,
    score_apptek_segments_df,
    summarize_apptek_sealed_evaluation,
    summarize_english_dialects,
    summarize_westbrook_by_corpus,
)
from .gate import V2DsgConfig, evaluate_v2_dsg_gate
from .provenance import (
    V2ValidationCache,
    build_edacc_v2_partitions,
    build_v2_acoustic_stress_stream,
    build_v2_unlabelled_stream_manifest,
    compute_audio_collection_sha256,
    compute_model_weight_sha256,
    decode_v2_hf_audio_entry,
    fetch_edacc_v2_blind_canary_candidates,
    load_apptek_v2_df,
    load_dialects_v2_df,
    load_v2_source_hashed_waveform,
    load_v2_wav2vec2_asr,
    load_westbrook_v2_df,
    validate_immutable_revision,
    validate_v2_provenance_config,
    validate_v2_soundfile_mp3_support,
)
from .state import capture_atomic_state, capture_rng_state, restore_atomic_state, restore_rng_state
from .stats import (
    CanaryEvalFrame,
    IsolatedOfflineEvaluator,
    NI_MARGIN_DEFAULT,
    PRIMARY_NI_COMPARISON,
    SealedHeldOutVault,
    UnlabelledStreamBatch,
    aggregate_multi_seed_clip_counts,
    apply_holm_bonferroni,
    clean_v2_text,
    summarize_v2_paired_contrast,
    v2_word_edit_counts,
)

_FORBIDDEN_REF_COLS = frozenset({"ref", "real_ref", "text", "transcript", "sentence", "target_text", "norm_ref"})

DEFAULT_V2_CONFIG_PATH = PROJECT_ROOT / "configs" / "v2_research.yaml"


def load_v2_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate locked v2_research YAML configuration including immutable revisions."""
    cfg_path = Path(path) if path is not None else DEFAULT_V2_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    build_machine_readable_arm_manifest(cfg)
    validate_v2_provenance_config(cfg)
    return cfg


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _release_model_references(*objs: Any) -> None:
    """Drop heavy model/adapter references and reclaim CPU + CUDA allocations."""
    for obj in objs:
        if isinstance(obj, dict):
            obj.clear()
        elif isinstance(obj, list):
            obj.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _compact_trajectory_for_deferred_eval(traj: dict[str, Any]) -> dict[str, Any]:
    """Strip model/adapter objects so only lightweight predictions & logs persist to deferred eval."""
    keep_keys = (
        "arm_id",
        "accepted_windows",
        "total_windows",
        "canary_final_df",
        "heldout_final_pred_df",
        "pre_rollback_cand_preds",
        "window_logs",
    )
    return {k: traj[k] for k in keep_keys if k in traj}


def collect_reproducibility_manifest(
    cfg: dict[str, Any],
    *,
    config_path: str | Path = DEFAULT_V2_CONFIG_PATH,
    project_root: Path | None = None,
    model_provenance_extra: dict[str, Any] | None = None,
    dataset_provenance_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute SHA-256 hashes of v2 config, source files, immutable revisions, and data manifests."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    cfg_file = Path(config_path)
    file_hashes: dict[str, str] = {}

    if cfg_file.exists():
        file_hashes[os.path.relpath(cfg_file, root).replace("\\", "/")] = _sha256_file(cfg_file)

    spec_file = root / "V2_RESEARCH_PROTOCOL_SPEC.md"
    if spec_file.exists():
        file_hashes["V2_RESEARCH_PROTOCOL_SPEC.md"] = _sha256_file(spec_file)

    req_file = root / "requirements_v2.txt"
    if req_file.exists():
        file_hashes["requirements_v2.txt"] = _sha256_file(req_file)

    for rel_glob in ("src/ua_dsg_ctta/*.py", "src/ua_dsg_ctta/v2/*.py", "scripts/run_v2_research.py"):
        for p in sorted(root.glob(rel_glob)):
            if p.is_file():
                rel = os.path.relpath(p, root).replace("\\", "/")
                file_hashes[rel] = _sha256_file(p)

    manifest_files: dict[str, Any] = {}
    for rel_m in ("artifacts/sentinel_refs.csv", "artifacts/manifest_2000.csv"):
        mp = root / rel_m
        if mp.exists():
            manifest_files[rel_m] = {"sha256": _sha256_file(mp), "bytes": int(mp.stat().st_size)}

    git_head = "unknown"
    git_dirty: list[str] = []
    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        status_out = subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
        git_dirty = [line.strip() for line in status_out.splitlines() if line.strip()]
    except Exception:
        pass

    sf_info = validate_v2_soundfile_mp3_support(cfg)
    env_versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "soundfile": sf_info["soundfile"],
        "required_soundfile_version": sf_info["required_soundfile_version"],
        "require_exact_soundfile_version": sf_info["require_exact_soundfile_version"],
        "libsndfile": sf_info["libsndfile"],
        "mp3_supported": sf_info["mp3_supported"],
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }

    pinned_revisions = validate_v2_provenance_config(cfg)
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    ext_cfg = data_cfg["external"]
    model_prov: dict[str, Any] = {
        "model_id": str(model_cfg["model_id"]),
        "revision": str(model_cfg["revision"]),
        "target_sr": int(model_cfg.get("target_sr", TARGET_SR)),
        "blank_id": int(model_cfg.get("blank_id", 0)),
    }
    if model_provenance_extra:
        model_prov.update(model_provenance_extra)

    dataset_prov: dict[str, Any] = {
        "edacc": {
            "repo_id": str(data_cfg["edacc"]["repo_id"]),
            "revision": str(data_cfg["edacc"]["revision"]),
            "splits": ["validation", "test"],
        },
        "apptek": {
            "repo_id": str(ext_cfg["apptek_repo"]),
            "revision": str(ext_cfg["apptek_revision"]),
            "config": str(ext_cfg["apptek_config"]),
        },
        "westbrook": {
            "repo_id": str(ext_cfg["westbrook_repo"]),
            "revision": str(ext_cfg["westbrook_revision"]),
            "splits": ["validation", "test"],
        },
        "english_dialects": {
            "repo_id": str(ext_cfg["dialects_repo"]),
            "revision": str(ext_cfg["dialects_revision"]),
            "split": "train",
        },
    }
    if dataset_provenance_extra:
        dataset_prov.update(dataset_provenance_extra)

    arm_manifest = build_machine_readable_arm_manifest(cfg)
    return {
        "protocol_id": cfg.get("protocol", {}).get("id", "v2_research"),
        "stage": "stage3a_engineering",
        "git_head": git_head,
        "git_status_count": len(git_dirty),
        "pinned_revisions": pinned_revisions,
        "model_provenance": model_prov,
        "dataset_provenance": dataset_prov,
        "file_sha256": file_hashes,
        "manifest_hashes": manifest_files,
        "environment": env_versions,
        "arm_manifest_counts": {
            "tier0_1_comparable_arms": arm_manifest["comparable_cross_corpus_arm_count"],
            "tier2_separate_references": arm_manifest["tier2_target_reference_count"],
        },
    }


def _waveform_mem_cache_key(rec: dict[str, Any]) -> str:
    cid = str(rec["clip_id"])
    src_sha = rec.get("source_sha256")
    npy_sha = rec.get("npy_sha256")
    src_tag = str(src_sha) if isinstance(src_sha, str) else ""
    npy_tag = str(npy_sha) if isinstance(npy_sha, str) else ""
    return f"{cid}|src:{src_tag}|npy:{npy_tag}"


def _load_batch_tensors(
    batch_df: pd.DataFrame,
    processor: Any,
    device: str | torch.device,
    waveform_mem_cache: dict[str, np.ndarray] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    audios: list[np.ndarray] = []
    for rec in batch_df.to_dict("records"):
        cid = str(rec["clip_id"])
        mem_key = _waveform_mem_cache_key(rec)
        if waveform_mem_cache is not None and mem_key in waveform_mem_cache:
            audios.append(waveform_mem_cache[mem_key])
        elif "waveform" in rec and rec["waveform"] is not None:
            wav = np.asarray(rec["waveform"], dtype=np.float32)
            if waveform_mem_cache is not None:
                waveform_mem_cache[mem_key] = wav
            audios.append(wav)
        else:
            fpath = Path(str(rec["filepath"]))
            if not fpath.is_file():
                raise FileNotFoundError(f"Audio cache/source missing for {cid}: {fpath}")
            exp_npy_sha = rec.get("npy_sha256")
            if isinstance(exp_npy_sha, str) and len(exp_npy_sha) == 64:
                actual_sha = sha256_file(fpath)
                if actual_sha != exp_npy_sha:
                    raise RuntimeError(
                        f"Cached audio provenance mismatch for {cid}: expected {exp_npy_sha}, got {actual_sha}"
                    )
            if fpath.suffix.lower() == ".npy":
                wav = np.load(str(fpath)).astype(np.float32)
            else:
                wav, _, _ = load_and_resample_audio(fpath, target_sr=TARGET_SR)
            if waveform_mem_cache is not None:
                waveform_mem_cache[mem_key] = wav
            audios.append(wav)
    inputs = processor(
        audios,
        sampling_rate=TARGET_SR,
        return_tensors="pt",
        padding=True,
        return_attention_mask=True,
    )
    return inputs.input_values.to(device), inputs.attention_mask.to(device)


def _decode_texts_safe(processor: Any, pred_ids: torch.Tensor) -> list[str]:
    if hasattr(processor, "batch_decode"):
        return list(processor.batch_decode(pred_ids.cpu()))
    tok = getattr(processor, "tokenizer", None)
    if tok is not None and hasattr(tok, "batch_decode"):
        return list(tok.batch_decode(pred_ids.cpu()))
    return [" ".join(str(int(x)) for x in row if int(x) != 0) for row in pred_ids.cpu().tolist()]


@torch.no_grad()
def evaluate_v2_model_unlabelled(
    model: torch.nn.Module,
    processor: Any,
    clips_df: pd.DataFrame,
    *,
    batch_size: int = 16,
    blank_id: int = 0,
    waveform_mem_cache: dict[str, np.ndarray] | None = None,
    dmsuta_adapter: DMSUTABankAdapter | None = None,
) -> pd.DataFrame:
    """Run strictly zero-gradient, transcript-free inference returning hypotheses and CTC uncertainty only."""
    forbidden_cols = {"ref", "real_ref", "text", "transcript"} & set(clips_df.columns)
    if forbidden_cols and str(clips_df.get("split", pd.Series([""])).iloc[0]).lower() not in ("canary", "canary_sentinel"):
        raise PermissionError(f"Unlabelled evaluation cannot accept non-Canary transcripts: {sorted(forbidden_cols)}")

    model.eval()
    device = next(model.parameters()).device
    records: list[dict[str, Any]] = []

    if dmsuta_adapter is not None:
        # Isolated per-clip RNG and ensemble-consistent metrics with restored caller model parameters
        for rec in clips_df.sort_values("clip_id").to_dict("records"):
            bdf = pd.DataFrame([rec])
            iv, am = _load_batch_tensors(bdf, processor, device, waveform_mem_cache)
            info = dmsuta_adapter.predict_bank_inference(
                iv, am, clip_id=str(rec["clip_id"]), return_details=True
            )
            row = _build_unlabelled_pred_row(
                rec,
                info["hyp"],
                float(info["mean_entropy"]),
                float(info["blank_ratio"]),
                float(info["mean_max_prob"]),
            )
            row["dmsuta_picked_members"] = ",".join(str(x) for x in info["picked"])
            row["dmsuta_metrics_source"] = str(info["metrics_source"])
            records.append(row)
    else:
        for batch_df in build_canonical_batches(clips_df, batch_size):
            iv, am = _load_batch_tensors(batch_df, processor, device, waveform_mem_cache)
            logits = model(input_values=iv, attention_mask=am).logits
            out_lens = get_ctc_output_lengths(model, am, logits.shape[1], logits.shape[0])
            ent, br, mp = compute_ctc_uncertainty(logits, out_lens, blank_id=blank_id)
            pred_ids = torch.argmax(logits, dim=-1)
            texts = _decode_texts_safe(processor, pred_ids)
            for idx, rec in enumerate(batch_df.to_dict("records")):
                records.append(_build_unlabelled_pred_row(rec, texts[idx], float(ent[idx]), float(br[idx]), float(mp[idx])))

    return pd.DataFrame(records).sort_values("clip_id").reset_index(drop=True)


def _build_unlabelled_pred_row(
    rec: dict[str, Any],
    raw_hyp: str,
    mean_ent: float,
    blank_ratio: float,
    mean_max_prob: float,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "clip_id": str(rec["clip_id"]),
        "stratum": str(rec["stratum"]),
        "split": str(rec.get("split", "")),
        "window": int(rec.get("window", 0)),
        "duration_s": float(rec.get("duration_s", 0.0)),
        "corpus_src": str(rec.get("corpus_src", "")),
        "hyp": clean_v2_text(raw_hyp),
        "mean_entropy": float(mean_ent),
        "blank_ratio": float(blank_ratio),
        "mean_max_prob": float(mean_max_prob),
    }
    if "speaker_id" in rec and pd.notna(rec["speaker_id"]):
        row["speaker_id"] = str(rec["speaker_id"])
    for conv_col in ("conv_id", "conversation_id"):
        if conv_col in rec and pd.notna(rec[conv_col]):
            row[conv_col] = str(rec[conv_col])
    if "accent" in rec and pd.notna(rec["accent"]):
        row["accent"] = str(rec["accent"])
    return row


def score_canary_predictions(canary_frame: CanaryEvalFrame, pred_df: pd.DataFrame) -> pd.DataFrame:
    """Score Canary Sentinel predictions exclusively using CanaryEvalFrame references."""
    if not isinstance(canary_frame, CanaryEvalFrame):
        raise TypeError("score_canary_predictions requires a validated CanaryEvalFrame.")
    can_df = canary_frame.to_dataframe().set_index("clip_id")
    rows: list[dict[str, Any]] = []
    for rec in pred_df.to_dict("records"):
        cid = str(rec["clip_id"])
        ref_txt = str(can_df.loc[cid, "ref"])
        hyp_txt = str(rec["hyp"])
        subs, dels, ins, hits, ref_words = v2_word_edit_counts(ref_txt, hyp_txt)
        rows.append({
            **rec,
            "ref": ref_txt,
            "subs": int(subs),
            "dels": int(dels),
            "ins": int(ins),
            "hits": int(hits),
            "ref_words": int(ref_words),
        })
    return pd.DataFrame(rows).sort_values("clip_id").reset_index(drop=True)


def run_v2_tier2_reference_arm(
    arm_id: str,
    model: torch.nn.Module,
    processor: Any,
    heldout_unlabelled_manifest: pd.DataFrame,
    *,
    blank_id: int = 0,
    dsuta_slow_adapter: DSUTAAdapter | None = None,
    episodic_steps: int = 10,
    fast_steps: int = 5,
    lr: float = 2e-5,
    waveform_mem_cache: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run Tier 2 per-utterance test-clip adaptation collecting unlabelled hypotheses for deferred offline scoring."""
    if arm_id not in TIER2_REFERENCES:
        raise ValueError(f"{arm_id!r} is not a Tier 2 reference arm.")
    bad_cols = sorted(_FORBIDDEN_REF_COLS & set(heldout_unlabelled_manifest.columns))
    if bad_cols:
        raise PermissionError(f"Tier 2 trajectory cannot access Held-Out transcript columns: {bad_cols}")
    splits = {str(s).strip().lower() for s in heldout_unlabelled_manifest.get("split", pd.Series([""])).dropna().unique()}
    if any("apptek" in s for s in splits):
        raise PermissionError(
            f"Tier 2 reference arm {arm_id!r} is strictly forbidden on AppTek ({sorted(splits)})."
        )

    manifest = heldout_unlabelled_manifest.copy(deep=True)
    device = next(model.parameters()).device
    records: list[dict[str, Any]] = []

    if arm_id == "tier2_episodic_suta":
        runner = EpisodicSUTARunner(model=model, processor=processor, lr=lr, steps=episodic_steps, blank_id=blank_id)
        for rec in manifest.sort_values("clip_id").to_dict("records"):
            bdf = pd.DataFrame([rec])
            iv, am = _load_batch_tensors(bdf, processor, device, waveform_mem_cache)
            hyp_raw, _ = runner.adapt_and_predict_single(iv, am)
            with torch.no_grad():
                logits = model(input_values=iv, attention_mask=am).logits
                out_lens = get_ctc_output_lengths(model, am, logits.shape[1], logits.shape[0])
                ent, br, mp = compute_ctc_uncertainty(logits, out_lens, blank_id=blank_id)
            records.append(_build_unlabelled_pred_row(rec, hyp_raw, float(ent[0]), float(br[0]), float(mp[0])))
        adapt_steps_total = int(runner.adapt_count)
    else:
        if dsuta_slow_adapter is None:
            dsuta_slow_adapter = DSUTAAdapter(model=model, processor=processor, lr=lr, fast_steps=fast_steps, blank_id=blank_id)
        else:
            dsuta_slow_adapter.fast_steps = int(fast_steps)
        for rec in manifest.sort_values("clip_id").to_dict("records"):
            bdf = pd.DataFrame([rec])
            iv, am = _load_batch_tensors(bdf, processor, device, waveform_mem_cache)
            hyp_raw = dsuta_slow_adapter.adapt_and_predict_fast(iv, am)
            with torch.no_grad():
                logits = model(input_values=iv, attention_mask=am).logits
                out_lens = get_ctc_output_lengths(model, am, logits.shape[1], logits.shape[0])
                ent, br, mp = compute_ctc_uncertainty(logits, out_lens, blank_id=blank_id)
            records.append(_build_unlabelled_pred_row(rec, hyp_raw, float(ent[0]), float(br[0]), float(mp[0])))
        adapt_steps_total = int(len(records) * fast_steps)

    pred_df = pd.DataFrame(records).sort_values("clip_id").reset_index(drop=True)
    return {
        "arm_id": arm_id,
        "tier": 2,
        "uses_test_clip_backprop": True,
        "total_test_steps": adapt_steps_total,
        "heldout_final_pred_df": pred_df,
    }


def _run_window_stream_adapter(
    arm_id: str,
    model: torch.nn.Module,
    processor: Any,
    stream_batch: UnlabelledStreamBatch,
    *,
    scored_pre_df: pd.DataFrame,
    cfg: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    suta_cfg: SutaConfig | None = None,
    static_model: torch.nn.Module | None = None,
    static_weights: dict[str, torch.Tensor] | None = None,
    adapter_obj: Any = None,
    waveform_mem_cache: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    w_df = stream_batch.to_unlabelled_dataframe()
    device = next(model.parameters()).device
    local_cache: dict[str, np.ndarray] = waveform_mem_cache if waveform_mem_cache is not None else {}
    if "waveform" in w_df.columns:
        for rec in w_df.to_dict("records"):
            cid = str(rec["clip_id"])
            if cid not in local_cache and rec["waveform"] is not None:
                local_cache[cid] = np.asarray(rec["waveform"], dtype=np.float32)

    if arm_id in ("legacy_ungated_continual", "ua_suta_nogate", "ua_wer_gate", "ua_dsg_ctta"):
        assert optimizer is not None and suta_cfg is not None
        bs = int(cfg["profiles"]["full_gpu"]["adapt_batch_size"])
        return _adapt_model_on_window(
            model=model,
            processor=processor,
            optimizer=optimizer,
            window_df=w_df,
            suta_cfg=suta_cfg,
            batch_size=bs,
            static_model=static_model,
            static_weights=static_weights,
            scored_pre_df=scored_pre_df,
            waveform_mem_cache=local_cache,
        )

    # Stream sample-by-sample continual baselines (`csuta`, `dsuta_slow`, `awmc`, `dmsuta_bank`)
    ordered_df = w_df.sort_values("clip_id").reset_index(drop=True)
    infos: list[dict[str, Any]] = []
    for rec in ordered_df.to_dict("records"):
        bdf = pd.DataFrame([rec])
        iv, am = _load_batch_tensors(bdf, processor, device, local_cache)
        infos.append(adapter_obj.step_utterance(iv, am))
    return {"stream_utterances_stepped": len(infos)}


def run_v2_arm_trajectory(
    arm_id: str,
    cfg: dict[str, Any],
    *,
    stream_df: pd.DataFrame,
    canary_frame: CanaryEvalFrame,
    heldout_unlabelled_manifest: pd.DataFrame,
    static_canary_scored_df: pd.DataFrame | None = None,
    static_heldout_pred_df: pd.DataFrame | None = None,
    model_and_processor: tuple[torch.nn.Module, Any] | None = None,
    static_teacher_model: torch.nn.Module | None = None,
    waveform_mem_cache: dict[str, np.ndarray] | None = None,
    eval_bs_override: int | None = None,
    dsg_cfg_override: V2DsgConfig | None = None,
) -> dict[str, Any]:
    """Execute one Tier 0/1 v2 arm with strictly deferred Held-Out scoring (transcripts never accessible here)."""
    if arm_id not in ARM_MANIFEST:
        raise ValueError(f"{arm_id!r} is not one of the 9 Tier 0/1 arms in ARM_MANIFEST.")
    bad_ho_cols = sorted(_FORBIDDEN_REF_COLS & set(heldout_unlabelled_manifest.columns))
    if bad_ho_cols:
        raise PermissionError(
            f"Deferred-scoring isolation violation: Held-Out transcripts {bad_ho_cols} cannot enter trajectory runner."
        )
    ho_clip_ids = set(heldout_unlabelled_manifest["clip_id"].astype(str))
    ho_conv_ids = set(heldout_unlabelled_manifest["conv_id"].astype(str)) if "conv_id" in heldout_unlabelled_manifest.columns else set()
    if (canary_frame.clip_ids & ho_clip_ids) or (canary_frame.conv_ids & ho_conv_ids):
        raise PermissionError("Canary/Held-Out clip or conversation overlap detected.")

    device = get_default_device()
    model_id = str(cfg["model"]["model_id"])
    model_rev = validate_immutable_revision(cfg["model"].get("revision"), label=f"model ({model_id})")
    blank_id = int(cfg["model"].get("blank_id", 0))
    eval_bs = int(eval_bs_override or cfg["profiles"]["full_gpu"]["eval_batch_size"])

    if model_and_processor is None:
        model, processor, _ = load_v2_wav2vec2_asr(model_id, model_rev, device=device)
    else:
        model, processor = model_and_processor
    model.eval()

    ho_unlabelled = heldout_unlabelled_manifest.copy(deep=True)
    if arm_id == "static":
        freeze_model_for_sealed_eval(model)
        can_pred = evaluate_v2_model_unlabelled(
            model,
            processor,
            canary_frame.to_dataframe().drop(columns=["ref"], errors="ignore"),
            batch_size=eval_bs,
            blank_id=blank_id,
            waveform_mem_cache=waveform_mem_cache,
        )
        can_scored = score_canary_predictions(canary_frame, can_pred)
        ho_pred = evaluate_v2_model_unlabelled(
            model,
            processor,
            ho_unlabelled,
            batch_size=eval_bs,
            blank_id=blank_id,
            waveform_mem_cache=waveform_mem_cache,
        )
        return {
            "arm_id": "static",
            "canary_final_df": can_scored,
            "heldout_final_pred_df": ho_pred,
            "pre_rollback_cand_preds": {},
            "window_logs": [],
            "model": model,
        }

    if static_canary_scored_df is None or static_heldout_pred_df is None:
        raise ValueError("Adaptive Tier 1 arms require static_canary_scored_df and static_heldout_pred_df.")

    # Initialize arm-specific trainable parameters, optimizer, immutable anchor, or continual adapter
    trainable_names: list[str]
    optimizer: torch.optim.Optimizer | None = None
    suta_cfg: SutaConfig | None = None
    static_model: torch.nn.Module | None = None
    static_teacher_snap: dict[str, Any] | None = None
    static_weights: dict[str, torch.Tensor] | None = None
    adapter_obj: Any = None

    bcfg = cfg.get("baselines", {})
    if arm_id == "legacy_ungated_continual":
        suta_cfg = _suta_cfg_from_dict(cfg["legacy_ungated_continual"])
        trainable_names = freeze_except_layernorm(model, max_layer=suta_cfg.max_layernorm_layer)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=suta_cfg.lr)
    elif arm_id in ("ua_suta_nogate", "ua_wer_gate", "ua_dsg_ctta"):
        suta_cfg = _suta_cfg_from_dict(cfg["ua_suta"])
        trainable_names = freeze_except_layernorm(model, max_layer=suta_cfg.max_layernorm_layer)
        static_weights = snapshot_trainable_state(model, trainable_names)["weights"]
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=suta_cfg.lr)
        if suta_cfg.kl_weight > 0.0:
            if static_teacher_model is not None:
                static_model = static_teacher_model
            else:
                static_model, _, _ = load_v2_wav2vec2_asr(model_id, model_rev, device=device)
            freeze_model_for_sealed_eval(static_model)
            static_teacher_snap = snapshot_trainable_state(static_model, trainable_names)
    elif arm_id == "csuta":
        c_cfg = bcfg.get("csuta", {})
        adapter_obj = CSUTAAdapter(
            model=model,
            lr=float(c_cfg.get("lr", 2e-5)),
            steps=int(c_cfg.get("steps", 1)),
            em_coef=float(c_cfg.get("em_coef", 0.30)),
            temperature=float(c_cfg.get("temperature", 2.5)),
            blank_id=blank_id,
        )
        trainable_names = adapter_obj.trainable_names
        optimizer = adapter_obj.optimizer
    elif arm_id == "dsuta_slow":
        d_cfg = bcfg.get("dsuta", {})
        adapter_obj = DSUTAAdapter(
            model=model,
            processor=processor,
            lr=float(d_cfg.get("lr", 2e-5)),
            buffer_size=int(d_cfg.get("buffer_size", 5)),
            fast_steps=int(d_cfg.get("fast_steps", 5)),
            domain_k=int(d_cfg.get("domain_k", 100)),
            patience=int(d_cfg.get("patience", 2)),
            z_threshold=float(d_cfg.get("z_threshold", 2.0)),
            em_coef=float(d_cfg.get("em_coef", 0.30)),
            temperature=float(d_cfg.get("temperature", 2.5)),
            blank_id=blank_id,
        )
        trainable_names = adapter_obj.trainable_names
        optimizer = adapter_obj.optimizer
    elif arm_id == "awmc":
        a_cfg = bcfg.get("awmc", {})
        adapter_obj = AWMCAdapter(
            model=model,
            processor=processor,
            lr=float(a_cfg.get("lr", 2e-4)),
            ema_alpha=float(a_cfg.get("ema_alpha", 0.999)),
            steps=int(a_cfg.get("steps", 1)),
            blank_id=blank_id,
        )
        trainable_names = adapter_obj.trainable_names
        optimizer = adapter_obj.optimizer
    elif arm_id == "dmsuta_bank":
        m_cfg = bcfg.get("dmsuta", {})
        adapter_obj = DMSUTABankAdapter(
            model=model,
            processor=processor,
            bank_size=int(m_cfg.get("bank_size", 6)),
            lr=float(m_cfg.get("lr", 2e-5)),
            ema_alpha=float(m_cfg.get("ema_alpha", 0.94)),
            n_augmentations=int(m_cfg.get("n_augmentations", 5)),
            conf_mult=float(m_cfg.get("conf_mult", 1.2)),
            var_mult=float(m_cfg.get("var_mult", 6.0)),
            max_updates=int(m_cfg.get("max_updates", 400)),
            inactivity_limit=int(m_cfg.get("inactivity_limit", 200)),
            blank_id=blank_id,
            aug_seed=int(m_cfg.get("aug_seed", 42)),
            inf_seed=int(m_cfg.get("inf_seed", 10007)),
        )
        trainable_names = adapter_obj.trainable_names
        optimizer = adapter_obj.optimizer
    else:
        raise RuntimeError(f"Unhandled arm {arm_id!r}")

    static_ref_snap = snapshot_trainable_state(model, trainable_names)
    use_gate = arm_id in ("ua_wer_gate", "ua_dsg_ctta")
    gate_cfg = dsg_cfg_override or V2DsgConfig(
        alpha_seq=float(cfg["dsg"]["alpha_seq"]),
        n_windows=int(cfg["profiles"]["full_gpu"]["n_windows"]),
        n_seeds_experiment=len(cfg["profiles"]["full_gpu"]["stream_seeds"]),
        error_control_scope=str(cfg["dsg"]["error_control_scope"]),
        gate_mode="wer_only" if arm_id == "ua_wer_gate" else "full_v2",
        n_bootstrap=int(cfg["dsg"]["n_bootstrap_gate"]),
        seed=int(cfg["dsg"]["seed"]),
        resampling_method=str(cfg["dsg"].get("resampling_method", "unstratified_rejection")),
        mc_indeterminacy_tol=float(cfg["dsg"].get("mc_indeterminacy_tol", 0.0002)),
    )

    live_canary_df = static_canary_scored_df.copy()
    live_heldout_pred_df = static_heldout_pred_df.copy()
    pre_rollback_cand_preds: dict[int, pd.DataFrame] = {}
    eff_lr = float(optimizer.param_groups[0]["lr"]) if optimizer is not None else 0.0
    min_lr = float(suta_cfg.min_lr) if suta_cfg is not None else 1e-5
    backoff = float(suta_cfg.rollback_lr_backoff) if suta_cfg is not None else 0.5
    accepted_count = 0
    window_logs: list[dict[str, Any]] = []

    windows = sorted(stream_df["window"].unique().tolist())
    canary_unlabelled = canary_frame.to_dataframe().drop(columns=["ref"], errors="ignore")
    dmsuta_arg = adapter_obj if arm_id == "dmsuta_bank" else None

    for w in windows:
        # 1. Architectural stream firewall: drop/forbid transcripts
        w_df = stream_df[stream_df["window"] == w]
        stream_batch = UnlabelledStreamBatch.from_manifest(w_df, window_id=int(w))
        pre_stream_df = evaluate_v2_model_unlabelled(
            model,
            processor,
            stream_batch.to_unlabelled_dataframe(),
            batch_size=eval_bs,
            blank_id=blank_id,
            waveform_mem_cache=waveform_mem_cache,
            dmsuta_adapter=dmsuta_arg,
        )

        # 2. Capture complete atomic pre-update snapshot across weights, opt, adapter, controller, RNG
        pre_snapshot = (
            capture_atomic_state(
                model=model,
                trainable_names=trainable_names,
                optimizer=optimizer,
                adapter_obj=adapter_obj,
                controller_state={"eff_lr": eff_lr, "window": int(w), "accepted_count": accepted_count},
            )
            if use_gate
            else None
        )

        if suta_cfg is not None and optimizer is not None:
            step_lr = _effective_lr(suta_cfg, eff_lr, int(w))
            for pg in optimizer.param_groups:
                pg["lr"] = step_lr

        if static_model is not None and static_teacher_snap is not None:
            verify_static_anchor_immutable(static_model, static_teacher_snap)

        # 3. Adapt on unlabelled stream
        adapt_info = _run_window_stream_adapter(
            arm_id=arm_id,
            model=model,
            processor=processor,
            stream_batch=stream_batch,
            scored_pre_df=pre_stream_df,
            cfg=cfg,
            optimizer=optimizer,
            suta_cfg=suta_cfg,
            static_model=static_model,
            static_weights=static_weights,
            adapter_obj=adapter_obj,
            waveform_mem_cache=waveform_mem_cache,
        )

        if static_model is not None and static_teacher_snap is not None:
            verify_static_anchor_immutable(static_model, static_teacher_snap)

        # 4. Canary Sentinel validation (zero access to Held-Out vault)
        cand_can_pred = evaluate_v2_model_unlabelled(
            model, processor, canary_unlabelled, batch_size=eval_bs, blank_id=blank_id,
            waveform_mem_cache=waveform_mem_cache, dmsuta_adapter=dmsuta_arg,
        )
        cand_can_scored = score_canary_predictions(canary_frame, cand_can_pred)

        if use_gate:
            gate_res = evaluate_v2_dsg_gate(
                static_canary_df=static_canary_scored_df,
                live_canary_df=live_canary_df,
                cand_canary_df=cand_can_scored,
                cfg=gate_cfg,
                forbidden_clip_ids=ho_clip_ids,
                forbidden_conv_ids=ho_conv_ids,
            )
            gate_accepted = bool(gate_res["accepted"])
            rej_reason = "; ".join(gate_res["rejection_reasons"])
        else:
            gate_res = {"accepted": True, "rejection_reasons": []}
            gate_accepted = True
            rej_reason = ""

        # 5. Record unlabelled candidate hypotheses BEFORE atomic rollback (zero Held-Out transcript access!)
        cand_ho_pred = evaluate_v2_model_unlabelled(
            model, processor, ho_unlabelled, batch_size=eval_bs, blank_id=blank_id,
            waveform_mem_cache=waveform_mem_cache, dmsuta_adapter=dmsuta_arg,
        )
        cand_ho_pred["window"] = int(w)
        pre_rollback_cand_preds[int(w)] = cand_ho_pred

        # 6. Commit or execute full atomic rollback
        if gate_accepted:
            live_canary_df = cand_can_scored.copy()
            live_heldout_pred_df = cand_ho_pred.copy()
            accepted_count += 1
            rolled_back = False
        else:
            assert pre_snapshot is not None
            restore_atomic_state(
                snapshot=pre_snapshot,
                model=model,
                optimizer=optimizer,
                adapter_obj=adapter_obj,
                restore_rng=True,
            )
            eff_lr = max(min_lr, eff_lr * backoff)
            rolled_back = True

        drift = compute_parameter_drift(model, static_ref_snap)
        window_logs.append({
            "arm_id": arm_id,
            "window": int(w),
            "accepted": gate_accepted,
            "rolled_back": rolled_back,
            "rejection_reason": rej_reason,
            "eff_lr_next": eff_lr,
            "drift_l2": float(drift),
            **adapt_info,
        })

    return {
        "arm_id": arm_id,
        "accepted_windows": accepted_count,
        "total_windows": len(windows),
        "canary_final_df": live_canary_df,
        "heldout_final_pred_df": live_heldout_pred_df,
        "pre_rollback_cand_preds": pre_rollback_cand_preds,
        "window_logs": window_logs,
        "model": model,
        "adapter_obj": adapter_obj,
    }


def evaluate_deferred_heldout_suite(
    heldout_vault: SealedHeldOutVault,
    arm_trajectories: dict[str, dict[str, Any]],
    *,
    strata: list[str],
    tier2_trajectories: dict[str, dict[str, Any]] | None = None,
    n_bootstrap: int = 20_000,
    n_bootstrap_counterfactual: int = 5_000,
    seed: int = 42,
    non_inferiority_margin: float = NI_MARGIN_DEFAULT,
) -> dict[str, Any]:
    """Post-hoc offline evaluator run strictly AFTER all seeds, windows, and gate decisions finish."""
    evaluator = IsolatedOfflineEvaluator(
        heldout_vault, strata=strata, n_bootstrap=n_bootstrap_counterfactual, seed=seed
    )
    if "static" not in arm_trajectories:
        raise ValueError("arm_trajectories must contain 'static'.")
    static_scored = evaluator.score_predictions(arm_trajectories["static"]["heldout_final_pred_df"], window_id=0)

    scored_arms: dict[str, pd.DataFrame] = {"static": static_scored}
    counterfactual_tables: dict[str, pd.DataFrame] = {}
    usefulness_summaries: dict[str, Any] = {}

    for arm_id, traj in arm_trajectories.items():
        if arm_id == "static":
            continue
        arm_eval = IsolatedOfflineEvaluator(
            heldout_vault, strata=strata, n_bootstrap=n_bootstrap_counterfactual, seed=seed
        )
        live_scored = static_scored.copy()
        for wlog in traj["window_logs"]:
            w = int(wlog["window"])
            cand_pred = traj["pre_rollback_cand_preds"][w]
            arm_eval.evaluate_counterfactual_window(
                static_scored_df=static_scored,
                live_scored_df=live_scored,
                cand_pred_df=cand_pred,
                gate_accepted=bool(wlog["accepted"]),
                window_id=w,
                rejection_reason=str(wlog["rejection_reason"]),
            )
            if wlog["accepted"]:
                live_scored = arm_eval.score_predictions(cand_pred, window_id=w)
        scored_arms[arm_id] = evaluator.score_predictions(traj["heldout_final_pred_df"], window_id=traj["total_windows"])
        counterfactual_tables[arm_id] = arm_eval.to_dataframe()
        usefulness_summaries[arm_id] = arm_eval.summarize_usefulness()

    primary_comparisons = summarize_v2_primary_comparisons(
        scored_arms,
        strata=strata,
        n_bootstrap=n_bootstrap,
        seed=seed,
        non_inferiority_margin=non_inferiority_margin,
    )

    tier2_scored: dict[str, Any] = {}
    if tier2_trajectories:
        for t2_id, t2_traj in tier2_trajectories.items():
            t2_df = evaluator.score_predictions(t2_traj["heldout_final_pred_df"], window_id=0)
            tier2_scored[t2_id] = {
                "arm_id": t2_id,
                "tier": 2,
                "uses_test_clip_backprop": True,
                "total_test_steps": t2_traj["total_test_steps"],
                "heldout_wer": pooled_wer_from_counts(t2_df["subs"], t2_df["dels"], t2_df["ins"], t2_df["ref_words"]),
                "scored_df": t2_df,
            }

    return {
        "deferred_scoring_only": True,
        "scored_arms": scored_arms,
        "counterfactual_tables": counterfactual_tables,
        "usefulness_summaries": usefulness_summaries,
        "primary_comparisons": primary_comparisons,
        "tier2_references": tier2_scored,
    }


def summarize_v2_primary_comparisons(
    pooled_arm_dfs: dict[str, pd.DataFrame],
    *,
    strata: list[str],
    n_bootstrap: int = 20_000,
    seed: int = 42,
    non_inferiority_margin: float = NI_MARGIN_DEFAULT,
) -> dict[str, Any]:
    """Compute pre-registered primary comparisons, Holm-Bonferroni family, and primary/secondary NI checks."""
    baseline_pair_targets = [
        ("ua_dsg_ctta", "csuta"),
        ("ua_dsg_ctta", "dsuta_slow"),
        ("ua_dsg_ctta", "dmsuta_bank"),
        ("ua_dsg_ctta", "awmc"),
        ("ua_dsg_ctta", "ua_suta_nogate"),
        ("ua_dsg_ctta", "ua_wer_gate"),
    ]
    pairwise: dict[str, Any] = {}
    pvals_for_holm: dict[str, float] = {}
    for arm_a, arm_b in baseline_pair_targets:
        if arm_a in pooled_arm_dfs and arm_b in pooled_arm_dfs:
            key = f"{arm_a}_vs_{arm_b}"
            res = summarize_v2_paired_contrast(
                pooled_arm_dfs[arm_a],
                pooled_arm_dfs[arm_b],
                arm_a_name=arm_a,
                arm_b_name=arm_b,
                strata=strata,
                n_bootstrap=n_bootstrap,
                seed=seed,
                non_inferiority_margin=non_inferiority_margin,
                include_rarest_block_sensitivity=True,
                include_speaker_sensitivity=True,
            )
            pairwise[key] = res
            pvals_for_holm[key] = float(res["overall_wer_diff"]["p_two_sided"])

    holm_pairwise = apply_holm_bonferroni(pvals_for_holm)

    ni_vs_static: dict[str, Any] = {}
    secondary_ni_p: dict[str, float] = {}
    if "static" in pooled_arm_dfs:
        static_df = pooled_arm_dfs["static"]
        for arm_id in pooled_arm_dfs:
            if arm_id == "static":
                continue
            is_primary = arm_id == "ua_dsg_ctta"
            contrast_key = PRIMARY_NI_COMPARISON if is_primary else f"{arm_id}_vs_Static"
            res_ni = summarize_v2_paired_contrast(
                pooled_arm_dfs[arm_id],
                static_df,
                arm_a_name=arm_id,
                arm_b_name="static",
                strata=strata,
                n_bootstrap=n_bootstrap,
                seed=seed,
                non_inferiority_margin=non_inferiority_margin,
                is_primary_non_inferiority=is_primary,
            )
            ni_vs_static[contrast_key] = res_ni
            if not is_primary:
                secondary_ni_p[contrast_key] = float(res_ni["overall_wer_diff"]["ni_p_value_cluster_t"])

    holm_secondary_ni = apply_holm_bonferroni(secondary_ni_p, alpha=0.025)
    return {
        "primary_non_inferiority_comparison": PRIMARY_NI_COMPARISON,
        "non_inferiority_margin": float(non_inferiority_margin),
        "pairwise_comparisons": pairwise,
        "holm_bonferroni_pairwise": holm_pairwise,
        "non_inferiority_vs_static": ni_vs_static,
        "holm_bonferroni_secondary_ni": holm_secondary_ni,
    }


class _DryRunTinyCTC(torch.nn.Module):
    """Lightweight deterministic CTC architecture used exclusively for Stage 3B --dry-run fixture verification."""

    def __init__(self, d_model: int = 16, vocab: int = 10, pad_token_id: int = 0) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"pad_token_id": pad_token_id})()
        self.proj = torch.nn.Linear(d_model, d_model)
        self.encoder = torch.nn.Module()
        self.encoder.layers = torch.nn.ModuleList(
            [torch.nn.ModuleDict({"lin": torch.nn.Linear(d_model, d_model), "layer_norm": torch.nn.LayerNorm(d_model)})]
        )
        self.head = torch.nn.Linear(d_model, vocab)

    def forward(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None):
        x = self.proj(input_values)
        blk = self.encoder.layers[0]
        x = torch.tanh(blk["layer_norm"](blk["lin"](x)))
        return type("Out", (), {"logits": self.head(x)})()

    def _get_feat_extract_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        return input_lengths


class _DryRunDummyProc:
    """Minimal processor matching HuggingFace Wav2Vec2Processor signature for synthetic dry-run tests."""

    _VOCAB = {0: "", 1: "h", 2: "e", 3: "l", 4: "o", 5: " ", 6: "w", 7: "r", 8: "d", 9: "a"}

    def __call__(self, audios, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True):
        arrs = [np.asarray(a, dtype=np.float32) for a in audios]
        max_len = max(max(3, len(a) // 16) for a in arrs)
        feats = np.zeros((len(arrs), max_len, 16), dtype=np.float32)
        masks = np.zeros((len(arrs), max_len), dtype=np.int64)
        for i, a in enumerate(arrs):
            t_len = max(3, min(max_len, max(3, len(a) // 16)))
            for t in range(t_len):
                feats[i, t, :] = (a[:16] if len(a) >= 16 else np.pad(a, (0, 16 - len(a)))) + 0.01 * t
            masks[i, :t_len] = 1
        return type("Batch", (), {"input_values": torch.tensor(feats), "attention_mask": torch.tensor(masks)})()

    def batch_decode(self, pred_ids: torch.Tensor) -> list[str]:
        out: list[str] = []
        for row in pred_ids.cpu().tolist():
            chars, prev = [], None
            for idx in row:
                if idx != prev and idx != 0:
                    chars.append(self._VOCAB.get(int(idx), "a"))
                prev = idx
            txt = "".join(chars).strip()
            out.append(txt if txt else "hello")
        return out


def _set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _data_cfg_for_v1(cfg: dict[str, Any]) -> dict[str, Any]:
    """Adapt v2_research config structure to read-only v1 data.py helpers without modifying v1 files."""
    out = copy.deepcopy(cfg)
    ext = out.get("data", {}).get("external", {})
    out.setdefault("data", {})["supplementary"] = {
        "westbrook_repo": ext.get("westbrook_repo", "westbrook/English_Accent_DataSet"),
        "dialects_repo": ext.get("dialects_repo", "ylacombe/english_dialects"),
    }
    return out


def _score_eval_predictions_with_refs(ref_df: pd.DataFrame, pred_df: pd.DataFrame) -> pd.DataFrame:
    """Attach edit-distance counts from a labelled reference DataFrame onto sealed unlabelled predictions."""
    ref_map = ref_df.set_index("clip_id")
    ref_col = "ref" if "ref" in ref_df.columns else "real_ref"
    rows: list[dict[str, Any]] = []
    for rec in pred_df.to_dict("records"):
        cid = str(rec["clip_id"])
        ref_txt = clean_v2_text(str(ref_map.loc[cid, ref_col]))
        subs, dels, ins, hits, ref_words = v2_word_edit_counts(ref_txt, str(rec["hyp"]))
        merged = {**rec, "ref": ref_txt, "subs": int(subs), "dels": int(dels), "ins": int(ins), "hits": int(hits), "ref_words": int(ref_words)}
        if "speaker_id" not in merged and "speaker_id" in ref_map.columns:
            merged["speaker_id"] = str(ref_map.loc[cid, "speaker_id"])
        rows.append(merged)
    return pd.DataFrame(rows).sort_values("clip_id").reset_index(drop=True)


def _build_default_dry_run_fixture(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build deterministic multi-seed, stress, and external synthetic fixtures for dry-run orchestration tests."""
    strata = ["ExpandingCircle_L2", "OuterCircle_English", "UK_British_Isles", "US_Mainstream"]
    seeds = [int(s) for s in cfg["profiles"]["full_gpu"]["stream_seeds"]]

    def _make_edacc(split: str, prefix: str, n_convs: int = 2) -> pd.DataFrame:
        rows = []
        cid = 0
        for g_idx, g in enumerate(strata):
            for c_k in range(n_convs):
                conv_id = f"{prefix}_conv_{g_idx}_{c_k}"
                for u_k in range(2):
                    cid += 1
                    spk = f"{conv_id}_spk_{u_k}"
                    rows.append({
                        "clip_id": f"{prefix}_c_{cid:03d}",
                        "conv_id": conv_id,
                        "speaker_id": spk,
                        "stratum": g,
                        "accent": g,
                        "split": split,
                        "window": 0,
                        "duration_s": 0.04,
                        "corpus_src": "edacc",
                        "ref": f"{g.split('_')[0].lower()} word {cid}",
                        "waveform": np.linspace(0.05, 0.25, 64, dtype=np.float32) + 0.005 * cid,
                    })
        return pd.DataFrame(rows)

    can_df = _make_edacc("canary_sentinel", "dry_can")
    ho_df = _make_edacc("test_heldout", "dry_ho")

    streams_by_seed: dict[int, pd.DataFrame] = {}
    for seed in seeds:
        s_rows = []
        for w in (1, 2):
            for i in range(4):
                s_rows.append({
                    "clip_id": f"dry_s{seed}_w{w}_{i}",
                    "stratum": "Stream_Unlabelled",
                    "split": "stream",
                    "window": w,
                    "duration_s": 0.04,
                    "corpus_src": "cv27",
                    "speaker_id": f"dry_spk_{seed}_{w}_{i}",
                    "waveform": np.linspace(0.1, 0.35, 64, dtype=np.float32) + 0.005 * (seed % 17 + i + w),
                })
        streams_by_seed[seed] = pd.DataFrame(s_rows)

    stress_rows = []
    for w_idx, p_cfg in enumerate(cfg["data"]["acoustic_stress"]["phases"], start=1):
        for i in range(2):
            stress_rows.append({
                "clip_id": f"dry_stress_w{w_idx}_{i}",
                "stratum": str(p_cfg["name"]),
                "corpus_src": str(p_cfg["source"]),
                "split": "stress_stream",
                "window": w_idx,
                "duration_s": 0.04,
                "waveform": np.linspace(0.08, 0.30, 64, dtype=np.float32) + 0.01 * (w_idx + i),
            })
    stress_df = pd.DataFrame(stress_rows)

    apptek_raw = pd.DataFrame([
        {"clip_id": "dry_app_1", "call_id": "ac1", "speaker_id": "as1,as2", "accent": "en-US_General", "ref": "hello word", "duration_s": 0.04, "waveform": np.full(64, 0.15, dtype=np.float32)},
        {"clip_id": "dry_app_2", "call_id": "ac2", "speaker_id": "as1,as2", "accent": "en-US_General", "ref": "good morning", "duration_s": 0.04, "waveform": np.full(64, 0.18, dtype=np.float32)},
        {"clip_id": "dry_app_3", "call_id": "ac3", "speaker_id": "as3,as4", "accent": "en-GB", "ref": "hello tea", "duration_s": 0.04, "waveform": np.full(64, 0.20, dtype=np.float32)},
        {"clip_id": "dry_app_4", "call_id": "ac4", "speaker_id": "as5,as6", "accent": "en-IN", "ref": "thank you", "duration_s": 0.04, "waveform": np.full(64, 0.22, dtype=np.float32)},
        {"clip_id": "dry_app_5", "call_id": "ac5", "speaker_id": "as7,as8", "accent": "en-CN", "ref": "hello world", "duration_s": 0.04, "waveform": np.full(64, 0.24, dtype=np.float32)},
    ])
    apptek_df, apptek_comp_sum = build_apptek_connected_components(apptek_raw)

    wb_rows, dial_rows = [], []
    for c_name in ("vctk", "voxpopuli"):
        for sp_k in range(2):
            wb_rows.append({
                "clip_id": f"dry_wb_{c_name}_{sp_k}",
                "speaker_id": f"wb_spk_{c_name}_{sp_k}",
                "corpus_src": c_name,
                "stratum": c_name,
                "split": "supp_westbrook",
                "duration_s": 0.04,
                "ref": f"westbrook {c_name} sample {sp_k}",
                "waveform": np.full(64, 0.15 + 0.02 * sp_k, dtype=np.float32),
            })
    for d_name in ("irish_male", "scottish_female"):
        for sp_k in range(2):
            dial_rows.append({
                "clip_id": f"dry_dial_{d_name}_{sp_k}",
                "speaker_id": f"dial_spk_{d_name}_{sp_k}",
                "corpus_src": "english_dialects",
                "stratum": d_name,
                "split": "supp_dialects",
                "duration_s": 0.04,
                "ref": f"dialect {d_name} read {sp_k}",
                "waveform": np.full(64, 0.12 + 0.03 * sp_k, dtype=np.float32),
            })

    base_proc = _DryRunDummyProc()

    def _make_dry_model() -> tuple[torch.nn.Module, Any]:
        torch.manual_seed(42)
        return _DryRunTinyCTC(), base_proc

    edacc_inventory = {
        "mode": "dry_run_synthetic",
        "canary_conversations": int(can_df["conv_id"].nunique()),
        "heldout_conversations": int(ho_df["conv_id"].nunique()),
        "overlap_count": 0,
    }
    def _mem_sha(df_x: pd.DataFrame, tag: str) -> str:
        return compute_audio_collection_sha256([
            (str(r["clip_id"]), tag, hashlib.sha256(np.asarray(r["waveform"], dtype=np.float32).tobytes()).hexdigest())
            for r in df_x.to_dict("records")
        ])
    wb_df = pd.DataFrame(wb_rows)
    dial_df = pd.DataFrame(dial_rows)
    dry_ds_prov = {
        "edacc": {
            "repo_id": str(cfg["data"]["edacc"]["repo_id"]),
            "revision": str(cfg["data"]["edacc"]["revision"]),
            "canary_audio_content_sha256": _mem_sha(can_df, "dry_canary"),
            "heldout_audio_content_sha256": _mem_sha(ho_df, "dry_heldout"),
        },
        "cv27_streams": {
            str(s): {"audio_content_sha256": _mem_sha(sdf, f"dry_stream_{s}"), "clips": int(len(sdf))}
            for s, sdf in streams_by_seed.items()
        },
        "acoustic_stress": {"audio_content_sha256": _mem_sha(stress_df, "dry_stress"), "clips": int(len(stress_df))},
        "apptek": {
            "repo_id": str(cfg["data"]["external"]["apptek_repo"]),
            "revision": str(cfg["data"]["external"]["apptek_revision"]),
            "audio_content_sha256": _mem_sha(apptek_df, "dry_apptek"),
        },
        "westbrook": {
            "repo_id": str(cfg["data"]["external"]["westbrook_repo"]),
            "revision": str(cfg["data"]["external"]["westbrook_revision"]),
            "audio_content_sha256": _mem_sha(wb_df, "dry_westbrook"),
        },
        "english_dialects": {
            "repo_id": str(cfg["data"]["external"]["dialects_repo"]),
            "revision": str(cfg["data"]["external"]["dialects_revision"]),
            "audio_content_sha256": _mem_sha(dial_df, "dry_dialects"),
        },
    }
    return {
        "canary_frame": CanaryEvalFrame(can_df),
        "heldout_vault": SealedHeldOutVault(ho_df),
        "edacc_inventory": edacc_inventory,
        "streams_by_seed": streams_by_seed,
        "stress_stream_df": stress_df,
        "apptek_df": apptek_df,
        "apptek_components": apptek_comp_sum,
        "apptek_word_map": {"uh": "", "um": ""},
        "require_official_scorer_parity": False,
        "westbrook_df": wb_df,
        "dialects_df": dial_df,
        "dataset_provenance_extra": dry_ds_prov,
        "model_factory": _make_dry_model,
        "n_bootstrap_gate": 200,
        "n_bootstrap_eval": 200,
        "n_bootstrap_counterfactual": 100,
        "eval_batch_size": 4,
        "adapt_batch_size": 2,
        "dsuta_domain_k": 4,
        "dmsuta_bank_size": 2,
        "dmsuta_n_augmentations": 2,
    }


def _prepare_real_stage3b_inputs(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Load validated disjoint EDACC, exact CV27 streams, stress, and external datasets under pinned revisions & hashed audio caches."""
    validate_v2_provenance_config(cfg)
    validate_v2_soundfile_mp3_support(cfg)
    v1_cfg = _data_cfg_for_v1(cfg)
    run_validation_cache = V2ValidationCache()
    run_source_hash_memo: dict[Path, str] = {}
    run_pool_inv_memo: dict[tuple[str, ...], str] = {}
    can_raw, ho_raw, edacc_inv = build_edacc_v2_partitions(
        v1_cfg, "full_gpu", out_dir, use_cache=True, validation_cache=run_validation_cache
    )
    for d, split_lbl in ((can_raw, "canary_sentinel"), (ho_raw, "test_heldout")):
        d["ref"] = d["real_ref"].astype(str).map(clean_v2_text)
        d["split"] = split_lbl
    canary_frame = CanaryEvalFrame(can_raw)
    heldout_vault = SealedHeldOutVault(ho_raw)
    canary_frame.assert_disjoint_from(heldout_vault)

    streams_by_seed: dict[int, pd.DataFrame] = {}
    stream_meta_by_seed: dict[str, Any] = {}
    for seed in cfg["profiles"]["full_gpu"]["stream_seeds"]:
        s_dir = out_dir / f"seed_{int(seed)}"
        s_df, s_meta = build_v2_unlabelled_stream_manifest(
            v1_cfg,
            "full_gpu",
            s_dir,
            stream_seed=int(seed),
            use_cache=True,
            source_hash_memo=run_source_hash_memo,
            pool_inventory_memo=run_pool_inv_memo,
            validation_cache=run_validation_cache,
        )
        for bad_c in list(_FORBIDDEN_REF_COLS & set(s_df.columns)):
            s_df = s_df.drop(columns=[bad_c])
        verify_partition_disjointness(can_raw, ho_raw, s_df, cfg=v1_cfg)
        streams_by_seed[int(seed)] = s_df
        stream_meta_by_seed[str(int(seed))] = {
            "source": s_meta.get("source"),
            "parity_status": s_meta.get("parity_status"),
            "manifest_sha256": s_meta.get("manifest_sha256"),
            "audio_content_sha256": s_meta.get("audio_content_sha256"),
            "selected_stream_clips": s_meta.get("selected_stream_clips"),
        }

    stress_df, stress_meta = build_v2_acoustic_stress_stream(v1_cfg)
    stress_manifest_path = out_dir / "acoustic_stress" / "stress_stream_manifest.csv"
    stress_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    stress_df.drop(columns=list(_FORBIDDEN_REF_COLS & set(stress_df.columns)), errors="ignore").to_csv(stress_manifest_path, index=False)

    apptek_df, apptek_comp_sum, word_map, apptek_meta = load_apptek_v2_df(cfg)
    westbrook_df, westbrook_meta = load_westbrook_v2_df(cfg)
    dialects_df, dialects_meta = load_dialects_v2_df(cfg)

    device = get_default_device()
    model_id = str(cfg["model"]["model_id"])
    model_rev = validate_immutable_revision(cfg["model"].get("revision"), label=f"model ({model_id})")
    base_m, base_p, model_prov = load_v2_wav2vec2_asr(model_id, model_rev, device=device)
    model_weight_sha = model_prov["weight_sha256"]
    _release_model_references(base_m, base_p)

    ext_cfg = cfg["data"]["external"]
    return {
        "canary_frame": canary_frame,
        "heldout_vault": heldout_vault,
        "edacc_inventory": edacc_inv,
        "streams_by_seed": streams_by_seed,
        "stress_stream_df": stress_df,
        "apptek_df": apptek_df,
        "apptek_components": apptek_comp_sum,
        "apptek_word_map": word_map,
        "require_official_scorer_parity": bool(ext_cfg.get("require_official_scorer_parity", True)),
        "westbrook_df": westbrook_df,
        "dialects_df": dialects_df,
        "model_factory": lambda: load_v2_wav2vec2_asr(model_id, model_rev, device=device)[:2],
        "model_provenance_extra": {"weight_sha256": model_weight_sha},
        "dataset_provenance_extra": {
            "edacc": {**edacc_inv, "revision": str(cfg["data"]["edacc"]["revision"]), "splits": ["validation", "test"]},
            "apptek": apptek_meta,
            "westbrook": westbrook_meta,
            "english_dialects": dialects_meta,
            "cv27_streams": stream_meta_by_seed,
            "acoustic_stress": {
                **stress_meta,
                "manifest_sha256": _sha256_file(stress_manifest_path),
            },
        },
        "n_bootstrap_gate": int(cfg["dsg"]["n_bootstrap_gate"]),
        "n_bootstrap_eval": int(cfg["dsg"]["n_bootstrap_eval"]),
        "n_bootstrap_counterfactual": 5_000,
        "eval_batch_size": int(cfg["profiles"]["full_gpu"]["eval_batch_size"]),
    }


def _run_seed_trajectories(
    cfg: dict[str, Any],
    *,
    seed: int,
    stream_df: pd.DataFrame,
    canary_frame: CanaryEvalFrame,
    unlabelled_ho: pd.DataFrame,
    model_factory: Callable[[], tuple[torch.nn.Module, Any]],
    gate_cfg: V2DsgConfig,
    wer_gate_cfg: V2DsgConfig,
    eval_bs: int,
    seed_dir: Path,
    waveform_mem_cache: dict[str, np.ndarray] | None,
    keep_external_checkpoints: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any] | None]:
    """Execute all 9+2 arms with bounded model memory (retains models ONLY when keep_external_checkpoints=True)."""
    seed_dir.mkdir(parents=True, exist_ok=True)
    _set_all_seeds(seed)
    base_model, proc = model_factory()

    static_traj = run_v2_arm_trajectory(
        "static", cfg, stream_df=stream_df, canary_frame=canary_frame,
        heldout_unlabelled_manifest=unlabelled_ho,
        model_and_processor=(copy.deepcopy(base_model), proc),
        waveform_mem_cache=waveform_mem_cache, eval_bs_override=eval_bs,
    )
    static_traj["canary_final_df"].to_csv(seed_dir / "static_sentinel.csv", index=False)
    static_traj["heldout_final_pred_df"].to_csv(seed_dir / "static_test_unlabelled_pred.csv", index=False)

    ext_checkpoints: dict[str, Any] | None = (
        {"processor": proc, "arms": {"static": {"model": freeze_model_for_sealed_eval(static_traj["model"]), "adapter_obj": None}}}
        if keep_external_checkpoints
        else None
    )
    arm_trajs: dict[str, dict[str, Any]] = {"static": _compact_trajectory_for_deferred_eval(static_traj)}
    _release_model_references(None if keep_external_checkpoints else static_traj)

    dsuta_slow_adapter = None
    for arm_id in ARM_MANIFEST:
        if arm_id == "static":
            continue
        _set_all_seeds(seed)
        cur_gate = wer_gate_cfg if arm_id == "ua_wer_gate" else gate_cfg
        res = run_v2_arm_trajectory(
            arm_id,
            cfg,
            stream_df=stream_df,
            canary_frame=canary_frame,
            heldout_unlabelled_manifest=unlabelled_ho,
            static_canary_scored_df=arm_trajs["static"]["canary_final_df"],
            static_heldout_pred_df=arm_trajs["static"]["heldout_final_pred_df"],
            model_and_processor=(copy.deepcopy(base_model), proc),
            static_teacher_model=copy.deepcopy(base_model),
            waveform_mem_cache=waveform_mem_cache,
            eval_bs_override=eval_bs,
            dsg_cfg_override=cur_gate,
        )
        res["canary_final_df"].to_csv(seed_dir / f"{arm_id}_sentinel_history.csv", index=False)
        res["heldout_final_pred_df"].to_csv(seed_dir / f"{arm_id}_test_unlabelled_pred.csv", index=False)
        if res["window_logs"]:
            pd.DataFrame(res["window_logs"]).to_csv(seed_dir / f"{arm_id}_window_logs.csv", index=False)
        arm_trajs[arm_id] = _compact_trajectory_for_deferred_eval(res)

        if arm_id == "dsuta_slow":
            dsuta_slow_copy = copy.deepcopy(res.get("adapter_obj"))
        if ext_checkpoints is not None:
            frozen_m = freeze_model_for_sealed_eval(res["model"])
            ext_checkpoints["arms"][arm_id] = {
                "model": frozen_m,
                "adapter_obj": res.get("adapter_obj") if arm_id == "dmsuta_bank" else None,
            }
        else:
            _release_model_references(res)

    blank_id = int(cfg["model"].get("blank_id", 0))
    ep_cfg = cfg["baselines"]["episodic_suta_tier2"]
    ds_cfg = cfg["baselines"]["dsuta"]
    t2_ep = run_v2_tier2_reference_arm(
        "tier2_episodic_suta", copy.deepcopy(base_model), proc, unlabelled_ho,
        blank_id=blank_id, episodic_steps=int(ep_cfg["steps"]), lr=float(ep_cfg["lr"]),
        waveform_mem_cache=waveform_mem_cache,
    )
    assert dsuta_slow_copy is not None
    t2_ds = run_v2_tier2_reference_arm(
        "tier2_dsuta_full", dsuta_slow_copy.model, proc, unlabelled_ho,
        blank_id=blank_id, dsuta_slow_adapter=dsuta_slow_copy, fast_steps=int(ds_cfg["fast_steps"]),
        lr=float(ds_cfg["lr"]), waveform_mem_cache=waveform_mem_cache,
    )
    _release_model_references(base_model, dsuta_slow_copy)
    del dsuta_slow_copy, base_model
    return arm_trajs, {"tier2_episodic_suta": t2_ep, "tier2_dsuta_full": t2_ds}, ext_checkpoints


def _evaluate_external_sealed_suite(
    cfg: dict[str, Any],
    *,
    ext_checkpoints: dict[str, Any],
    inputs: dict[str, Any],
    ext_dir: Path,
    eval_bs: int,
    n_boot_eval: int,
    seed: int,
    waveform_mem_cache: dict[str, np.ndarray] | None,
) -> dict[str, Any]:
    """Evaluate frozen post-CV27 Tier 0/1 checkpoints inference-only across AppTek, Westbrook, and Dialects."""
    ext_dir.mkdir(parents=True, exist_ok=True)
    blank_id = int(cfg["model"].get("blank_id", 0))
    processor = ext_checkpoints["processor"]
    arm_ckpt_map = ext_checkpoints["arms"]

    frozen_models: dict[str, torch.nn.Module] = {}
    dmsuta_adapters: dict[str, DMSUTABankAdapter | None] = {}
    for arm_id, ckpt in arm_ckpt_map.items():
        if arm_id in TIER2_REFERENCES:
            raise PermissionError(f"Tier 2 arm {arm_id!r} cannot enter sealed external evaluation.")
        mdl = ckpt["model"]
        assert_model_frozen_for_sealed_eval(mdl, arm_id)
        frozen_models[arm_id] = mdl
        dmsuta_adapters[arm_id] = ckpt.get("adapter_obj") if arm_id == "dmsuta_bank" else None

    # 1. AppTek leaderboard_shortform (connected-component bootstrap)
    app_df = inputs["apptek_df"]
    app_unlabelled = app_df.drop(columns=list(_FORBIDDEN_REF_COLS & set(app_df.columns)), errors="ignore")
    app_scored: dict[str, pd.DataFrame] = {}
    for arm_id, mdl in frozen_models.items():
        assert_model_frozen_for_sealed_eval(mdl, arm_id)
        pred_df = evaluate_v2_model_unlabelled(
            mdl, processor, app_unlabelled, batch_size=eval_bs, blank_id=blank_id,
            waveform_mem_cache=waveform_mem_cache, dmsuta_adapter=dmsuta_adapters[arm_id],
        )
        assert_model_frozen_for_sealed_eval(mdl, arm_id)
        hyps = dict(zip(pred_df["clip_id"].astype(str), pred_df["hyp"].astype(str)))
        sc_df, _ = score_apptek_segments_df(
            app_df, hyps, word_dict_to_map=inputs["apptek_word_map"],
            require_official_scorer_parity=bool(inputs["require_official_scorer_parity"]),
        )
        sc_df.to_csv(ext_dir / f"apptek_shortform_{arm_id}_segments.csv", index=False)
        app_scored[arm_id] = sc_df
    apptek_summary = summarize_apptek_sealed_evaluation(
        app_scored, models_by_arm=frozen_models, n_bootstrap=n_boot_eval, seed=seed,
        non_inferiority_margin=float(cfg["statistics"]["non_inferiority_margin"]),
    )
    with open(ext_dir / "apptek_shortform_76comp_summary.json", "w", encoding="utf-8") as f:
        json.dump(apptek_summary, f, indent=2, default=str)

    # 2. Westbrook (strictly by corpus_src)
    wb_df = inputs["westbrook_df"]
    wb_unlabelled = wb_df.drop(columns=list(_FORBIDDEN_REF_COLS & set(wb_df.columns)), errors="ignore")
    wb_scored: dict[str, pd.DataFrame] = {}
    for arm_id, mdl in frozen_models.items():
        pred_df = evaluate_v2_model_unlabelled(
            mdl, processor, wb_unlabelled, batch_size=eval_bs, blank_id=blank_id,
            waveform_mem_cache=waveform_mem_cache, dmsuta_adapter=dmsuta_adapters[arm_id],
        )
        assert_model_frozen_for_sealed_eval(mdl, arm_id)
        wb_scored[arm_id] = _score_eval_predictions_with_refs(wb_df, pred_df)
    westbrook_summary = summarize_westbrook_by_corpus(
        wb_scored, models_by_arm=frozen_models, n_bootstrap=n_boot_eval, seed=seed,
    )
    with open(ext_dir / "westbrook_by_corpus_summary.json", "w", encoding="utf-8") as f:
        json.dump(westbrook_summary, f, indent=2, default=str)

    # 3. English Dialects (scripted British Isles, separate from EDACC)
    dial_df = inputs["dialects_df"]
    dial_unlabelled = dial_df.drop(columns=list(_FORBIDDEN_REF_COLS & set(dial_df.columns)), errors="ignore")
    dial_scored: dict[str, pd.DataFrame] = {}
    for arm_id, mdl in frozen_models.items():
        pred_df = evaluate_v2_model_unlabelled(
            mdl, processor, dial_unlabelled, batch_size=eval_bs, blank_id=blank_id,
            waveform_mem_cache=waveform_mem_cache, dmsuta_adapter=dmsuta_adapters[arm_id],
        )
        assert_model_frozen_for_sealed_eval(mdl, arm_id)
        dial_scored[arm_id] = _score_eval_predictions_with_refs(dial_df, pred_df)
    dialects_summary = summarize_english_dialects(
        dial_scored, models_by_arm=frozen_models, n_bootstrap=n_boot_eval, seed=seed,
    )
    with open(ext_dir / "english_dialects_summary.json", "w", encoding="utf-8") as f:
        json.dump(dialects_summary, f, indent=2, default=str)

    return {
        "apptek_summary": apptek_summary,
        "westbrook_summary": westbrook_summary,
        "english_dialects_summary": dialects_summary,
    }


DEFAULT_T4_VRAM_BUDGET_MB = 13824.0
DEFAULT_T4_MIN_HEADROOM_MB = 1024.0


def run_v2_gpu_preflight(
    *,
    config_path: str | Path | None = None,
    output_dir_override: str | Path | None = None,
    max_cv27_samples: int | None = None,
    max_edacc_samples: int = 2,
    external_samples_per_source: int = 1,
    run_hf_dataset_checks: bool = True,
    run_vram_lifecycle: bool = True,
    require_cuda: bool = False,
    require_t4_budget: bool = False,
    t4_budget_mb: float | None = None,
    min_headroom_mb: float | None = None,
    cv27_dir_override: Path | None = None,
    model_factory: Callable[[], tuple[torch.nn.Module, Any]] | None = None,
    dataset_loader_override: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    cuda_mem_probe: Callable[[str], dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Execute pre-Stage-3B runtime preflight with fail-closed T4 VRAM gate, label-blind EDACC check, and real batch sizes."""
    cfg_path = Path(config_path) if config_path is not None else DEFAULT_V2_CONFIG_PATH
    cfg = copy.deepcopy(load_v2_config(cfg_path))
    pinned_revs = validate_v2_provenance_config(cfg)
    sf_info = validate_v2_soundfile_mp3_support(cfg)
    prof_gpu = cfg["profiles"]["full_gpu"]
    eval_bs = int(prof_gpu["eval_batch_size"])
    adapt_bs = int(prof_gpu["adapt_batch_size"])
    pf_cfg = cfg.get("preflight", {})
    eff_cv27_samples = int(max_cv27_samples) if max_cv27_samples is not None else max(int(pf_cfg.get("cv27_sample_clips", 16)), eval_bs)
    configured_budget_mb = float(t4_budget_mb if t4_budget_mb is not None else pf_cfg.get("t4_vram_budget_mb", DEFAULT_T4_VRAM_BUDGET_MB))
    configured_headroom_mb = float(min_headroom_mb if min_headroom_mb is not None else pf_cfg.get("t4_min_headroom_mb", DEFAULT_T4_MIN_HEADROOM_MB))
    enforce_t4_fit = bool(require_cuda or require_t4_budget)

    def _pkg_ver(name: str) -> str | None:
        try:
            return importlib_metadata.version(name)
        except Exception:
            return None

    ext_cfg = cfg["data"]["external"]
    expected_whisper = str(ext_cfg.get("whisper_package_version", "openai-whisper==20250625"))
    whisper_ver = _pkg_ver("openai-whisper")
    if "==" in expected_whisper and whisper_ver != expected_whisper.split("==", 1)[1]:
        raise RuntimeError(f"Expected {expected_whisper}, found openai-whisper=={whisper_ver}")

    # 1. Execution guard & Held-Out vault isolation verification
    try:
        run_v2_suite(allow_stage3b_execution=False, dry_run=False, config_path=cfg_path)
        raise AssertionError("run_v2_suite(allow_stage3b_execution=False) unexpectedly succeeded")
    except PermissionError:
        pass

    dummy_vault = SealedHeldOutVault(
        pd.DataFrame([
            {
                "clip_id": "pf_ho_1",
                "conv_id": "pf_c1",
                "speaker_id": "pf_s1",
                "stratum": "US_Mainstream",
                "ref": "firewall check transcript",
            }
        ])
    )
    if set(dummy_vault.unlabelled_eval_manifest().columns) & _FORBIDDEN_REF_COLS:
        raise AssertionError("SealedHeldOutVault exposed forbidden reference column in unlabelled manifest")
    try:
        dummy_vault._score_predictions_with_token(
            pd.DataFrame([{"clip_id": "pf_ho_1", "hyp": "test"}]), token=object()
        )
        raise AssertionError("SealedHeldOutVault allowed unauthorized transcript scoring without private token")
    except PermissionError:
        pass

    # 2. RNG capture & restore check (fails closed if require_cuda=True and CUDA absent)
    if require_cuda and not torch.cuda.is_available() and cuda_mem_probe is None:
        raise RuntimeError("CUDA requested for preflight (require_cuda=True), but torch.cuda.is_available() is False.")
    rng_snap = capture_rng_state()
    py_a, np_a, tc_a = random.random(), float(np.random.random()), torch.rand(16)
    cu_a = torch.rand(16, device="cuda") if torch.cuda.is_available() else None
    restore_rng_state(rng_snap)
    py_b, np_b, tc_b = random.random(), float(np.random.random()), torch.rand(16)
    cu_b = torch.rand(16, device="cuda") if torch.cuda.is_available() else None
    if py_a != py_b or np_a != np_b or not torch.equal(tc_a, tc_b):
        raise RuntimeError("CPU RNG capture/restore mismatch during preflight.")
    if torch.cuda.is_available() and (cu_a is None or cu_b is None or not torch.equal(cu_a, cu_b)):
        raise RuntimeError("CUDA RNG capture/restore mismatch during preflight.")
    rng_report = {
        "cpu_rng_parity": True,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_rng_parity": True if torch.cuda.is_available() else "skipped_cpu_only",
    }

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_cache = Path(tmp_dir_str) / "preflight_cache"

        # 3. Actual local CV27 MP3 decoding, resampling & SHA-256 verification
        v1_cfg = _data_cfg_for_v1(cfg)
        cv27_dir = cv27_dir_override if cv27_dir_override is not None else resolve_cv27_dir(v1_cfg)
        if cv27_dir is None or not cv27_dir.exists():
            raise FileNotFoundError(
                "Actual Common Voice 27 directory not found for preflight while require_exact_cv27=true."
            )
        exposed_clips = load_exposed_registry(v1_cfg)["exposed_stream_clips"]
        all_mp3s = sorted(cv27_dir.glob("*.mp3"), key=lambda p: p.name)
        unexposed_mp3s = [p for p in all_mp3s if p.stem not in exposed_clips]
        if not unexposed_mp3s:
            raise FileNotFoundError(f"Zero unexposed CV27 .mp3 files found under {cv27_dir}")

        decoded_waveforms: list[np.ndarray] = []
        cv27_records: list[dict[str, Any]] = []
        for fpath in unexposed_mp3s[: max(1, eff_cv27_samples)]:
            cid = fpath.stem
            wav, _, pmeta = load_v2_source_hashed_waveform(
                cid, fpath, source_tag="cv27_preflight", cache_root=tmp_cache, target_sr=TARGET_SR
            )
            if wav.ndim != 1 or len(wav) == 0 or not np.isfinite(wav).all():
                raise RuntimeError(f"Invalid decoded waveform from CV27 MP3 {fpath}")
            rms = float(np.sqrt(np.mean(wav ** 2)))
            decoded_waveforms.append(wav)
            cv27_records.append({
                "clip_id": cid,
                "source_sha256": str(pmeta["source_sha256"]),
                "npy_sha256": str(pmeta["npy_sha256"]),
                "duration_s": round(float(len(wav) / TARGET_SR), 4),
                "rms": round(rms, 6),
            })

        cv27_digest = compute_audio_collection_sha256(
            [(r["clip_id"], r["source_sha256"], r["npy_sha256"]) for r in cv27_records]
        )
        cv27_report = {
            "resolved_cv27_dir": str(cv27_dir.resolve()),
            "total_unexposed_mp3_files": int(len(unexposed_mp3s)),
            "decoded_sample_count": int(len(cv27_records)),
            "sample_clips": cv27_records,
            "audio_content_sha256": cv27_digest,
        }

        # 4. Pinned HF dataset revisions (genuinely label-blind on EDACC: 'text' column never requested)
        if dataset_loader_override is not None:
            hf_report = dataset_loader_override(cfg)
        elif run_hf_dataset_checks:
            from datasets import Audio, load_dataset
            from huggingface_hub import hf_hub_download
            import pyarrow.parquet as pq
            from .external import build_apptek_text_normalizer, load_official_apptek_word_mappings

            for pkg_n, exp_v in {
                "soundfile": str(sf_info["required_soundfile_version"]),
                "openai-whisper": expected_whisper.split("==", 1)[1] if "==" in expected_whisper else "20250625",
                "more-itertools": "11.2.1",
                "jiwer": "4.0.0",
            }.items():
                if _pkg_ver(pkg_n) != exp_v:
                    raise RuntimeError(f"Runtime parity requires {pkg_n}=={exp_v}, got {_pkg_ver(pkg_n)}")

            ed_cfg = cfg["data"]["edacc"]
            ed_rev = pinned_revs[f"dataset:{ed_cfg['repo_id']}"]
            canary_pool, ed_blind_meta = fetch_edacc_v2_blind_canary_candidates(str(ed_cfg["repo_id"]), ed_rev, v1_cfg)
            canary_only = canary_pool.head(max(1, int(max_edacc_samples)))
            if canary_only.empty:
                raise RuntimeError("EDACC blind Canary preflight candidate pool is empty.")
            ed_decoded = 0
            for shard_name, srows in canary_only.groupby("shard"):
                pq_p = hf_hub_download(repo_id=str(ed_cfg["repo_id"]), filename=str(shard_name), repo_type="dataset", revision=ed_rev)
                pf = pq.ParquetFile(pq_p)
                for _, sr in srows.iterrows():
                    ridx = int(sr["shard_row"])
                    off = 0
                    for rg in range(pf.num_row_groups):
                        nr = pf.metadata.row_group(rg).num_rows
                        if off <= ridx < off + nr:
                            aud = pf.read_row_group(rg, columns=["audio"]).take([ridx - off]).column("audio").to_pylist()[0]
                            w_ed, _, _ = decode_v2_hf_audio_entry(aud, target_sr=TARGET_SR)
                            if len(w_ed) == 0 or not np.isfinite(w_ed).all():
                                raise RuntimeError("EDACC preflight decode produced invalid audio.")
                            ed_decoded += 1
                            break
                        off += nr

            app_rev = pinned_revs[f"dataset:{ext_cfg['apptek_repo']}"]
            wm, wm_sha = load_official_apptek_word_mappings(str(ext_cfg["apptek_repo"]), revision=app_rev)
            norm_fn, _, _ = build_apptek_text_normalizer(word_dict_to_map=wm, require_official_scorer_parity=True)
            _ = norm_fn("four fifty three", False)
            ds_app = load_dataset(str(ext_cfg["apptek_repo"]), str(ext_cfg["apptek_config"]), revision=app_rev)
            sp_app = "test" if "test" in ds_app else sorted(ds_app.keys())[0]
            app_s = ds_app[sp_app].cast_column("audio", Audio(decode=False))
            app_decoded = 0
            for i in range(min(len(app_s), max(1, int(external_samples_per_source)))):
                w_a, _, _ = decode_v2_hf_audio_entry(app_s[i]["audio"], target_sr=TARGET_SR)
                if len(w_a) == 0 or not np.isfinite(w_a).all():
                    raise RuntimeError("AppTek preflight decode produced invalid audio.")
                app_decoded += 1

            wb_rev = pinned_revs[f"dataset:{ext_cfg['westbrook_repo']}"]
            wb_pq = hf_hub_download(repo_id=str(ext_cfg["westbrook_repo"]), filename="data/validation-00000-of-00001.parquet", repo_type="dataset", revision=wb_rev)
            wb_df_s = pd.read_parquet(wb_pq).head(max(1, int(external_samples_per_source)))
            wb_decoded = 0
            for _, wr in wb_df_s.iterrows():
                w_w, _, _ = decode_v2_hf_audio_entry(wr["audio"], target_sr=TARGET_SR)
                if len(w_w) == 0 or not np.isfinite(w_w).all():
                    raise RuntimeError("Westbrook preflight decode produced invalid audio.")
                wb_decoded += 1

            dial_rev = pinned_revs[f"dataset:{ext_cfg['dialects_repo']}"]
            ds_dial = load_dataset(str(ext_cfg["dialects_repo"]), "irish_male", split="train", revision=dial_rev).cast_column("audio", Audio(decode=False))
            dial_decoded = 0
            for i in range(min(len(ds_dial), max(1, int(external_samples_per_source)))):
                w_d, _, _ = decode_v2_hf_audio_entry(ds_dial[i]["audio"], target_sr=TARGET_SR)
                if len(w_d) == 0 or not np.isfinite(w_d).all():
                    raise RuntimeError("English Dialects preflight decode produced invalid audio.")
                dial_decoded += 1

            hf_report = {
                "status": "verified",
                "edacc_canary_decoded": int(ed_decoded),
                "edacc_revision": ed_rev,
                "edacc_preflight_projected_columns": ed_blind_meta["projected_columns"],
                "apptek_decoded": int(app_decoded),
                "apptek_word_mappings_sha256": wm_sha,
                "westbrook_decoded": int(wb_decoded),
                "dialects_decoded": int(dial_decoded),
                "heldout_transcripts_materialized": False,
                "heldout_transcripts_read": False,
                "heldout_transcripts_scored": False,
            }
        else:
            hf_report = {
                "status": "skipped_by_flag",
                "heldout_transcripts_materialized": False,
                "heldout_transcripts_read": False,
                "heldout_transcripts_scored": False,
            }

        # 5. Faithful primary-seed 9-checkpoint retention + real batch-size peak VRAM gate
        if run_vram_lifecycle:
            device = get_default_device()
            model_id = str(cfg["model"]["model_id"])
            model_rev = pinned_revs[f"model:{model_id}"]
            is_cuda = bool(torch.cuda.is_available())
            cuda_stats_active = bool(is_cuda or cuda_mem_probe is not None)
            device_name = (
                str(torch.cuda.get_device_name(0))
                if is_cuda
                else ("simulated_cuda_probe" if cuda_mem_probe is not None else "cpu")
            )
            if cuda_mem_probe is not None:
                before_stats = cuda_mem_probe("before")
                pre_alloc_mb = float(before_stats.get("allocated_mb", 0.0))
            elif is_cuda:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                pre_alloc_mb = float(torch.cuda.memory_allocated() / (1024 ** 2))
            else:
                pre_alloc_mb = 0.0

            base_model, proc = (
                model_factory() if model_factory is not None else load_v2_wav2vec2_asr(model_id, model_rev, device=device)[:2]
            )
            base_weight_sha = compute_model_weight_sha256(base_model)
            pool_wavs = decoded_waveforms if decoded_waveforms else [np.zeros(1600, dtype=np.float32)]
            adapt_wavs = [pool_wavs[i % len(pool_wavs)] for i in range(adapt_bs)]
            eval_wavs = [pool_wavs[i % len(pool_wavs)] for i in range(eval_bs)]

            adapt_inputs = proc(adapt_wavs, sampling_rate=TARGET_SR, return_tensors="pt", padding=True, return_attention_mask=True)
            adapt_iv = adapt_inputs.input_values.to(device)
            adapt_am = adapt_inputs.attention_mask.to(device)
            eval_inputs = proc(eval_wavs, sampling_rate=TARGET_SR, return_tensors="pt", padding=True, return_attention_mask=True)
            eval_iv = eval_inputs.input_values.to(device)
            eval_am = eval_inputs.attention_mask.to(device)
            if int(adapt_iv.shape[0]) != adapt_bs or int(eval_iv.shape[0]) != eval_bs:
                raise AssertionError(
                    f"Preflight batch size mismatch: adapt={int(adapt_iv.shape[0])} vs {adapt_bs}, eval={int(eval_iv.shape[0])} vs {eval_bs}"
                )

            ext_ckpts: dict[str, dict[str, Any]] = {
                "static": {"model": freeze_model_for_sealed_eval(copy.deepcopy(base_model)), "adapter_obj": None}
            }
            for arm_id in ARM_MANIFEST:
                if arm_id == "static":
                    continue
                live_m = copy.deepcopy(base_model)
                static_teacher = copy.deepcopy(base_model)
                if arm_id == "ua_dsg_ctta":
                    freeze_except_layernorm(live_m, max_layer=cfg["ua_suta"]["max_layernorm_layer"])
                    opt = torch.optim.AdamW([p for p in live_m.parameters() if p.requires_grad], lr=float(cfg["ua_suta"]["lr"]))
                    opt.zero_grad(set_to_none=True)
                    live_m.train()
                    out = live_m(adapt_iv, attention_mask=adapt_am)
                    logits = out.logits if hasattr(out, "logits") else out[0]
                    out_lens = get_ctc_output_lengths(live_m, adapt_am, int(logits.shape[1]), int(logits.shape[0]))
                    loss, _ = compute_official_suta_loss(
                        logits,
                        out_lens,
                        em_coef=float(cfg["baselines"]["csuta"]["em_coef"]),
                        temperature=float(cfg["baselines"]["csuta"]["temperature"]),
                        non_blank=True,
                        blank_id=int(cfg["model"].get("blank_id", 0)),
                    )
                    loss.backward()
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    del opt, out, logits, loss
                dms_adapter = (
                    DMSUTABankAdapter(
                        copy.deepcopy(base_model),
                        proc,
                        blank_id=int(cfg["model"].get("blank_id", 0)),
                        bank_size=int(cfg["baselines"]["dmsuta"]["bank_size"]),
                        lr=float(cfg["baselines"]["dmsuta"]["lr"]),
                        ema_alpha=float(cfg["baselines"]["dmsuta"]["ema_alpha"]),
                        n_augmentations=int(cfg["baselines"]["dmsuta"]["n_augmentations"]),
                        conf_mult=float(cfg["baselines"]["dmsuta"]["conf_mult"]),
                        var_mult=float(cfg["baselines"]["dmsuta"]["var_mult"]),
                    )
                    if arm_id == "dmsuta_bank"
                    else None
                )
                ext_ckpts[arm_id] = {
                    "model": freeze_model_for_sealed_eval(live_m),
                    "adapter_obj": dms_adapter,
                }
                del static_teacher

            with torch.no_grad():
                for arm_entry in ext_ckpts.values():
                    m_eval = arm_entry["model"]
                    assert_model_frozen_for_sealed_eval(m_eval, "preflight")
                    _ = m_eval(eval_iv, attention_mask=eval_am)

            retained_cnt = len(ext_ckpts)
            adapt_shape = list(adapt_iv.shape)
            eval_shape = list(eval_iv.shape)
            if cuda_mem_probe is not None:
                pk = cuda_mem_probe("peak")
                peak_alloc_mb = float(pk["peak_allocated_mb"])
                peak_res_mb = float(pk["peak_reserved_mb"])
                total_vram_mb: float | None = float(pk["total_vram_mb"])
                device_name = str(pk.get("device_name", device_name))
            elif is_cuda:
                torch.cuda.synchronize()
                peak_alloc_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
                peak_res_mb = float(torch.cuda.max_memory_reserved() / (1024 ** 2))
                total_vram_mb = float(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2))
            else:
                peak_alloc_mb, peak_res_mb, total_vram_mb = 0.0, 0.0, None

            _release_model_references(ext_ckpts, base_model)
            del adapt_iv, adapt_am, adapt_inputs, eval_iv, eval_am, eval_inputs, ext_ckpts, base_model, proc
            if cuda_mem_probe is not None:
                af = cuda_mem_probe("after")
                post_alloc_mb = float(af.get("allocated_mb", 0.0))
                post_res_mb = float(af.get("reserved_mb", 0.0))
            elif is_cuda:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                post_alloc_mb = float(torch.cuda.memory_allocated() / (1024 ** 2))
                post_res_mb = float(torch.cuda.memory_reserved() / (1024 ** 2))
            else:
                post_alloc_mb, post_res_mb = 0.0, 0.0

            if cuda_stats_active and total_vram_mb is not None:
                effective_budget_mb = min(configured_budget_mb, total_vram_mb - configured_headroom_mb)
                alloc_ok = bool(peak_alloc_mb <= effective_budget_mb)
                reserved_ok = bool(peak_res_mb <= effective_budget_mb)
                headroom_ok = bool(peak_res_mb <= (total_vram_mb - configured_headroom_mb))
                fits_t4: bool | None = bool(alloc_ok and reserved_ok and headroom_ok)
                vram_status = "verified_cuda" if fits_t4 else "failed_over_t4_budget"
            else:
                effective_budget_mb = configured_budget_mb
                fits_t4 = None
                vram_status = "cpu_synthetic_not_cuda" if model_factory is not None else "cpu_only_not_cuda"

            vram_report = {
                "status": vram_status,
                "device": str(device),
                "device_name": device_name,
                "model_id": model_id,
                "model_revision": model_rev,
                "base_weight_sha256": base_weight_sha,
                "adapt_batch_size_exercised": int(adapt_bs),
                "eval_batch_size_exercised": int(eval_bs),
                "adapt_tensor_shape": adapt_shape,
                "eval_tensor_shape": eval_shape,
                "simultaneously_retained_checkpoints": int(retained_cnt),
                "dmsuta_bank_retained": True,
                "pre_alloc_mb": round(pre_alloc_mb, 2),
                "peak_vram_allocated_mb": round(peak_alloc_mb, 2),
                "peak_vram_reserved_mb": round(peak_res_mb, 2),
                "post_release_vram_allocated_mb": round(post_alloc_mb, 2),
                "post_release_vram_reserved_mb": round(post_res_mb, 2),
                "device_total_vram_mb": round(total_vram_mb, 2) if total_vram_mb is not None else None,
                "configured_t4_budget_mb": round(configured_budget_mb, 2),
                "min_headroom_mb": round(configured_headroom_mb, 2),
                "effective_budget_mb": round(effective_budget_mb, 2),
                "fits_16gb_t4_budget": fits_t4,
            }
        else:
            vram_report = {"status": "skipped_by_flag", "fits_16gb_t4_budget": None}

    if vram_report["status"] == "failed_over_t4_budget":
        overall_status = "failed_over_t4_budget"
    elif (
        vram_report["status"] == "verified_cuda"
        and hf_report.get("status") == "verified"
        and rng_report["cuda_rng_parity"] is True
    ):
        overall_status = "verified_gpu_ready"
    else:
        overall_status = "partial_or_cpu_only_not_gpu_ready"

    report = {
        "protocol_id": cfg["protocol"]["id"],
        "overall_status": overall_status,
        "stage3b_execution_blocked_by_default": True,
        "heldout_firewall": {
            "deferred_scoring_boundary_verified": True,
            "unlabelled_manifest_strips_transcripts": True,
            "edacc_preflight_transcript_text_materialized": bool(hf_report.get("heldout_transcripts_materialized", False)),
            "edacc_preflight_heldout_transcripts_scored": bool(hf_report.get("heldout_transcripts_scored", False)),
        },
        "soundfile_support": sf_info,
        "packages": {
            "soundfile": _pkg_ver("soundfile"),
            "openai_whisper": whisper_ver,
            "more_itertools": _pkg_ver("more-itertools"),
            "jiwer": _pkg_ver("jiwer"),
        },
        "rng_parity": rng_report,
        "cv27_mp3_preflight": cv27_report,
        "hf_datasets_preflight": hf_report,
        "vram_lifecycle_preflight": vram_report,
    }
    if output_dir_override is not None:
        out_dir = Path(output_dir_override)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "preflight_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    if vram_report["status"] == "failed_over_t4_budget" and enforce_t4_fit:
        raise RuntimeError(
            f"GPU VRAM preflight exceeded conservative T4 budget: "
            f"peak_alloc={vram_report['peak_vram_allocated_mb']} MB, "
            f"peak_reserved={vram_report['peak_vram_reserved_mb']} MB, "
            f"effective_budget={vram_report['effective_budget_mb']} MB, "
            f"total={vram_report['device_total_vram_mb']} MB."
        )
    return report


def run_v2_suite(
    *,
    allow_stage3b_execution: bool = False,
    dry_run: bool = False,
    config_path: str | Path | None = None,
    output_dir_override: str | Path | None = None,
    dry_run_fixture: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute full Stage 3B research suite (or explicit deterministic --dry-run orchestration test).

    Ordering guarantee: ALL 5-seed adaptation trajectories, Tier 2 trajectories, acoustic stress
    trajectories, and sealed external benchmark inferences finish BEFORE evaluate_deferred_heldout_suite
    reads Held-Out reference transcripts.
    """
    if not allow_stage3b_execution and not dry_run:
        raise PermissionError(
            "Stage 3B GPU execution is NOT authorized in Stage 3A. Use dry_run=True for orchestration smoke or explicit Stage 3B approval."
        )

    cfg = copy.deepcopy(load_v2_config(config_path))
    if dry_run:
        default_dir = PROJECT_ROOT / str(cfg["protocol"].get("stage3b_dry_run_dir", "results/v2_dry_run"))
    else:
        default_dir = PROJECT_ROOT / str(cfg["protocol"]["results_dir"])
    out_dir = Path(output_dir_override) if output_dir_override is not None else default_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs = (
        dry_run_fixture if (dry_run and dry_run_fixture is not None) else (_build_default_dry_run_fixture(cfg) if dry_run else _prepare_real_stage3b_inputs(cfg, out_dir))
    )
    if dry_run:
        cfg["profiles"]["full_gpu"]["adapt_batch_size"] = int(inputs.get("adapt_batch_size", cfg["profiles"]["full_gpu"]["adapt_batch_size"]))
        cfg["baselines"]["dsuta"]["domain_k"] = int(inputs.get("dsuta_domain_k", cfg["baselines"]["dsuta"]["domain_k"]))
        cfg["baselines"]["dmsuta"]["bank_size"] = int(inputs.get("dmsuta_bank_size", cfg["baselines"]["dmsuta"]["bank_size"]))
        cfg["baselines"]["dmsuta"]["n_augmentations"] = int(inputs.get("dmsuta_n_augmentations", cfg["baselines"]["dmsuta"]["n_augmentations"]))

    with open(out_dir / "frozen_experiment_v2.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    with open(out_dir / "edacc_inventory.json", "w", encoding="utf-8") as f:
        json.dump(inputs["edacc_inventory"], f, indent=2, default=str)

    canary_frame: CanaryEvalFrame = inputs["canary_frame"]
    heldout_vault: SealedHeldOutVault = inputs["heldout_vault"]
    unlabelled_ho = heldout_vault.unlabelled_eval_manifest()
    strata = sorted(canary_frame.to_dataframe()["stratum"].astype(str).unique().tolist())

    eval_bs = int(inputs.get("eval_batch_size", cfg["profiles"]["full_gpu"]["eval_batch_size"]))
    n_boot_gate = int(inputs.get("n_bootstrap_gate", cfg["dsg"]["n_bootstrap_gate"]))
    n_boot_eval = int(inputs.get("n_bootstrap_eval", cfg["dsg"]["n_bootstrap_eval"]))
    n_boot_cf = int(inputs.get("n_bootstrap_counterfactual", 5_000))
    n_windows = int(cfg["profiles"]["full_gpu"]["n_windows"])
    stress_n_windows = int(cfg["profiles"]["full_gpu"].get("stress_n_windows", len(cfg["data"]["acoustic_stress"]["phases"])))
    seeds = [int(s) for s in cfg["profiles"]["full_gpu"]["stream_seeds"]]
    primary_seed = 42 if 42 in seeds else seeds[0]

    gate_cfg = V2DsgConfig(
        alpha_seq=float(cfg["dsg"]["alpha_seq"]), n_windows=n_windows, n_seeds_experiment=len(seeds),
        error_control_scope=str(cfg["dsg"]["error_control_scope"]), gate_mode="full_v2",
        n_bootstrap=n_boot_gate, seed=int(cfg["dsg"]["seed"]),
        resampling_method=str(cfg["dsg"].get("resampling_method", "unstratified_rejection")),
        mc_indeterminacy_tol=float(cfg["dsg"].get("mc_indeterminacy_tol", 0.0002)),
    )
    wer_gate_cfg = V2DsgConfig(**{**gate_cfg.__dict__, "gate_mode": "wer_only"})
    stress_gate_cfg = V2DsgConfig(**{**gate_cfg.__dict__, "n_windows": stress_n_windows})
    stress_wer_gate_cfg = V2DsgConfig(**{**stress_gate_cfg.__dict__, "gate_mode": "wer_only"})
    waveform_mem_cache: dict[str, np.ndarray] = {}

    if dry_run and "model_provenance_extra" not in inputs:
        dry_m, _ = inputs["model_factory"]()
        model_prov_extra = {"weight_sha256": compute_model_weight_sha256(dry_m), "synthetic_dry_run_model": True}
        _release_model_references(dry_m)
    else:
        model_prov_extra = inputs.get("model_provenance_extra")

    repro = collect_reproducibility_manifest(
        cfg,
        config_path=config_path or DEFAULT_V2_CONFIG_PATH,
        model_provenance_extra=model_prov_extra,
        dataset_provenance_extra=inputs.get("dataset_provenance_extra"),
    )
    with open(out_dir / "reproducibility_manifest.json", "w", encoding="utf-8") as f:
        json.dump(repro, f, indent=2)
    with open(out_dir / "git_commit.txt", "w", encoding="utf-8") as f:
        f.write(str(repro.get("git_head", "unknown")) + "\n")

    # Stage 1 & Stage 3: Execute primary seed (retaining frozen checkpoints for external eval), run external eval,
    # immediately release seed-42 checkpoints, then execute remaining seeds with bounded <=1-2 model memory.
    trajs_by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    t2_by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    ordered_seeds = [primary_seed] + [s for s in seeds if s != primary_seed]
    ext_results: dict[str, Any] = {}
    for seed in ordered_seeds:
        is_primary = seed == primary_seed
        arm_t, t2_t, ext_ckpts = _run_seed_trajectories(
            cfg, seed=seed, stream_df=inputs["streams_by_seed"][seed],
            canary_frame=canary_frame, unlabelled_ho=unlabelled_ho,
            model_factory=inputs["model_factory"], gate_cfg=gate_cfg, wer_gate_cfg=wer_gate_cfg,
            eval_bs=eval_bs, seed_dir=out_dir / f"seed_{seed}", waveform_mem_cache=waveform_mem_cache,
            keep_external_checkpoints=is_primary,
        )
        trajs_by_seed[seed] = arm_t
        t2_by_seed[seed] = t2_t
        if is_primary:
            assert ext_ckpts is not None
            ext_results = _evaluate_external_sealed_suite(
                cfg, ext_checkpoints=ext_ckpts, inputs=inputs, ext_dir=out_dir / "external",
                eval_bs=eval_bs, n_boot_eval=n_boot_eval, seed=primary_seed,
                waveform_mem_cache=waveform_mem_cache,
            )
            _release_model_references(ext_ckpts["arms"], ext_ckpts)

    # Stage 2: 6-Window Acoustic Stress Sequence (stress_n_windows=6 -> 90 hypotheses; releases models cleanly)
    stress_dir = out_dir / "acoustic_stress"
    stress_arm_t, stress_t2_t, _ = _run_seed_trajectories(
        cfg, seed=int(cfg["data"]["seed"]), stream_df=inputs["stress_stream_df"],
        canary_frame=canary_frame, unlabelled_ho=unlabelled_ho,
        model_factory=inputs["model_factory"], gate_cfg=stress_gate_cfg, wer_gate_cfg=stress_wer_gate_cfg,
        eval_bs=eval_bs, seed_dir=stress_dir, waveform_mem_cache=waveform_mem_cache,
        keep_external_checkpoints=False,
    )

    # Stage 4: Strictly Deferred Offline Held-Out Scoring & Multi-Seed Pooling
    ni_margin = float(cfg["statistics"]["non_inferiority_margin"])
    per_seed_deferred: dict[int, dict[str, Any]] = {}
    pooled_arm_clip_dfs: dict[str, dict[int, pd.DataFrame]] = {arm_id: {} for arm_id in ARM_MANIFEST}
    for seed in seeds:
        def_res = evaluate_deferred_heldout_suite(
            heldout_vault, trajs_by_seed[seed], strata=strata, tier2_trajectories=t2_by_seed[seed],
            n_bootstrap=n_boot_eval, n_bootstrap_counterfactual=n_boot_cf, seed=seed,
            non_inferiority_margin=ni_margin,
        )
        seed_dir = out_dir / f"seed_{seed}"
        for arm_id, sdf in def_res["scored_arms"].items():
            sdf.to_csv(seed_dir / f"{arm_id}_test_history.csv", index=False)
            pooled_arm_clip_dfs[arm_id][seed] = sdf
        for arm_id, cf_df in def_res["counterfactual_tables"].items():
            cf_df.to_csv(seed_dir / f"{arm_id}_counterfactual_cand_test.csv", index=False)
        seed_payload = {
            "seed": seed,
            "deferred_scoring_only": def_res["deferred_scoring_only"],
            "usefulness_summaries": def_res["usefulness_summaries"],
            "primary_comparisons": def_res["primary_comparisons"],
            "tier2_references": {k: {kk: vv for kk, vv in v.items() if kk != "scored_df"} for k, v in def_res["tier2_references"].items()},
        }
        with open(seed_dir / "seed_results_v2.json", "w", encoding="utf-8") as f:
            json.dump(seed_payload, f, indent=2, default=str)
        per_seed_deferred[seed] = seed_payload

    pooled_dfs = {arm_id: aggregate_multi_seed_clip_counts(seed_map) for arm_id, seed_map in pooled_arm_clip_dfs.items()}
    pooled_summary = summarize_v2_primary_comparisons(
        pooled_dfs, strata=strata, n_bootstrap=n_boot_eval, seed=int(cfg["data"]["seed"]), non_inferiority_margin=ni_margin,
    )

    stress_def = evaluate_deferred_heldout_suite(
        heldout_vault, stress_arm_t, strata=strata, tier2_trajectories=stress_t2_t,
        n_bootstrap=n_boot_eval, n_bootstrap_counterfactual=n_boot_cf, seed=int(cfg["data"]["seed"]),
        non_inferiority_margin=ni_margin,
    )
    for arm_id, sdf in stress_def["scored_arms"].items():
        sdf.to_csv(stress_dir / f"stress_{arm_id}_test_history.csv", index=False)
    for arm_id, cf_df in stress_def["counterfactual_tables"].items():
        cf_df.to_csv(stress_dir / f"stress_{arm_id}_counterfactual_cand_test.csv", index=False)
    stress_payload = {
        "deferred_scoring_only": stress_def["deferred_scoring_only"],
        "usefulness_summaries": stress_def["usefulness_summaries"],
        "primary_comparisons": stress_def["primary_comparisons"],
        "tier2_references": {k: {kk: vv for kk, vv in v.items() if kk != "scored_df"} for k, v in stress_def["tier2_references"].items()},
    }
    with open(stress_dir / "stress_summary_v2.json", "w", encoding="utf-8") as f:
        json.dump(stress_payload, f, indent=2, default=str)

    retained_lifecycle = {
        "primary_external_seed": primary_seed,
        "trajectories_retained_model_keys": {
            str(s): sorted(k for k, v in trajs_by_seed[s].items() if "model" in v or "adapter_obj" in v)
            for s in seeds
        },
        "stress_retained_model_keys": sorted(k for k, v in stress_arm_t.items() if "model" in v or "adapter_obj" in v),
        "post_external_checkpoints_released": True,
        "deferred_eval_uses_compact_predictions_only": True,
    }
    gate_horizons = {
        "primary_n_windows": int(gate_cfg.n_windows),
        "primary_total_hypotheses_per_trajectory": int(gate_cfg.total_family_hypotheses(len(strata))),
        "stress_n_windows": int(stress_gate_cfg.n_windows),
        "stress_total_hypotheses_per_trajectory": int(stress_gate_cfg.total_family_hypotheses(len(strata))),
    }
    suite_summary = {
        "protocol_id": cfg["protocol"]["id"],
        "execution_mode": "dry_run_fixture" if dry_run else "stage3b_confirmatory",
        "deferred_scoring_verified": True,
        "seeds_completed": seeds,
        "tier0_1_arms_completed": list(ARM_MANIFEST.keys()),
        "tier2_references_completed": list(TIER2_REFERENCES.keys()),
        "gate_horizons": gate_horizons,
        "retained_model_lifecycle": retained_lifecycle,
        "pinned_revisions": repro["pinned_revisions"],
        "pooled_multi_seed": pooled_summary,
        "per_seed_summaries": per_seed_deferred,
        "acoustic_stress": stress_payload,
        "external_benchmarks": ext_results,
    }
    with open(out_dir / "suite_summary_v2.json", "w", encoding="utf-8") as f:
        json.dump(suite_summary, f, indent=2, default=str)

    artifact_hashes = {
        os.path.relpath(p, out_dir).replace("\\", "/"): _sha256_file(p)
        for p in sorted(out_dir.rglob("*"))
        if p.is_file() and p.name != "experiment_receipt.json"
    }
    receipt = {
        "status": "dry_run_completed" if dry_run else "stage3b_completed",
        "execution_mode": suite_summary["execution_mode"],
        "allow_stage3b_execution": bool(allow_stage3b_execution),
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "results_dir": str(out_dir),
        "deferred_scoring_verified": True,
        "git_head": repro.get("git_head", "unknown"),
        "pinned_revisions": repro["pinned_revisions"],
        "model_provenance": repro["model_provenance"],
        "dataset_provenance": repro["dataset_provenance"],
        "manifest_hashes": repro["manifest_hashes"],
        "gate_horizons": gate_horizons,
        "retained_model_lifecycle": retained_lifecycle,
        "artifact_count": len(artifact_hashes),
        "artifact_sha256": artifact_hashes,
    }
    with open(out_dir / "experiment_receipt.json", "w", encoding="utf-8") as f:
        json.dump(receipt, f, indent=2)

    return {
        "status": receipt["status"],
        "execution_mode": suite_summary["execution_mode"],
        "results_dir": str(out_dir),
        "seeds_completed": seeds,
        "tier0_1_arms_completed": suite_summary["tier0_1_arms_completed"],
        "tier2_references_completed": suite_summary["tier2_references_completed"],
        "gate_horizons": gate_horizons,
        "retained_model_lifecycle": retained_lifecycle,
        "suite_summary_path": str(out_dir / "suite_summary_v2.json"),
        "receipt_path": str(out_dir / "experiment_receipt.json"),
        "artifact_count": len(artifact_hashes),
    }
