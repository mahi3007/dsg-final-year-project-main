"""Stage 3A/v2 Orchestrator: Unified 9+2 Arm Pipeline, Atomic Rollback, Counterfactual Audit & Stage 3B Guard."""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
import yaml

from ..data import PROJECT_ROOT, TARGET_SR, load_cached_waveform
from ..metrics import compute_ctc_uncertainty, pooled_wer_from_counts
from ..models import (
    compute_parameter_drift,
    freeze_except_layernorm,
    get_ctc_output_lengths,
    get_default_device,
    load_wav2vec2_asr,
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
)
from .external import (
    assert_model_frozen_for_sealed_eval,
    freeze_model_for_sealed_eval,
)
from .gate import V2DsgConfig, evaluate_v2_dsg_gate
from .state import capture_atomic_state, restore_atomic_state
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
    """Load and validate the locked v2_research YAML configuration."""
    cfg_path = Path(path) if path is not None else DEFAULT_V2_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    build_machine_readable_arm_manifest(cfg)
    return cfg


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_reproducibility_manifest(
    cfg: dict[str, Any],
    *,
    config_path: str | Path = DEFAULT_V2_CONFIG_PATH,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Compute SHA-256 hashes of v2 config, v2 & v1 source files, git state, and data manifests."""
    root = Path(project_root) if project_root is not None else PROJECT_ROOT
    cfg_file = Path(config_path)
    file_hashes: dict[str, str] = {}

    if cfg_file.exists():
        file_hashes[os.path.relpath(cfg_file, root).replace("\\", "/")] = _sha256_file(cfg_file)

    spec_file = root / "V2_RESEARCH_PROTOCOL_SPEC.md"
    if spec_file.exists():
        file_hashes["V2_RESEARCH_PROTOCOL_SPEC.md"] = _sha256_file(spec_file)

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

    env_versions = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }

    arm_manifest = build_machine_readable_arm_manifest(cfg)
    return {
        "protocol_id": cfg.get("protocol", {}).get("id", "v2_research"),
        "stage": "stage3a_engineering",
        "git_head": git_head,
        "git_status_count": len(git_dirty),
        "file_sha256": file_hashes,
        "manifest_hashes": manifest_files,
        "environment": env_versions,
        "arm_manifest_counts": {
            "tier0_1_comparable_arms": arm_manifest["comparable_cross_corpus_arm_count"],
            "tier2_separate_references": arm_manifest["tier2_target_reference_count"],
        },
    }


def _load_batch_tensors(
    batch_df: pd.DataFrame,
    processor: Any,
    device: str | torch.device,
    waveform_mem_cache: dict[str, np.ndarray] | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    audios: list[np.ndarray] = []
    for rec in batch_df.to_dict("records"):
        cid = str(rec["clip_id"])
        if waveform_mem_cache is not None and cid in waveform_mem_cache:
            audios.append(waveform_mem_cache[cid])
        elif "waveform" in rec and rec["waveform"] is not None:
            wav = np.asarray(rec["waveform"], dtype=np.float32)
            if waveform_mem_cache is not None:
                waveform_mem_cache[cid] = wav
            audios.append(wav)
        else:
            wav = load_cached_waveform(cid, rec["filepath"])
            if waveform_mem_cache is not None:
                waveform_mem_cache[cid] = wav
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
        # Bank inference uses batch size 1 per utterance with zero bank updates/counters mutation
        for rec in clips_df.sort_values("clip_id").to_dict("records"):
            bdf = pd.DataFrame([rec])
            iv, am = _load_batch_tensors(bdf, processor, device, waveform_mem_cache)
            hyp_raw, picked = dmsuta_adapter.predict_bank_inference(iv, am)
            logits = model(input_values=iv, attention_mask=am).logits
            out_lens = get_ctc_output_lengths(model, am, logits.shape[1], logits.shape[0])
            ent, br, mp = compute_ctc_uncertainty(logits, out_lens, blank_id=blank_id)
            row = _build_unlabelled_pred_row(rec, hyp_raw, float(ent[0]), float(br[0]), float(mp[0]))
            row["dmsuta_picked_members"] = ",".join(str(x) for x in picked)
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
    blank_id = int(cfg["model"].get("blank_id", 0))
    eval_bs = int(eval_bs_override or cfg["profiles"]["full_gpu"]["eval_batch_size"])

    if model_and_processor is None:
        model, processor = load_wav2vec2_asr(model_id, device=device)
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
                static_model, _ = load_wav2vec2_asr(model_id, device=device)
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


def run_v2_suite(*, allow_stage3b_execution: bool = False, config_path: str | Path | None = None) -> dict[str, Any]:
    """Full Stage 3B runner entrypoint (strictly locked behind allow_stage3b_execution until Stage 3B approval)."""
    if not allow_stage3b_execution:
        raise PermissionError(
            "Stage 3B GPU execution is NOT authorized in Stage 3A. Review STAGE3A_ENGINEERING_REPORT.md first."
        )
    cfg = load_v2_config(config_path)
    out_dir = PROJECT_ROOT / str(cfg["protocol"]["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    repro = collect_reproducibility_manifest(cfg, config_path=config_path or DEFAULT_V2_CONFIG_PATH)
    with open(out_dir / "reproducibility_manifest.json", "w", encoding="utf-8") as f:
        json.dump(repro, f, indent=2)
    return {"status": "stage3b_unlocked_ready", "results_dir": str(out_dir), "reproducibility_manifest": repro}
