"""Unified experiment runner for Static, Ungated SUTA, UA-SUTA, and UA-DSG-CTTA."""

from __future__ import annotations

import gc
import json
import os
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from .data import (
    RESULTS_DIR,
    TARGET_SR,
    build_acoustic_stress_stream,
    build_edacc_partitions,
    build_unlabelled_stream_manifest,
    load_cached_waveform,
    load_dialects_supplementary_df,
    load_experiment_config,
    load_westbrook_supplementary_df,
    verify_partition_disjointness,
)
from .dsg import DsgConfig, evaluate_dsg_gate
from .metrics import (
    compute_ctc_uncertainty,
    compute_disparity,
    compute_word_edit_counts,
    normalize_text,
    pooled_wer_from_counts,
    summarize_paired_contrast,
)
from .models import (
    compute_parameter_drift,
    freeze_except_layernorm,
    get_ctc_output_lengths,
    get_default_device,
    load_wav2vec2_asr,
    restore_trainable_state,
    snapshot_trainable_state,
    validate_blank_id,
    verify_static_anchor_immutable,
)
from .suta import SutaConfig, suta_adapt_joint_step


def _suta_cfg_from_dict(d: dict[str, Any]) -> SutaConfig:
    return SutaConfig(
        lr=float(d["lr"]),
        weight_decay=float(d.get("weight_decay", 0.0)),
        mcc_weight=float(d["mcc_weight"]),
        temperature=float(d["temperature"]),
        grad_clip_norm=float(d["grad_clip_norm"]),
        blank_id=int(d.get("blank_id", 0)),
        tau_blank=float(d.get("tau_blank", 0.85)),
        max_frame_entropy=float(d.get("max_frame_entropy", 0.0)),
        max_blank_ratio_guard=float(d.get("max_blank_ratio_guard", 0.96)),
        steps_per_batch=int(d.get("steps_per_batch", 1)),
        anchor_weight=float(d.get("anchor_weight", 0.0)),
        kl_weight=float(d.get("kl_weight", 0.0)),
        live_kl_weight=float(d.get("live_kl_weight", 0.0)),
        tau_low=float(d.get("tau_low", 0.0)),
        tau_high=float(d.get("tau_high", 10.0)),
        tau_kl=float(d.get("tau_kl", 0.0)),
        max_utt_blank_guard=float(d.get("max_utt_blank_guard", 0.94)),
        max_layernorm_layer=d.get("max_layernorm_layer"),
        lr_schedule=str(d.get("lr_schedule", "constant")),
        lr_decay_power=float(d.get("lr_decay_power", 0.0)),
        rollback_lr_backoff=float(d.get("rollback_lr_backoff", 0.5)),
        min_lr=float(d.get("min_lr", 1e-5)),
    )


def _dsg_cfg_from_dict(d: dict[str, Any], n_bootstrap: int) -> DsgConfig:
    return DsgConfig(
        alpha=float(d.get("alpha", 0.05)),
        n_bootstrap=int(n_bootstrap),
        seed=int(d.get("seed", 42)),
        cluster_unit=str(d.get("cluster_unit", "auto")),
        include_speaker_sensitivity=bool(d.get("include_speaker_sensitivity", True)),
        margin_vs_static=float(d.get("margin_vs_static", 0.015)),
        margin_vs_live=float(d.get("margin_vs_live", 0.015)),
        margin_stratum_reg=float(d.get("margin_stratum_reg", 0.035)),
        margin_stratum_point=float(d.get("margin_stratum_point", 0.006)),
        margin_worst_point=float(d.get("margin_worst_point", 0.006)),
        margin_best_point=float(d.get("margin_best_point", 0.005)),
        margin_disparity=float(d.get("margin_disparity", 0.035)),
    )


def build_canonical_batches(df: pd.DataFrame, batch_size: int) -> list[pd.DataFrame]:
    """Deterministic batch partitioning identical across all experiment arms."""
    if len(df) == 0:
        return []
    df_sorted = df.sort_values(["duration_s", "clip_id"], ascending=[False, True]).reset_index(drop=True)
    return [df_sorted.iloc[i : i + batch_size] for i in range(0, len(df_sorted), batch_size)]


def _get_peak_memory_mb(device: str) -> dict[str, float]:
    out: dict[str, float] = {}
    if device == "cuda" and torch.cuda.is_available():
        out["cuda_max_allocated_mb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
    try:
        import psutil
        rss = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
        out["process_rss_mb"] = round(rss, 2)
    except Exception:
        _, peak = tracemalloc.get_traced_memory() if tracemalloc.is_tracing() else (0, 0)
        out["python_traced_peak_mb"] = round(peak / (1024 ** 2), 2)
    return out


def evaluate_model_on_clips(
    model: torch.nn.Module,
    processor: Any,
    clips_df: pd.DataFrame,
    include_refs: bool = True,
    batch_size: int = 8,
    blank_id: int = 0,
    waveform_mem_cache: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Run deterministic batched inference on clips_df using identical batch ordering."""
    model.eval()
    device = next(model.parameters()).device
    batches = build_canonical_batches(clips_df, batch_size)
    records: list[dict[str, Any]] = []

    with torch.inference_mode():
        for b_idx, batch_df in enumerate(batches):
            if b_idx % 20 == 0 and device.type == "cuda":
                torch.cuda.empty_cache()

            audios = []
            for _, row in batch_df.iterrows():
                cid = str(row["clip_id"])
                if waveform_mem_cache is not None and cid in waveform_mem_cache:
                    audios.append(waveform_mem_cache[cid])
                else:
                    wav = load_cached_waveform(cid, row["filepath"])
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
            input_values = inputs.input_values.to(device)
            attention_mask = inputs.attention_mask.to(device)
            logits = model(input_values=input_values, attention_mask=attention_mask).logits
            out_lens = get_ctc_output_lengths(model, attention_mask, logits.shape[1], logits.shape[0])
            entropies, blank_ratios, max_probs = compute_ctc_uncertainty(logits, out_lens, blank_id=blank_id)
            pred_ids = torch.argmax(logits, dim=-1)
            texts = processor.batch_decode(pred_ids.cpu())
            del input_values, attention_mask, logits, out_lens, pred_ids, inputs, audios

            for i in range(len(batch_df)):
                row = batch_df.iloc[i]
                cid = str(row["clip_id"])
                hyp = normalize_text(texts[i])
                rec: dict[str, Any] = {
                    "clip_id": cid,
                    "stratum": str(row["stratum"]),
                    "split": str(row["split"]),
                    "window": int(row["window"]),
                    "duration_s": float(row["duration_s"]),
                    "corpus_src": str(row.get("corpus_src", "")),
                    "hyp": hyp,
                    "mean_entropy": float(entropies[i]),
                    "blank_ratio": float(blank_ratios[i]),
                    "mean_max_prob": float(max_probs[i]),
                }
                if "speaker_id" in row:
                    rec["speaker_id"] = str(row["speaker_id"])
                if "conv_id" in row and pd.notna(row["conv_id"]):
                    rec["conv_id"] = str(row["conv_id"])
                if "conversation_id" in row and pd.notna(row["conversation_id"]):
                    rec["conversation_id"] = str(row["conversation_id"])
                if (
                    str(row.get("split", "")).lower() in ("canary_sentinel", "test_heldout")
                    and str(row.get("corpus_src", "")).lower() == "edacc"
                    and not (rec.get("conv_id") or rec.get("conversation_id"))
                ):
                    raise ValueError(f"EDACC evaluation record missing conv_id for clip_id={cid}")
                if "accent" in row:
                    rec["accent"] = str(row["accent"])
                if include_refs and "real_ref" in row and pd.notna(row["real_ref"]):
                    ref = str(row["real_ref"])
                    s, d, ins, h, n_ref = compute_word_edit_counts(ref, hyp)
                    rec.update({
                        "ref": ref,
                        "subs": s,
                        "dels": d,
                        "ins": ins,
                        "hits": h,
                        "ref_words": n_ref,
                    })
                records.append(rec)

    return pd.DataFrame(records).sort_values("clip_id").reset_index(drop=True)


def summarize_eval_df(df: pd.DataFrame) -> dict[str, Any]:
    """Compute overall WER, per-stratum WER, worst/best group, disparity, and CTC stats."""
    overall_wer = pooled_wer_from_counts(df["subs"], df["dels"], df["ins"], df["ref_words"])
    stratum_wers: dict[str, float] = {}
    stratum_speakers: dict[str, int] = {}
    stratum_conversations: dict[str, int] = {}
    stratum_clips: dict[str, int] = {}
    conv_col = "conv_id" if "conv_id" in df.columns else ("conversation_id" if "conversation_id" in df.columns else None)
    for g, gdf in df.groupby("stratum"):
        sg = str(g)
        stratum_wers[sg] = float(pooled_wer_from_counts(gdf["subs"], gdf["dels"], gdf["ins"], gdf["ref_words"]))
        stratum_clips[sg] = int(len(gdf))
        stratum_speakers[sg] = int(gdf["speaker_id"].nunique()) if "speaker_id" in gdf else 0
        stratum_conversations[sg] = int(gdf[conv_col].nunique()) if conv_col is not None else 0

    disp, worst_g, best_g = compute_disparity(stratum_wers)
    return {
        "overall_wer": float(overall_wer),
        "disparity": float(disp),
        "worst_stratum": worst_g,
        "worst_group_wer": float(stratum_wers[worst_g]) if worst_g else float("nan"),
        "best_stratum": best_g,
        "best_group_wer": float(stratum_wers[best_g]) if best_g else float("nan"),
        "stratum_wers": {k: float(v) for k, v in sorted(stratum_wers.items())},
        "stratum_conversation_counts": stratum_conversations,
        "stratum_speaker_counts": stratum_speakers,
        "stratum_clip_counts": stratum_clips,
        "mean_entropy": float(df["mean_entropy"].mean()),
        "mean_blank_ratio": float(df["blank_ratio"].mean()),
        "mean_max_prob": float(df["mean_max_prob"].mean()),
    }


def _adapt_model_on_window(
    model: torch.nn.Module,
    processor: Any,
    optimizer: torch.optim.Optimizer,
    window_df: pd.DataFrame,
    suta_cfg: SutaConfig,
    batch_size: int = 4,
    static_model: torch.nn.Module | None = None,
    static_weights: dict[str, torch.Tensor] | None = None,
    live_model: torch.nn.Module | None = None,
    scored_pre_df: pd.DataFrame | None = None,
    waveform_mem_cache: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run one adaptation window with explicit selection thresholds and joint KL/anchor step."""
    device = next(model.parameters()).device

    use_selection = (
        (suta_cfg.tau_low > 0.0)
        or (suta_cfg.tau_high < 10.0)
        or (suta_cfg.kl_weight > 0.0)
        or (suta_cfg.live_kl_weight > 0.0)
    )

    if use_selection and scored_pre_df is not None:
        scored_df = window_df.merge(
            scored_pre_df[["clip_id", "mean_entropy", "blank_ratio"]].rename(
                columns={"mean_entropy": "s_ent", "blank_ratio": "s_blank"}
            ),
            on="clip_id",
            how="left",
        )
        # Explicit configured thresholds only (never silently overridden by quantiles)
        adapt_df = scored_df[
            (scored_df["s_ent"] >= suta_cfg.tau_low)
            & (scored_df["s_ent"] <= suta_cfg.tau_high)
            & (scored_df["s_blank"] <= suta_cfg.max_utt_blank_guard)
        ].copy()
        kl_df = scored_df[
            (scored_df["s_ent"] < suta_cfg.tau_kl)
            & (scored_df["s_blank"] <= suta_cfg.max_utt_blank_guard)
        ].copy()
        selection_policy = (
            f"explicit_fixed(tau_low={suta_cfg.tau_low}, tau_high={suta_cfg.tau_high}, "
            f"tau_kl={suta_cfg.tau_kl}, max_utt_blank={suta_cfg.max_utt_blank_guard})"
        )
    else:
        adapt_df = window_df.copy()
        kl_df = window_df.iloc[0:0].copy()
        selection_policy = "all_stream_clips"

    adapt_batches = build_canonical_batches(adapt_df, batch_size)
    kl_batches = (
        build_canonical_batches(kl_df, batch_size)
        if ((suta_cfg.kl_weight > 0.0 or suta_cfg.live_kl_weight > 0.0) and len(kl_df) > 0)
        else []
    )

    def _load_batch_tensors(bdf: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        audios = []
        for _, r in bdf.iterrows():
            cid = str(r["clip_id"])
            if waveform_mem_cache is not None and cid in waveform_mem_cache:
                audios.append(waveform_mem_cache[cid])
            else:
                wav = load_cached_waveform(cid, r["filepath"])
                if waveform_mem_cache is not None:
                    waveform_mem_cache[cid] = wav
                audios.append(wav)
        inp = processor(audios, sampling_rate=TARGET_SR, return_tensors="pt", padding=True, return_attention_mask=True)
        return inp.input_values.to(device), inp.attention_mask.to(device)

    ent_losses, mcc_losses, kl_losses, anchor_losses, blank_ratios = [], [], [], [], []
    valid_frames_sum = blank_frames_sum = conf_blank_excl_sum = high_ent_excl_sum = selected_frames_sum = 0
    skipped_batches = 0
    kl_batches_consumed: set[int] = set()
    kl_steps_applied = 0
    n_a = len(adapt_batches)
    n_k = len(kl_batches)

    # Ensure every single KL batch is consumed AND every adaptation batch gets KL protection
    n_steps = max(n_a, n_k) if n_k > 0 else n_a
    model.eval()

    for step_idx in range(n_steps):
        if step_idx % 20 == 0:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        a_idx = step_idx % n_a if n_a > 0 else None
        k_idx = step_idx % n_k if n_k > 0 else None
        if a_idx is None:
            break

        iv, am = _load_batch_tensors(adapt_batches[a_idx])
        kiv = kam = None
        if k_idx is not None:
            kiv, kam = _load_batch_tensors(kl_batches[k_idx])
            kl_batches_consumed.add(k_idx)
            kl_steps_applied += 1

        info = suta_adapt_joint_step(
            model=model,
            optimizer=optimizer,
            input_values=iv,
            attention_mask=am,
            cfg=suta_cfg,
            static_model=static_model,
            static_weights=static_weights,
            kl_input_values=kiv,
            kl_attention_mask=kam,
            live_model=live_model,
        )
        del iv, am, kiv, kam

        valid_frames_sum += int(info.get("n_valid_frames", 0))
        blank_frames_sum += int(info.get("n_blank_pred_frames", 0))
        conf_blank_excl_sum += int(info.get("n_conf_blank_excluded", 0))
        high_ent_excl_sum += int(info.get("n_high_ent_excluded", 0))
        selected_frames_sum += int(info.get("n_selected_phonetic_frames", 0))

        if info.get("skipped", False):
            skipped_batches += 1
        else:
            ent_losses.append(float(info["ent_loss"]))
            mcc_losses.append(float(info["mcc_loss"]))
            kl_losses.append(float(info.get("kl_loss", 0.0)))
            anchor_losses.append(float(info.get("anchor_loss", 0.0)))
            blank_ratios.append(float(info["blank_ratio"]))

    return {
        "selection_policy": selection_policy,
        "effective_tau_low": float(suta_cfg.tau_low),
        "effective_tau_high": float(suta_cfg.tau_high),
        "effective_tau_kl": float(suta_cfg.tau_kl),
        "adapted_clips": int(len(adapt_df)),
        "kl_preserved_clips": int(len(kl_df)),
        "filtered_out_clips": int(len(window_df) - len(adapt_df)),
        "adapt_batches_processed": int(n_steps),
        "kl_batches_total": int(n_k),
        "kl_batches_unique_consumed": int(len(kl_batches_consumed)),
        "kl_steps_applied": int(kl_steps_applied),
        "skipped_batches": int(skipped_batches),
        "mean_ent_loss": float(np.mean(ent_losses)) if ent_losses else 0.0,
        "mean_mcc_loss": float(np.mean(mcc_losses)) if mcc_losses else 0.0,
        "mean_kl_loss": float(np.mean(kl_losses)) if kl_losses else 0.0,
        "mean_anchor_loss": float(np.mean(anchor_losses)) if anchor_losses else 0.0,
        "mean_adapt_blank_ratio": float(np.mean(blank_ratios)) if blank_ratios else 0.0,
        "n_valid_frames": valid_frames_sum,
        "n_blank_pred_frames": blank_frames_sum,
        "n_conf_blank_excluded": conf_blank_excl_sum,
        "n_high_ent_excluded": high_ent_excl_sum,
        "n_selected_phonetic_frames": selected_frames_sum,
    }


def _effective_lr(suta_cfg: SutaConfig, current_lr: float, window_idx: int) -> float:
    if suta_cfg.lr_schedule == "window_decay" and suta_cfg.lr_decay_power > 0.0:
        return max(suta_cfg.min_lr, suta_cfg.lr / (float(window_idx) ** suta_cfg.lr_decay_power))
    return max(suta_cfg.min_lr, current_lr)


def run_static_arm(
    model_id: str,
    sentinel_df: pd.DataFrame,
    test_df: pd.DataFrame,
    stream_df: pd.DataFrame,
    eval_bs: int,
    blank_id: int,
    run_dir: Path,
    waveform_mem_cache: dict[str, np.ndarray],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate frozen Static Wav2Vec2-Base-960h with window-identical batch ordering."""
    t0 = time.time()
    device = get_default_device()
    model, processor = load_wav2vec2_asr(model_id, device=device)
    validate_blank_id(model, processor, blank_id)

    sent_res = evaluate_model_on_clips(model, processor, sentinel_df, True, eval_bs, blank_id, waveform_mem_cache)
    test_res = evaluate_model_on_clips(model, processor, test_df, True, eval_bs, blank_id, waveform_mem_cache)

    # CRITICAL: Evaluate stream window-by-window with identical batching as continual arms
    stream_parts = []
    for w in sorted(stream_df["window"].unique().tolist()):
        w_df = stream_df[stream_df["window"] == w]
        stream_parts.append(evaluate_model_on_clips(model, processor, w_df, False, eval_bs, blank_id, waveform_mem_cache))
    stream_res = pd.concat(stream_parts, ignore_index=True)

    sent_res.to_csv(run_dir / "static_sentinel.csv", index=False)
    test_res.to_csv(run_dir / "static_test.csv", index=False)
    stream_res.to_csv(run_dir / "static_stream.csv", index=False)

    summary = {
        "arm": "Static",
        "device": device,
        "trainable_params": 0,
        "sentinel_metrics": summarize_eval_df(sent_res),
        "test_metrics": summarize_eval_df(test_res),
        "stream_metrics": {
            "n_clips": int(len(stream_res)),
            "mean_entropy": float(stream_res["mean_entropy"].mean()),
            "mean_blank_ratio": float(stream_res["blank_ratio"].mean()),
        },
        "peak_memory": _get_peak_memory_mb(device),
        "runtime_s": round(time.time() - t0, 2),
    }
    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary, sent_res, test_res, stream_res


def run_adaptive_arm(
    arm_key: str,
    arm_label: str,
    model_id: str,
    suta_cfg: SutaConfig,
    dsg_cfg: DsgConfig | None,
    use_dsg_gate: bool,
    sentinel_df: pd.DataFrame,
    test_df: pd.DataFrame,
    stream_df: pd.DataFrame,
    static_sentinel_df: pd.DataFrame,
    static_test_df: pd.DataFrame,
    eval_bs: int,
    adapt_bs: int,
    eval_test_every_window: bool,
    run_dir: Path,
    waveform_mem_cache: dict[str, np.ndarray],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Run one continual adaptation arm (Ungated SUTA, UA-SUTA, or UA-DSG-CTTA)."""
    t0 = time.time()
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True

    device = get_default_device()
    model, processor = load_wav2vec2_asr(model_id, device=device)
    validate_blank_id(model, processor, suta_cfg.blank_id)

    trainable_names = freeze_except_layernorm(model, max_layer=suta_cfg.max_layernorm_layer)
    static_snap = snapshot_trainable_state(model, trainable_names)

    # Immutable frozen Static teacher model (NEVER overwritten with live weights)
    static_model = None
    static_teacher_snap = None
    if suta_cfg.kl_weight > 0.0:
        static_model, _ = load_wav2vec2_asr(model_id, device=device)
        for p in static_model.parameters():
            p.requires_grad = False
        static_model.eval()
        static_teacher_snap = snapshot_trainable_state(static_model, trainable_names)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=suta_cfg.lr,
        weight_decay=suta_cfg.weight_decay,
    )

    live_sentinel_df = static_sentinel_df.copy()
    windows = sorted(stream_df["window"].unique().tolist())
    current_lr = suta_cfg.lr
    accepted_count = 0

    stream_records: list[pd.DataFrame] = []
    sentinel_records: list[pd.DataFrame] = []
    test_records: list[pd.DataFrame] = []
    window_logs: list[dict[str, Any]] = []

    for w in windows:
        w_t0 = time.time()
        w_df = stream_df[stream_df["window"] == w]

        # 1. Prequential transcription BEFORE adaptation
        pre_res = evaluate_model_on_clips(
            model, processor, w_df, False, eval_bs, suta_cfg.blank_id, waveform_mem_cache
        )
        stream_records.append(pre_res)

        # 2. Snapshot live model + optimizer state for transactional rollback
        live_snap = snapshot_trainable_state(model, trainable_names, optimizer=optimizer)
        eff_lr = _effective_lr(suta_cfg, current_lr, int(w))
        for pg in optimizer.param_groups:
            pg["lr"] = eff_lr

        # Verify immutable static anchor before adaptation
        if static_model is not None and static_teacher_snap is not None:
            verify_static_anchor_immutable(static_model, static_teacher_snap)

        # 3. Adapt candidate model using static anchor theta_0 (never live weights)
        adapt_info = _adapt_model_on_window(
            model=model,
            processor=processor,
            optimizer=optimizer,
            window_df=w_df,
            suta_cfg=suta_cfg,
            batch_size=adapt_bs,
            static_model=static_model,
            static_weights=static_snap["weights"],
            scored_pre_df=pre_res,
            waveform_mem_cache=waveform_mem_cache,
        )

        # Verify immutable static anchor after adaptation
        if static_model is not None and static_teacher_snap is not None:
            verify_static_anchor_immutable(static_model, static_teacher_snap)

        # 4. Canary Sentinel evaluation (needed at every window when DSG gating or full tracking; final window otherwise)
        cand_sentinel_df: pd.DataFrame | None = None
        gate_res: dict[str, Any] | None = None
        if use_dsg_gate and dsg_cfg is not None:
            cand_sentinel_df = evaluate_model_on_clips(
                model, processor, sentinel_df, True, eval_bs, suta_cfg.blank_id, waveform_mem_cache
            )
            gate_res = evaluate_dsg_gate(static_sentinel_df, live_sentinel_df, cand_sentinel_df, cfg=dsg_cfg)
            if gate_res["accepted"]:
                accepted_count += 1
                live_sentinel_df = cand_sentinel_df.copy()
                decision = "ACCEPT"
            else:
                restore_trainable_state(model, live_snap, optimizer=optimizer)
                decision = "REJECT (ROLLBACK)"
                if suta_cfg.lr_schedule == "rollback_backoff":
                    current_lr = max(suta_cfg.min_lr, eff_lr * suta_cfg.rollback_lr_backoff)
        else:
            accepted_count += 1
            if eval_test_every_window or int(w) == windows[-1]:
                cand_sentinel_df = evaluate_model_on_clips(
                    model, processor, sentinel_df, True, eval_bs, suta_cfg.blank_id, waveform_mem_cache
                )
                live_sentinel_df = cand_sentinel_df.copy()
            decision = "UNGATED_ACCEPT"

        sent_summary: dict[str, Any] | None = None
        if use_dsg_gate or cand_sentinel_df is not None:
            live_sent_copy = live_sentinel_df.copy()
            live_sent_copy["after_window"] = int(w)
            sentinel_records.append(live_sent_copy)
            sent_summary = summarize_eval_df(live_sentinel_df)

        # 5. Evaluate on Unseen Held-Out Test Set (strictly read-only reporting!)
        test_summary: dict[str, Any] | None = None
        if eval_test_every_window or int(w) == windows[-1]:
            cand_test_df = evaluate_model_on_clips(
                model, processor, test_df, True, eval_bs, suta_cfg.blank_id, waveform_mem_cache
            )
            cand_test_df["after_window"] = int(w)
            test_records.append(cand_test_df)
            test_summary = summarize_eval_df(cand_test_df)

        drift = compute_parameter_drift(model, static_snap)
        w_log: dict[str, Any] = {
            "window": int(w),
            "decision": decision,
            "accepted": decision != "REJECT (ROLLBACK)",
            "effective_lr": float(eff_lr),
            "n_stream_clips": int(len(w_df)),
            "stream_mean_entropy": float(pre_res["mean_entropy"].mean()),
            "stream_mean_blank_ratio": float(pre_res["blank_ratio"].mean()),
            "adapt_info": adapt_info,
            "sentinel_metrics": sent_summary,
            "test_metrics": test_summary,
            "param_drift_l2": float(drift),
            "window_runtime_s": round(time.time() - w_t0, 2),
        }
        if gate_res is not None:
            w_log["gate_evaluation"] = gate_res
        window_logs.append(w_log)
        sent_str = f"{sent_summary['overall_wer']*100:.2f}%" if sent_summary is not None else "deferred"
        print(
            f"    [{arm_label}] W{w}/{len(windows)} {decision} | "
            f"Sentinel WER={sent_str} | "
            f"Drift={drift:.4f} | {w_log['window_runtime_s']:.1f}s",
            flush=True,
        )

    stream_all = pd.concat(stream_records, ignore_index=True)
    sent_all = pd.concat(sentinel_records, ignore_index=True)
    test_all = pd.concat(test_records, ignore_index=True)
    final_test_df = test_records[-1]

    stream_all.to_csv(run_dir / f"{arm_key}_stream.csv", index=False)
    sent_all.to_csv(run_dir / f"{arm_key}_sentinel_history.csv", index=False)
    test_all.to_csv(run_dir / f"{arm_key}_test_history.csv", index=False)

    summary = {
        "arm": arm_label,
        "arm_key": arm_key,
        "device": device,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "accepted_windows": accepted_count,
        "total_windows": len(windows),
        "acceptance_rate": accepted_count / max(1, len(windows)),
        "windows": window_logs,
        "final_sentinel": window_logs[-1]["sentinel_metrics"],
        "final_test": window_logs[-1]["test_metrics"],
        "peak_memory": _get_peak_memory_mb(device),
        "total_runtime_s": round(time.time() - t0, 2),
    }
    del model, processor, static_model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary, stream_all, final_test_df


def compute_multi_seed_aggregate(
    seed_results: list[dict[str, Any]],
    seed_test_frames: list[dict[str, pd.DataFrame]],
    n_bootstrap: int,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute cross-seed descriptive summaries and paired conversation-clustered inference on the shared held-out test set."""
    if not seed_results or len(seed_results) != len(seed_test_frames):
        raise ValueError("seed_results and seed_test_frames must be aligned and non-empty")

    arm_keys = ["static", "ungated_suta", "ua_suta_nogate", "ua_dsg_ctta"]
    per_seed_summary: list[dict[str, Any]] = []
    for sr in seed_results:
        row: dict[str, Any] = {"stream_seed": int(sr["stream_seed"]), "arms": {}}
        for k in arm_keys:
            tm = sr["arms"][k]["test_metrics"] if k == "static" else sr["arms"][k]["final_test"]
            if k == "static":
                acc = None
                drift = 0.0
            else:
                tot_w = sr["arms"][k].get("total_windows", len(sr["arms"][k].get("windows", [])))
                acc = f"{sr['arms'][k]['accepted_windows']}/{tot_w}"
                drift = float(sr["arms"][k]["windows"][-1]["param_drift_l2"])
            row["arms"][k] = {
                "overall_wer": float(tm["overall_wer"]),
                "worst_group_wer": float(tm["worst_group_wer"]),
                "best_group_wer": float(tm["best_group_wer"]),
                "disparity": float(tm["disparity"]),
                "accepted_windows": acc,
                "param_drift_l2": drift,
            }
        per_seed_summary.append(row)

    arm_stats: dict[str, dict[str, float]] = {}
    for k in arm_keys:
        wers = [r["arms"][k]["overall_wer"] for r in per_seed_summary]
        disps = [r["arms"][k]["disparity"] for r in per_seed_summary]
        worsts = [r["arms"][k]["worst_group_wer"] for r in per_seed_summary]
        bests = [r["arms"][k]["best_group_wer"] for r in per_seed_summary]
        arm_stats[k] = {
            "wer_mean": float(np.mean(wers)),
            "wer_std": float(np.std(wers, ddof=1)) if len(wers) > 1 else 0.0,
            "wer_min": float(np.min(wers)),
            "wer_max": float(np.max(wers)),
            "disparity_mean": float(np.mean(disps)),
            "disparity_std": float(np.std(disps, ddof=1)) if len(disps) > 1 else 0.0,
            "worst_group_mean": float(np.mean(worsts)),
            "best_group_mean": float(np.mean(bests)),
        }

    # Seed-averaged clip errors on the exact same held-out test set (never inflates conversation N)
    ref_template = seed_test_frames[0]["static"].sort_values("clip_id").reset_index(drop=True)
    avg_frames: dict[str, pd.DataFrame] = {}
    for k in arm_keys:
        aligned = [stf[k].sort_values("clip_id").reset_index(drop=True) for stf in seed_test_frames]
        for adf in aligned:
            if not (adf["clip_id"].astype(str).values == ref_template["clip_id"].astype(str).values).all():
                raise AssertionError(f"Cross-seed held-out test clip mismatch in arm={k}")
        err_stack = np.stack(
            [(adf["subs"].to_numpy(dtype=np.float64) + adf["dels"].to_numpy(dtype=np.float64) + adf["ins"].to_numpy(dtype=np.float64)) for adf in aligned],
            axis=0,
        )
        mean_errs = err_stack.mean(axis=0)
        agg_df = ref_template.copy()
        agg_df["subs"] = mean_errs
        agg_df["dels"] = 0.0
        agg_df["ins"] = 0.0
        avg_frames[k] = agg_df

    def _contrast_pack(unit: str) -> dict[str, Any]:
        return {
            "UA_DSG_vs_Static": summarize_paired_contrast(avg_frames["ua_dsg_ctta"], avg_frames["static"], n_bootstrap=n_bootstrap, seed=seed, cluster_unit=unit),
            "UA_DSG_vs_UngatedSUTA": summarize_paired_contrast(avg_frames["ua_dsg_ctta"], avg_frames["ungated_suta"], n_bootstrap=n_bootstrap, seed=seed, cluster_unit=unit),
            "UA_DSG_vs_UA_SUTA_NoGate": summarize_paired_contrast(avg_frames["ua_dsg_ctta"], avg_frames["ua_suta_nogate"], n_bootstrap=n_bootstrap, seed=seed, cluster_unit=unit),
            "UA_SUTA_vs_Static": summarize_paired_contrast(avg_frames["ua_suta_nogate"], avg_frames["static"], n_bootstrap=n_bootstrap, seed=seed, cluster_unit=unit),
            "UngatedSUTA_vs_Static": summarize_paired_contrast(avg_frames["ungated_suta"], avg_frames["static"], n_bootstrap=n_bootstrap, seed=seed, cluster_unit=unit),
        }

    return {
        "n_seeds": len(seed_results),
        "stream_seeds": [int(sr["stream_seed"]) for sr in seed_results],
        "per_seed_summary": per_seed_summary,
        "arm_stats": arm_stats,
        "paired_contrasts_conversation": _contrast_pack("conversation"),
        "paired_contrasts_speaker_sensitivity": _contrast_pack("speaker"),
    }


def verify_t0_pre_adaptation_equivalence(
    static_stream_df: pd.DataFrame,
    arm_streams: dict[str, pd.DataFrame],
) -> dict[str, int]:
    """Verify Window-1 (t=0, before any gradient update) predictions match bit-for-bit across all arms."""
    w1_static = static_stream_df[static_stream_df["window"] == 1].sort_values("clip_id").reset_index(drop=True)
    mismatches: dict[str, int] = {}
    for arm_name, df in arm_streams.items():
        w1_arm = df[df["window"] == 1].sort_values("clip_id").reset_index(drop=True)
        if not (w1_static["clip_id"].values == w1_arm["clip_id"].values).all():
            raise AssertionError(f"W1 clip_id order mismatch for {arm_name}")
        n_diff = int((w1_static["hyp"].fillna("") != w1_arm["hyp"].fillna("")).sum())
        mismatches[arm_name] = n_diff
        if n_diff != 0:
            raise AssertionError(f"t=0 pre-adaptation mismatch in {arm_name}: {n_diff} clips differ from Static!")
    return mismatches


def run_profile_suite(
    profile_name: str = "cpu_pilot",
    config_path: str | Path | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Run all 4 comparable arms, CI contrasts, and optional stress/supplementary suites."""
    cfg = load_experiment_config(config_path)
    prof = cfg["profiles"][profile_name]
    run_id = prof["run_id"]
    run_dir = RESULTS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    summary_json = run_dir / "suite_summary.json"
    if use_cache and summary_json.exists():
        with open(summary_json, "r", encoding="utf-8") as f:
            return json.load(f)

    if not tracemalloc.is_tracing():
        tracemalloc.start()

    model_id = cfg["model"]["model_id"]
    blank_id = int(cfg["model"]["blank_id"])
    eval_bs = int(prof["eval_batch_size"])
    adapt_bs = int(prof["adapt_batch_size"])
    n_bootstrap = int(prof["n_bootstrap"])
    eval_test_every = bool(prof.get("eval_test_every_window", False))
    stream_seeds = list(prof.get("stream_seeds", [42]))

    # 1. Build conversation/speaker-disjoint Canary Sentinel & Unseen Held-Out Test
    sentinel_df, test_df, edacc_inv = build_edacc_partitions(cfg, profile_name, run_dir, use_cache=use_cache)

    suta_base_cfg = _suta_cfg_from_dict(cfg["suta_baseline"])
    ua_suta_cfg = _suta_cfg_from_dict(cfg["ua_suta"])
    dsg_cfg = _dsg_cfg_from_dict(cfg["dsg"], n_bootstrap=n_bootstrap)
    # Use disk .npy cache directly on CPU to keep process RAM low; keep RAM cache on CUDA
    waveform_mem_cache: dict[str, np.ndarray] | None = {} if get_default_device() == "cuda" else None

    seed_results: list[dict[str, Any]] = []
    seed_test_frames: list[dict[str, pd.DataFrame]] = []
    for seed in stream_seeds:
        seed_dir = run_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        stream_df, stream_meta = build_unlabelled_stream_manifest(
            cfg, profile_name, run_dir, stream_seed=int(seed), use_cache=use_cache
        )
        disjoint_checks = verify_partition_disjointness(sentinel_df, test_df, stream_df, cfg)

        print(f"\n=== Running Profile={profile_name} | Seed={seed} | Disjointness={disjoint_checks} ===", flush=True)
        static_sum, static_sent_df, static_test_df, static_stream_df = run_static_arm(
            model_id, sentinel_df, test_df, stream_df, eval_bs, blank_id, seed_dir, waveform_mem_cache
        )
        ungated_sum, ungated_stream_df, ungated_test_df = run_adaptive_arm(
            "ungated_suta", "Ungated SUTA", model_id, suta_base_cfg, None, False,
            sentinel_df, test_df, stream_df, static_sent_df, static_test_df,
            eval_bs, adapt_bs, eval_test_every, seed_dir, waveform_mem_cache,
        )
        uasuta_sum, uasuta_stream_df, uasuta_test_df = run_adaptive_arm(
            "ua_suta_nogate", "UA-SUTA (No Gate)", model_id, ua_suta_cfg, None, False,
            sentinel_df, test_df, stream_df, static_sent_df, static_test_df,
            eval_bs, adapt_bs, eval_test_every, seed_dir, waveform_mem_cache,
        )
        uadsg_sum, uadsg_stream_df, uadsg_test_df = run_adaptive_arm(
            "ua_dsg_ctta", "UA-DSG-CTTA (Full)", model_id, ua_suta_cfg, dsg_cfg, True,
            sentinel_df, test_df, stream_df, static_sent_df, static_test_df,
            eval_bs, adapt_bs, eval_test_every, seed_dir, waveform_mem_cache,
        )

        t0_eq = verify_t0_pre_adaptation_equivalence(
            static_stream_df,
            {
                "Ungated SUTA": ungated_stream_df,
                "UA-SUTA (No Gate)": uasuta_stream_df,
                "UA-DSG-CTTA (Full)": uadsg_stream_df,
            },
        )

        # Primary: conversation-clustered paired CIs strictly on Unseen Held-Out Test Set
        contrasts_conv = {
            "UA_DSG_vs_Static": summarize_paired_contrast(uadsg_test_df, static_test_df, n_bootstrap=n_bootstrap, seed=42, cluster_unit="conversation"),
            "UA_DSG_vs_UngatedSUTA": summarize_paired_contrast(uadsg_test_df, ungated_test_df, n_bootstrap=n_bootstrap, seed=42, cluster_unit="conversation"),
            "UA_DSG_vs_UA_SUTA_NoGate": summarize_paired_contrast(uadsg_test_df, uasuta_test_df, n_bootstrap=n_bootstrap, seed=42, cluster_unit="conversation"),
            "UA_SUTA_vs_Static": summarize_paired_contrast(uasuta_test_df, static_test_df, n_bootstrap=n_bootstrap, seed=42, cluster_unit="conversation"),
            "UngatedSUTA_vs_Static": summarize_paired_contrast(ungated_test_df, static_test_df, n_bootstrap=n_bootstrap, seed=42, cluster_unit="conversation"),
        }
        # Secondary sensitivity analysis: speaker-clustered paired CIs
        contrasts_spk = {
            "UA_DSG_vs_Static": summarize_paired_contrast(uadsg_test_df, static_test_df, n_bootstrap=n_bootstrap, seed=42, cluster_unit="speaker"),
            "UA_DSG_vs_UngatedSUTA": summarize_paired_contrast(uadsg_test_df, ungated_test_df, n_bootstrap=n_bootstrap, seed=42, cluster_unit="speaker"),
            "UA_DSG_vs_UA_SUTA_NoGate": summarize_paired_contrast(uadsg_test_df, uasuta_test_df, n_bootstrap=n_bootstrap, seed=42, cluster_unit="speaker"),
            "UA_SUTA_vs_Static": summarize_paired_contrast(uasuta_test_df, static_test_df, n_bootstrap=n_bootstrap, seed=42, cluster_unit="speaker"),
            "UngatedSUTA_vs_Static": summarize_paired_contrast(ungated_test_df, static_test_df, n_bootstrap=n_bootstrap, seed=42, cluster_unit="speaker"),
        }

        seed_payload = {
            "stream_seed": int(seed),
            "stream_metadata": stream_meta,
            "disjoint_checks": disjoint_checks,
            "t0_pre_adaptation_mismatches": t0_eq,
            "arms": {
                "static": static_sum,
                "ungated_suta": ungated_sum,
                "ua_suta_nogate": uasuta_sum,
                "ua_dsg_ctta": uadsg_sum,
            },
            "heldout_test_contrasts": contrasts_conv,
            "heldout_test_contrasts_speaker_sensitivity": contrasts_spk,
        }
        with open(seed_dir / "seed_results.json", "w", encoding="utf-8") as f:
            json.dump(seed_payload, f, indent=2)
        seed_results.append(seed_payload)
        seed_test_frames.append({
            "static": static_test_df,
            "ungated_suta": ungated_test_df,
            "ua_suta_nogate": uasuta_test_df,
            "ua_dsg_ctta": uadsg_test_df,
        })

    multi_seed_agg = compute_multi_seed_aggregate(seed_results, seed_test_frames, n_bootstrap=n_bootstrap, seed=42)

    # Separate Acoustic Stress Experiment (L2-ARCTIC + corrupted shifts)
    stress_results: dict[str, Any] | None = None
    if prof.get("run_stress_test", False):
        max_phase = 36 if profile_name == "cpu_pilot" else None
        stress_df = build_acoustic_stress_stream(cfg, max_clips_per_phase=max_phase)
        if len(stress_df) > 0:
            stress_dir = run_dir / "acoustic_stress"
            stress_dir.mkdir(parents=True, exist_ok=True)
            base_seed_dir = run_dir / f"seed_{stream_seeds[0]}"
            s_sent = pd.read_csv(base_seed_dir / "static_sentinel.csv")
            s_test = pd.read_csv(base_seed_dir / "static_test.csv")
            st_ungated, _, st_ungated_test = run_adaptive_arm(
                "stress_ungated_suta", "Stress: Ungated SUTA", model_id, suta_base_cfg, None, False,
                sentinel_df, test_df, stress_df, s_sent, s_test,
                eval_bs, adapt_bs, True, stress_dir, waveform_mem_cache,
            )
            st_uasuta, _, st_uasuta_test = run_adaptive_arm(
                "stress_ua_suta", "Stress: UA-SUTA (No Gate)", model_id, ua_suta_cfg, None, False,
                sentinel_df, test_df, stress_df, s_sent, s_test,
                eval_bs, adapt_bs, True, stress_dir, waveform_mem_cache,
            )
            st_uadsg, _, st_uadsg_test = run_adaptive_arm(
                "stress_ua_dsg", "Stress: UA-DSG-CTTA (Full)", model_id, ua_suta_cfg, dsg_cfg, True,
                sentinel_df, test_df, stress_df, s_sent, s_test,
                eval_bs, adapt_bs, True, stress_dir, waveform_mem_cache,
            )
            stress_results = {
                "note": "Separate non-stationary acoustic stress stream (L2-ARCTIC -> moderate noise -> babble -> reverb -> severe noise -> recovery), evaluated on Unseen EDACC Held-Out Test.",
                "n_stress_clips": int(len(stress_df)),
                "arms": {
                    "ungated_suta": st_ungated,
                    "ua_suta_nogate": st_uasuta,
                    "ua_dsg_ctta": st_uadsg,
                },
                "contrasts_vs_static": {
                    "ungated_suta": summarize_paired_contrast(st_ungated_test, s_test, n_bootstrap=n_bootstrap, seed=42, cluster_unit="conversation"),
                    "ua_suta_nogate": summarize_paired_contrast(st_uasuta_test, s_test, n_bootstrap=n_bootstrap, seed=42, cluster_unit="conversation"),
                    "ua_dsg_ctta": summarize_paired_contrast(st_uadsg_test, s_test, n_bootstrap=n_bootstrap, seed=42, cluster_unit="conversation"),
                },
                "contrasts_vs_static_speaker_sensitivity": {
                    "ungated_suta": summarize_paired_contrast(st_ungated_test, s_test, n_bootstrap=n_bootstrap, seed=42, cluster_unit="speaker"),
                    "ua_suta_nogate": summarize_paired_contrast(st_uasuta_test, s_test, n_bootstrap=n_bootstrap, seed=42, cluster_unit="speaker"),
                    "ua_dsg_ctta": summarize_paired_contrast(st_uadsg_test, s_test, n_bootstrap=n_bootstrap, seed=42, cluster_unit="speaker"),
                },
            }

    # Optional Supplementary Cross-Corpus Evaluation (reported strictly by corpus_src)
    supp_westbrook: dict[str, Any] | None = None
    if prof.get("run_westbrook_supp", False):
        wb_df = load_westbrook_supplementary_df(cfg)
        if len(wb_df) > 0:
            device = get_default_device()
            m_st, proc = load_wav2vec2_asr(model_id, device=device)
            wb_res = evaluate_model_on_clips(m_st, proc, wb_df, True, eval_bs, blank_id, waveform_mem_cache)
            supp_westbrook = {
                c: summarize_eval_df(cdf)
                for c, cdf in wb_res.groupby("corpus_src")
            }

    supp_dialects: dict[str, Any] | None = None
    if prof.get("run_dialects_supp", False):
        edial_df = load_dialects_supplementary_df(cfg)
        if len(edial_df) > 0:
            device = get_default_device()
            m_st, proc = load_wav2vec2_asr(model_id, device=device)
            edial_res = evaluate_model_on_clips(m_st, proc, edial_df, True, eval_bs, blank_id, waveform_mem_cache)
            supp_dialects = summarize_eval_df(edial_res)

    suite = {
        "profile": profile_name,
        "run_id": run_id,
        "edacc_inventory": edacc_inv,
        "seed_results": seed_results,
        "multi_seed_aggregate": multi_seed_agg,
        "acoustic_stress": stress_results,
        "supplementary_westbrook_by_corpus": supp_westbrook,
        "supplementary_english_dialects": supp_dialects,
    }
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(suite, f, indent=2)
    return suite
