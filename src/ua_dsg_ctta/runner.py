"""Experiment runners for Teacher References, Static Baseline, Ungated SUTA, and UA-DSG-CTTA."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import ARTIFACTS_DIR, TARGET_SR, load_and_resample_audio, prepare_real_sentinel_panel
from .dsg import DsgConfig, evaluate_dsg_gate
from .metrics import (
    compute_ctc_uncertainty,
    compute_disparity,
    compute_word_edit_counts,
    normalize_text,
    pooled_wer_from_counts,
)
from .models import (
    DEFAULT_ASR_MODEL,
    TEACHER_ASR_MODEL,
    compute_parameter_drift,
    freeze_except_layernorm,
    get_ctc_output_lengths,
    get_default_device,
    load_wav2vec2_asr,
    restore_trainable_state,
    snapshot_trainable_state,
)
from .suta import SutaConfig, suta_adapt_batch


def evaluate_model_on_clips(
    model: torch.nn.Module,
    processor: Any,
    clips_df: pd.DataFrame,
    ref_map: dict[str, str] | None = None,
    batch_size: int = 8,
) -> pd.DataFrame:
    """Run length-sorted batched inference on clips_df and return per-clip metrics."""
    model.eval()
    device = next(model.parameters()).device
    # Sort descending by duration so largest CUDA allocations happen first (avoids allocator fragmentation)
    df_sorted = clips_df.sort_values("duration_s", ascending=False).reset_index(drop=True)
    records: list[dict[str, Any]] = []

    with torch.inference_mode():
        for start in range(0, len(df_sorted), batch_size):
            if start % 200 == 0 and len(df_sorted) >= 200:
                print(f"      [eval] {start}/{len(df_sorted)}...", flush=True)
            if start % 80 == 0:
                __import__("gc").collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            batch_df = df_sorted.iloc[start : start + batch_size]
            audios = [load_and_resample_audio(p, TARGET_SR)[0] for p in batch_df["filepath"]]
            inputs = processor(audios, sampling_rate=TARGET_SR, return_tensors="pt", padding=True, return_attention_mask=True)
            input_values = inputs.input_values.to(device)
            attention_mask = inputs.attention_mask.to(device)
            logits = model(
                input_values=input_values,
                attention_mask=attention_mask,
            ).logits
            out_lens = get_ctc_output_lengths(model, attention_mask, logits.shape[1], logits.shape[0])
            entropies, blank_ratios, max_probs = compute_ctc_uncertainty(logits, out_lens)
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
                    "hyp": hyp,
                    "mean_entropy": float(entropies[i]),
                    "blank_ratio": float(blank_ratios[i]),
                    "mean_max_prob": float(max_probs[i]),
                }
                if ref_map is not None and cid in ref_map:
                    ref = ref_map[cid]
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

    out_df = pd.DataFrame(records).sort_values("clip_id").reset_index(drop=True)
    return out_df


def summarize_sentinel_df(df: pd.DataFrame) -> dict[str, Any]:
    """Compute pooled WER, per-stratum WER, disparity, and uncertainty stats."""
    overall_wer = pooled_wer_from_counts(df["subs"], df["dels"], df["ins"], df["ref_words"])
    stratum_wers = {}
    for g, gdf in df.groupby("stratum"):
        stratum_wers[str(g)] = pooled_wer_from_counts(
            gdf["subs"], gdf["dels"], gdf["ins"], gdf["ref_words"]
        )
    disp, worst_g, best_g = compute_disparity(stratum_wers)
    return {
        "overall_wer": float(overall_wer),
        "disparity": float(disp),
        "worst_stratum": worst_g,
        "best_stratum": best_g,
        "stratum_wers": {k: float(v) for k, v in sorted(stratum_wers.items())},
        "mean_entropy": float(df["mean_entropy"].mean()),
        "mean_blank_ratio": float(df["blank_ratio"].mean()),
        "mean_max_prob": float(df["mean_max_prob"].mean()),
    }


def load_sentinel_real_references(
    manifest_df: pd.DataFrame | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, str]:
    """Load ground-truth human reference transcripts for the real-accent Sentinel Panel."""
    ref_path = artifacts_dir / "sentinel_refs.csv"
    if not ref_path.exists():
        prepare_real_sentinel_panel(artifacts_dir=artifacts_dir)
    ref_df = pd.read_csv(ref_path)
    return dict(zip(ref_df["clip_id"].astype(str), ref_df["real_ref"].fillna("").astype(str)))


def generate_sentinel_silver_references(
    manifest_df: pd.DataFrame,
    artifacts_dir: Path = ARTIFACTS_DIR,
    use_cache: bool = True,
) -> dict[str, str]:
    """Return real ground-truth Sentinel references when available, else teacher references."""
    real_ref_path = artifacts_dir / "sentinel_refs.csv"
    if real_ref_path.exists():
        return load_sentinel_real_references(manifest_df, artifacts_dir=artifacts_dir)

    ref_path = artifacts_dir / "sentinel_silver_refs.csv"
    if use_cache and ref_path.exists():
        ref_df = pd.read_csv(ref_path)
        return dict(zip(ref_df["clip_id"].astype(str), ref_df["silver_ref"].fillna("").astype(str)))

    sentinel_df = manifest_df[manifest_df["split"] == "sentinel"].copy()
    device = get_default_device()
    teacher_model, teacher_proc = load_wav2vec2_asr(TEACHER_ASR_MODEL, device=device, local_files_only=True)
    eval_bs = 8
    eval_df = evaluate_model_on_clips(teacher_model, teacher_proc, sentinel_df, ref_map=None, batch_size=eval_bs)
    out_df = eval_df[["clip_id", "stratum", "duration_s", "hyp"]].rename(columns={"hyp": "silver_ref"})
    out_df.to_csv(ref_path, index=False)
    return dict(zip(out_df["clip_id"].astype(str), out_df["silver_ref"].fillna("").astype(str)))


def run_static_experiment(
    manifest_df: pd.DataFrame,
    ref_map: dict[str, str],
    artifacts_dir: Path = ARTIFACTS_DIR,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Run Static Wav2Vec2-Base-960h baseline on Sentinel (400) + Stream (1,600) clips."""
    sentinel_out = artifacts_dir / "static_sentinel.csv"
    stream_out = artifacts_dir / "static_stream.csv"
    summary_out = artifacts_dir / "static_summary.json"

    if use_cache and sentinel_out.exists() and stream_out.exists() and summary_out.exists():
        with open(summary_out, "r", encoding="utf-8") as f:
            return json.load(f)

    t0 = time.time()
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
    device = get_default_device()
    model, processor = load_wav2vec2_asr(DEFAULT_ASR_MODEL, device=device, local_files_only=True)
    eval_bs = 8

    sentinel_df = manifest_df[manifest_df["split"] == "sentinel"]
    stream_df = manifest_df[manifest_df["split"] == "stream"]

    s_res = evaluate_model_on_clips(model, processor, sentinel_df, ref_map=ref_map, batch_size=eval_bs)
    st_res = evaluate_model_on_clips(model, processor, stream_df, ref_map=None, batch_size=eval_bs)

    s_res.to_csv(sentinel_out, index=False)
    st_res.to_csv(stream_out, index=False)

    summary = {
        "arm": "Static (Wav2Vec2-Base-960h)",
        "sentinel_metrics": summarize_sentinel_df(s_res),
        "stream_metrics": {
            "n_clips": int(len(st_res)),
            "mean_entropy": float(st_res["mean_entropy"].mean()),
            "mean_blank_ratio": float(st_res["blank_ratio"].mean()),
            "mean_max_prob": float(st_res["mean_max_prob"].mean()),
        },
        "runtime_s": round(time.time() - t0, 2),
    }
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def _score_window_static_uncertainty(
    static_model: torch.nn.Module,
    processor: Any,
    window_df: pd.DataFrame,
    batch_size: int = 8,
) -> pd.DataFrame:
    """Score per-clip static CTC entropy and blank ratio in inference_mode."""
    device = next(static_model.parameters()).device
    w_sorted = window_df.sort_values("duration_s", ascending=False).reset_index(drop=True)
    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for start in range(0, len(w_sorted), batch_size):
            if start % 80 == 0 and device.type == "cuda":
                torch.cuda.empty_cache()
            bdf = w_sorted.iloc[start : start + batch_size]
            audios = [load_and_resample_audio(pa, TARGET_SR)[0] for pa in bdf["filepath"]]
            inp = processor(audios, sampling_rate=TARGET_SR, return_tensors="pt", padding=True, return_attention_mask=True)
            iv, am = inp.input_values.to(device), inp.attention_mask.to(device)
            sl = static_model(iv, attention_mask=am).logits
            ol = get_ctc_output_lengths(static_model, am, sl.shape[1], sl.shape[0])
            ent, br, _ = compute_ctc_uncertainty(sl, ol)
            del iv, am, sl, ol, inp, audios
            for i in range(len(bdf)):
                r = bdf.iloc[i].to_dict()
                r["s_ent"] = float(ent[i])
                r["s_blank"] = float(br[i])
                rows.append(r)
    return pd.DataFrame(rows)


def _adapt_model_on_window(
    model: torch.nn.Module,
    processor: Any,
    optimizer: torch.optim.Optimizer,
    window_df: pd.DataFrame,
    suta_cfg: SutaConfig,
    batch_size: int = 4,
    static_weights: dict[str, torch.Tensor] | None = None,
    static_model: torch.nn.Module | None = None,
    scored_pre_df: pd.DataFrame | None = None,
    window_idx: int = 1,
) -> dict[str, Any]:
    """Run SUTA LayerNorm adaptation across one unlabelled window."""
    import gc
    device = next(model.parameters()).device

    if (suta_cfg.tau_low > 0.0 or suta_cfg.kl_weight > 0.0) and static_model is not None:
        if scored_pre_df is not None:
            scored_df = window_df.merge(
                scored_pre_df[["clip_id", "mean_entropy", "blank_ratio"]].rename(
                    columns={"mean_entropy": "s_ent", "blank_ratio": "s_blank"}
                ),
                on="clip_id",
                how="left",
            )
        else:
            scored_df = _score_window_static_uncertainty(static_model, processor, window_df, batch_size=8)

        ent_q35 = float(scored_df["s_ent"].quantile(0.35))
        ent_q25 = float(scored_df["s_ent"].quantile(0.25))
        eff_tau_low = min(suta_cfg.tau_low, ent_q35)
        eff_tau_kl = max(suta_cfg.tau_kl, ent_q25) if window_idx == 1 else ent_q25

        adapt_df = scored_df[
            (scored_df["s_ent"] >= eff_tau_low)
            & (scored_df["s_ent"] <= suta_cfg.tau_high)
            & (scored_df["s_blank"] <= suta_cfg.max_utt_blank_guard)
        ].sort_values("duration_s").reset_index(drop=True)
        kl_df = scored_df[scored_df["s_ent"] < eff_tau_kl].sort_values("duration_s").reset_index(drop=True)

        ent_losses, mcc_losses, blank_ratios = [], [], []
        n_a = (len(adapt_df) + batch_size - 1) // batch_size
        n_k = (len(kl_df) + batch_size - 1) // batch_size if (suta_cfg.kl_weight > 0.0 and len(kl_df) > 0) else 0
        rng = np.random.default_rng(42 + int(window_idx))
        a_order = rng.permutation(n_a)
        k_order = rng.permutation(n_k) if n_k > 0 else np.array([], dtype=int)
        kl_ptr = 0
        skipped_batches = 0
        model.eval()

        for step_idx, b_idx in enumerate(a_order):
            if step_idx % 20 == 0:
                print(f"      [adapt] {step_idx * batch_size}/{len(adapt_df)} active clips...", flush=True)
                gc.collect()
                if device == "cuda" or (hasattr(device, "type") and device.type == "cuda"):
                    torch.cuda.empty_cache()

            bdf = adapt_df.iloc[b_idx * batch_size : (b_idx + 1) * batch_size]
            audios = [load_and_resample_audio(pa, TARGET_SR)[0] for pa in bdf["filepath"]]
            inp = processor(audios, sampling_rate=TARGET_SR, return_tensors="pt", padding=True, return_attention_mask=True)
            iv, am = inp.input_values.to(device), inp.attention_mask.to(device)
            info = suta_adapt_batch(model, optimizer, iv, am, suta_cfg, static_weights=static_weights)
            del iv, am, inp, audios

            if info.get("skipped", False):
                skipped_batches += 1
            else:
                ent_losses.append(float(info["ent_loss"]))
                mcc_losses.append(float(info["mcc_loss"]))
                blank_ratios.append(float(info["blank_ratio"]))

            if n_k > 0 and (step_idx % max(1, n_a // n_k) == 0) and kl_ptr < n_k:
                kb_idx = k_order[kl_ptr]
                kbdf = kl_df.iloc[kb_idx * batch_size : (kb_idx + 1) * batch_size]
                kl_ptr += 1
                kaudios = [load_and_resample_audio(pa, TARGET_SR)[0] for pa in kbdf["filepath"]]
                kinp = processor(kaudios, sampling_rate=TARGET_SR, return_tensors="pt", padding=True, return_attention_mask=True)
                kiv, kam = kinp.input_values.to(device), kinp.attention_mask.to(device)
                with torch.no_grad():
                    sl = static_model(kiv, attention_mask=kam).logits
                    kol = get_ctc_output_lengths(static_model, kam, sl.shape[1], sl.shape[0])
                    sp = F.softmax(sl, dim=-1)
                    slp = F.log_softmax(sl, dim=-1)
                    fidx = torch.arange(sl.shape[1], device=device).unsqueeze(0)
                    vmk = fidx < kol.unsqueeze(1)
                optimizer.zero_grad(set_to_none=True)
                klogits = model(kiv, attention_mask=kam).logits
                kl_l = (sp[vmk] * (slp[vmk] - F.log_softmax(klogits, dim=-1)[vmk])).sum(dim=-1).mean()
                if torch.isfinite(kl_l):
                    (suta_cfg.kl_weight * kl_l).backward()
                    torch.nn.utils.clip_grad_norm_(
                        [pr for pr in model.parameters() if pr.requires_grad],
                        max_norm=suta_cfg.grad_clip_norm,
                    )
                    optimizer.step()
                del kiv, kam, sl, klogits, kl_l, kinp, kaudios

        return {
            "total_batches": n_a,
            "skipped_batches": skipped_batches,
            "adapted_clips": int(len(adapt_df)),
            "kl_preserved_clips": int(len(kl_df)),
            "filtered_out_clips": int(len(scored_df) - len(adapt_df)),
            "mean_ent_loss": float(np.mean(ent_losses)) if ent_losses else 0.0,
            "mean_mcc_loss": float(np.mean(mcc_losses)) if mcc_losses else 0.0,
            "mean_adapt_blank_ratio": float(np.mean(blank_ratios)) if blank_ratios else 0.0,
        }

    df_sorted = window_df.sort_values("duration_s").reset_index(drop=True)
    ent_losses, mcc_losses, blank_ratios = [], [], []
    skipped_batches = 0
    total_batches = 0

    for start in range(0, len(df_sorted), batch_size):
        if start % 80 == 0:
            print(f"      [adapt] {start}/{len(df_sorted)}...", flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        batch_df = df_sorted.iloc[start : start + batch_size]
        audios = [load_and_resample_audio(p, TARGET_SR)[0] for p in batch_df["filepath"]]
        inputs = processor(audios, sampling_rate=TARGET_SR, return_tensors="pt", padding=True, return_attention_mask=True)
        in_vals = inputs.input_values.to(device)
        attn_mask = inputs.attention_mask.to(device)
        info = suta_adapt_batch(
            model,
            optimizer,
            in_vals,
            attn_mask,
            suta_cfg,
            static_weights=static_weights,
        )
        del in_vals, attn_mask, inputs, audios
        total_batches += 1
        if info.get("skipped", False):
            skipped_batches += 1
        else:
            ent_losses.append(float(info["ent_loss"]))
            mcc_losses.append(float(info["mcc_loss"]))
            blank_ratios.append(float(info["blank_ratio"]))

    return {
        "total_batches": total_batches,
        "skipped_batches": skipped_batches,
        "mean_ent_loss": float(np.mean(ent_losses)) if ent_losses else 0.0,
        "mean_mcc_loss": float(np.mean(mcc_losses)) if mcc_losses else 0.0,
        "mean_adapt_blank_ratio": float(np.mean(blank_ratios)) if blank_ratios else 0.0,
    }


def run_suta_experiment(
    manifest_df: pd.DataFrame,
    ref_map: dict[str, str],
    suta_cfg: SutaConfig | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Run Ungated SUTA (CTTA) across K=4 stream windows."""
    if suta_cfg is None:
        suta_cfg = SutaConfig()

    stream_out = artifacts_dir / "suta_stream.csv"
    sentinel_hist_out = artifacts_dir / "suta_sentinel_history.csv"
    summary_out = artifacts_dir / "suta_windows.json"

    if use_cache and stream_out.exists() and sentinel_hist_out.exists() and summary_out.exists():
        with open(summary_out, "r", encoding="utf-8") as f:
            return json.load(f)

    t0 = time.time()
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
    device = get_default_device()
    model, processor = load_wav2vec2_asr(DEFAULT_ASR_MODEL, device=device, local_files_only=True)
    eval_bs = 8
    trainable_names = freeze_except_layernorm(model)
    static_snap = snapshot_trainable_state(model, trainable_names)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=suta_cfg.lr,
        weight_decay=suta_cfg.weight_decay,
    )

    sentinel_df = manifest_df[manifest_df["split"] == "sentinel"]
    stream_df = manifest_df[manifest_df["split"] == "stream"]
    windows = sorted(stream_df["window"].unique().tolist())

    stream_records = []
    sentinel_records = []
    window_logs = []

    for w in windows:
        w_t0 = time.time()
        w_df = stream_df[stream_df["window"] == w]

        # 1. Prequential transcription before adaptation
        pre_res = evaluate_model_on_clips(model, processor, w_df, ref_map=None, batch_size=eval_bs)
        stream_records.append(pre_res)

        # 2. Ungated SUTA adaptation on unlabelled window
        adapt_info = _adapt_model_on_window(model, processor, optimizer, w_df, suta_cfg, batch_size=4)

        # 3. Evaluate updated model on Sentinel Panel
        sent_res = evaluate_model_on_clips(model, processor, sentinel_df, ref_map=ref_map, batch_size=eval_bs)
        sent_res["after_window"] = int(w)
        sentinel_records.append(sent_res)

        drift = compute_parameter_drift(model, static_snap)
        sent_summary = summarize_sentinel_df(sent_res)
        window_logs.append({
            "window": int(w),
            "n_stream_clips": int(len(w_df)),
            "stream_mean_entropy": float(pre_res["mean_entropy"].mean()),
            "stream_mean_blank_ratio": float(pre_res["blank_ratio"].mean()),
            "adapt_info": adapt_info,
            "sentinel_metrics": sent_summary,
            "param_drift_l2": float(drift),
            "window_runtime_s": round(time.time() - w_t0, 2),
        })

    pd.concat(stream_records, ignore_index=True).to_csv(stream_out, index=False)
    pd.concat(sentinel_records, ignore_index=True).to_csv(sentinel_hist_out, index=False)

    result = {
        "arm": "Ungated SUTA (CTTA)",
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "windows": window_logs,
        "final_sentinel": window_logs[-1]["sentinel_metrics"],
        "total_runtime_s": round(time.time() - t0, 2),
    }
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def run_ua_dsg_experiment(
    manifest_df: pd.DataFrame,
    ref_map: dict[str, str],
    suta_cfg: SutaConfig | None = None,
    dsg_cfg: DsgConfig | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Run Our Approach: UA-DSG-CTTA across K=4 stream windows with transactional rollback."""
    if suta_cfg is None:
        suta_cfg = SutaConfig()
    if dsg_cfg is None:
        dsg_cfg = DsgConfig()

    stream_out = artifacts_dir / "ua_dsg_stream.csv"
    sentinel_hist_out = artifacts_dir / "ua_dsg_sentinel_history.csv"
    gate_log_out = artifacts_dir / "ua_dsg_gate_log.json"

    if use_cache and stream_out.exists() and sentinel_hist_out.exists() and gate_log_out.exists():
        with open(gate_log_out, "r", encoding="utf-8") as f:
            return json.load(f)

    t0 = time.time()
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
    device = get_default_device()
    static_sentinel_path = artifacts_dir / "static_sentinel.csv"
    if not static_sentinel_path.exists():
        raise RuntimeError("Run Static baseline first so static_sentinel.csv exists.")
    static_sentinel_df = pd.read_csv(static_sentinel_path)
    live_sentinel_df = static_sentinel_df.copy()

    model, processor = load_wav2vec2_asr(DEFAULT_ASR_MODEL, device=device, local_files_only=True)
    static_model = None
    if suta_cfg.tau_low > 0.0 or suta_cfg.kl_weight > 0.0:
        static_model, _ = load_wav2vec2_asr(DEFAULT_ASR_MODEL, device=device, local_files_only=True)
        for p in static_model.parameters():
            p.requires_grad = False
        static_model.eval()
    eval_bs = 8
    adapt_bs = 4
    trainable_names = freeze_except_layernorm(model, max_layer=suta_cfg.max_layernorm_layer)
    static_snap = snapshot_trainable_state(model, trainable_names)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=suta_cfg.lr,
        weight_decay=suta_cfg.weight_decay,
    )

    sentinel_df = manifest_df[manifest_df["split"] == "sentinel"]
    stream_df = manifest_df[manifest_df["split"] == "stream"]
    windows = sorted(stream_df["window"].unique().tolist())

    stream_records = []
    sentinel_records = []
    gate_logs = []
    accepted_count = 0

    for w in windows:
        w_t0 = time.time()
        w_df = stream_df[stream_df["window"] == w]
        print(f"    [Window {w}/{len(windows)}] Running on {device} (eval_bs={eval_bs}, adapt_bs={adapt_bs})...", flush=True)

        # 1. Live model transcribes incoming window BEFORE adaptation
        pre_res = evaluate_model_on_clips(model, processor, w_df, ref_map=None, batch_size=eval_bs)
        stream_records.append(pre_res)

        # 2. Snapshot live model + optimizer state for transactional rollback & live anchoring
        live_snap = snapshot_trainable_state(model, trainable_names, optimizer=optimizer)
        if static_model is not None:
            restore_trainable_state(static_model, live_snap, optimizer=None)
        if suta_cfg.lr_decay_power > 0.0:
            w_lr = suta_cfg.lr / (float(w) ** suta_cfg.lr_decay_power)
            for pg in optimizer.param_groups:
                pg["lr"] = w_lr

        # 3. Generate Shadow Candidate via Utility-Aware Live-Anchored SUTA on unlabelled window
        adapt_info = _adapt_model_on_window(
            model,
            processor,
            optimizer,
            w_df,
            suta_cfg,
            batch_size=adapt_bs,
            static_weights=live_snap["weights"],
            static_model=static_model,
            scored_pre_df=pre_res,
            window_idx=int(w),
        )

        # 4. Evaluate Shadow Candidate on Speaker/Cluster-Disjoint Sentinel Panel
        cand_sentinel_df = evaluate_model_on_clips(model, processor, sentinel_df, ref_map=ref_map, batch_size=eval_bs)

        # 5. Run Disparity Safety Gate (DSG)
        gate_res = evaluate_dsg_gate(static_sentinel_df, live_sentinel_df, cand_sentinel_df, cfg=dsg_cfg)

        if gate_res["accepted"]:
            # Commit candidate as new live model
            accepted_count += 1
            live_sentinel_df = cand_sentinel_df.copy()
            decision = "ACCEPT"
        else:
            # Exact transactional rollback of model weights & optimizer state
            restore_trainable_state(model, live_snap, optimizer=optimizer)
            decision = "REJECT (ROLLBACK)"

        live_sent_copy = live_sentinel_df.copy()
        live_sent_copy["after_window"] = int(w)
        sentinel_records.append(live_sent_copy)

        drift = compute_parameter_drift(model, static_snap)
        gate_logs.append({
            "window": int(w),
            "decision": decision,
            "accepted": bool(gate_res["accepted"]),
            "n_stream_clips": int(len(w_df)),
            "stream_mean_entropy": float(pre_res["mean_entropy"].mean()),
            "stream_mean_blank_ratio": float(pre_res["blank_ratio"].mean()),
            "adapt_info": adapt_info,
            "gate_evaluation": gate_res,
            "live_sentinel_metrics": summarize_sentinel_df(live_sentinel_df),
            "param_drift_l2": float(drift),
            "window_runtime_s": round(time.time() - w_t0, 2),
        })

    pd.concat(stream_records, ignore_index=True).to_csv(stream_out, index=False)
    pd.concat(sentinel_records, ignore_index=True).to_csv(sentinel_hist_out, index=False)

    result = {
        "arm": "UA-DSG-CTTA (Ours)",
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "accepted_windows": accepted_count,
        "total_windows": len(windows),
        "acceptance_rate": accepted_count / max(1, len(windows)),
        "windows": gate_logs,
        "final_sentinel": gate_logs[-1]["live_sentinel_metrics"],
        "total_runtime_s": round(time.time() - t0, 2),
    }
    with open(gate_log_out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result
