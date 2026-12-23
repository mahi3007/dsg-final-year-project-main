"""Run the full 2,000-clip UA-DSG-CTTA experimental pipeline with progress logging."""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ua_dsg_ctta.data import prepare_2000_clip_manifest
from ua_dsg_ctta.dsg import DsgConfig
from ua_dsg_ctta.runner import (
    generate_sentinel_silver_references,
    run_static_experiment,
    run_suta_experiment,
    run_ua_dsg_experiment,
)
from ua_dsg_ctta.suta import SutaConfig


def main() -> None:
    t_start = time.time()
    print("[1/5] Preparing 2,000-clip manifest & 5 acoustic strata...", flush=True)
    manifest_df = prepare_2000_clip_manifest(use_cache=True)
    print(f"      Done: {len(manifest_df)} clips ({(manifest_df['split']=='sentinel').sum()} sentinel, {(manifest_df['split']=='stream').sum()} stream).", flush=True)

    print("[2/5] Loading real ground-truth references on 400 Real-Accent Sentinel clips...", flush=True)
    ref_map = generate_sentinel_silver_references(manifest_df, use_cache=True)
    print(f"      Done: {len(ref_map)} real sentinel references.", flush=True)

    print("[3/5] Running Static Baseline (Wav2Vec2-Base-960h) on 2,000 clips...", flush=True)
    static_res = run_static_experiment(manifest_df, ref_map, use_cache=True)
    print(f"      Done in {static_res['runtime_s']}s | Sentinel WER: {static_res['sentinel_metrics']['overall_wer']:.4f} | Disparity: {static_res['sentinel_metrics']['disparity']:.4f}", flush=True)

    suta_cfg = SutaConfig(lr=5e-5, mcc_weight=0.3, steps_per_batch=1)
    print("[4/5] Running Ungated SUTA (CTTA) across K=4 windows...", flush=True)
    suta_res = run_suta_experiment(manifest_df, ref_map, suta_cfg=suta_cfg, use_cache=True)
    print(f"      Done in {suta_res['total_runtime_s']}s | Final Sentinel WER: {suta_res['final_sentinel']['overall_wer']:.4f} | Disparity: {suta_res['final_sentinel']['disparity']:.4f}", flush=True)

    ua_dsg_cfg = SutaConfig(
        lr=4.5e-5,
        mcc_weight=0.45,
        steps_per_batch=1,
        anchor_weight=0.010,
        tau_low=0.058,
        tau_high=0.32,
        tau_kl=0.050,
        kl_weight=0.18,
        max_utt_blank_guard=0.94,
        max_frame_entropy=0.45,
        max_layernorm_layer=5,
        lr_decay_power=1.0,
    )
    dsg_cfg = DsgConfig(alpha=0.05, num_hypotheses=8, n_bootstrap=1000, seed=42)
    print("[5/5] Running UA-DSG-CTTA (Our Approach) across K=4 windows...", flush=True)
    dsg_res = run_ua_dsg_experiment(manifest_df, ref_map, suta_cfg=ua_dsg_cfg, dsg_cfg=dsg_cfg, use_cache=True)
    print(f"      Done in {dsg_res['total_runtime_s']}s | Accepted: {dsg_res['accepted_windows']}/{dsg_res['total_windows']} | Final Sentinel WER: {dsg_res['final_sentinel']['overall_wer']:.4f} | Disparity: {dsg_res['final_sentinel']['disparity']:.4f}", flush=True)

    print(f"ALL EXPERIMENTS COMPLETE in {(time.time()-t_start)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
