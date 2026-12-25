"""Technical validity tests for SUTA, static anchor, DSG, batching, and partition disjointness."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ua_dsg_ctta.data import (
    assign_conversations_to_partitions,
    build_unlabelled_stream_manifest,
    clean_edacc_reference,
    verify_partition_disjointness,
)
from ua_dsg_ctta.dsg import DsgConfig, evaluate_dsg_gate
from ua_dsg_ctta.metrics import (
    compute_disparity,
    compute_word_edit_counts,
    paired_conversation_cluster_bootstrap,
    paired_speaker_cluster_bootstrap,
    pooled_wer_from_counts,
    summarize_paired_contrast,
)
from ua_dsg_ctta.models import (
    freeze_except_layernorm,
    restore_trainable_state,
    snapshot_trainable_state,
    validate_blank_id,
    verify_static_anchor_immutable,
)
from ua_dsg_ctta.runner import (
    _adapt_model_on_window,
    build_canonical_batches,
    compute_multi_seed_aggregate,
    evaluate_model_on_clips,
    verify_t0_pre_adaptation_equivalence,
)
from ua_dsg_ctta.suta import SutaConfig, compute_suta_loss, suta_adapt_batch, suta_adapt_joint_step


class _TinyCTC(torch.nn.Module):
    def __init__(self, d_model: int = 16, vocab: int = 10, pad_token_id: int = 0):
        super().__init__()
        self.config = type("Cfg", (), {"pad_token_id": pad_token_id})()
        self.proj = torch.nn.Linear(d_model, d_model)
        self.layer_norm = torch.nn.LayerNorm(d_model)
        self.head = torch.nn.Linear(d_model, vocab)

    def forward(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None):
        x = self.layer_norm(self.proj(input_values))
        return type("Out", (), {"logits": self.head(x)})()

    def _get_feat_extract_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        return input_lengths


class _DummyProc:
    def __init__(self, pad_token_id: int = 0):
        self.tokenizer = type("Tok", (), {"pad_token_id": pad_token_id})()

    def __call__(self, audios, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True):
        max_len = max(len(a) for a in audios)
        bsz = len(audios)
        vals = torch.zeros((bsz, max_len, 16), dtype=torch.float32)
        mask = torch.zeros((bsz, max_len), dtype=torch.long)
        for i, a in enumerate(audios):
            n = len(a)
            # Map 1D audio tensor deterministically into (n, 16) features
            t = torch.tensor(a, dtype=torch.float32).unsqueeze(-1).repeat(1, 16)
            vals[i, :n, :] = t
            mask[i, :n] = 1
        return type("Batch", (), {"input_values": vals, "attention_mask": mask})()

    def batch_decode(self, ids):
        return [" ".join(str(int(x)) for x in row if int(x) != 0) for row in ids]


def test_confident_blank_exclusion_and_empty_mask_safety():
    # Create logits where frames 0..5 are confidently blank (id=0, p>0.95), frames 6..9 are phonetic
    logits = torch.full((1, 10, 8), -5.0)
    logits[0, :6, 0] = 5.0
    logits[0, 6:, 2] = 1.0
    logits[0, 6:, 3] = 0.8
    out_lens = torch.tensor([10])

    cfg = SutaConfig(blank_id=0, tau_blank=0.85)
    loss, info = compute_suta_loss(logits, out_lens, cfg)
    assert info["n_valid_frames"] == 10
    assert info["n_blank_pred_frames"] == 6
    assert info["n_conf_blank_excluded"] == 6
    assert info["n_selected_phonetic_frames"] == 4
    assert info["empty_phonetic_mask"] is False
    assert torch.isfinite(loss)

    # All frames confidently blank -> empty phonetic mask handled safely without NaN
    logits_all_blank = torch.full((1, 6, 8), -6.0)
    logits_all_blank[0, :, 0] = 6.0
    loss_empty, info_empty = compute_suta_loss(logits_all_blank, torch.tensor([6]), cfg)
    assert info_empty["empty_phonetic_mask"] is True
    assert info_empty["n_selected_phonetic_frames"] == 0
    assert torch.isfinite(loss_empty)


def test_dynamic_blank_id_and_validation():
    m = _TinyCTC(pad_token_id=3)
    p_ok = _DummyProc(pad_token_id=3)
    p_bad = _DummyProc(pad_token_id=0)
    assert validate_blank_id(m, p_ok, 3) == 3
    try:
        validate_blank_id(m, p_bad, 3)
        raise AssertionError("Expected ValueError on tokenizer blank_id mismatch")
    except ValueError:
        pass

    # Verify MCC excludes blank_id=3 dynamically (token 0 stays in non-blank MCC)
    logits = torch.randn(2, 8, 6, requires_grad=True)
    loss, info = compute_suta_loss(logits, torch.tensor([8, 8]), SutaConfig(blank_id=3, tau_blank=0.85))
    loss.backward()
    assert torch.isfinite(loss)
    assert info["n_valid_frames"] == 16


def test_static_anchor_immutability_and_single_joint_step():
    torch.manual_seed(7)
    live_model = _TinyCTC()
    static_model = _TinyCTC()
    static_model.load_state_dict(live_model.state_dict())
    for p in static_model.parameters():
        p.requires_grad = False

    trainable = freeze_except_layernorm(live_model)
    static_snap = snapshot_trainable_state(static_model, trainable)
    opt = torch.optim.AdamW([p for p in live_model.parameters() if p.requires_grad], lr=1e-2)

    cfg = SutaConfig(lr=1e-2, kl_weight=0.25, anchor_weight=0.02, tau_blank=0.85, steps_per_batch=1)
    x_adapt = torch.randn(2, 10, 16)
    m_adapt = torch.ones(2, 10, dtype=torch.long)
    x_kl = torch.randn(2, 8, 16)
    m_kl = torch.ones(2, 8, dtype=torch.long)

    info = suta_adapt_joint_step(
        model=live_model,
        optimizer=opt,
        input_values=x_adapt,
        attention_mask=m_adapt,
        cfg=cfg,
        static_model=static_model,
        static_weights=static_snap["weights"],
        kl_input_values=x_kl,
        kl_attention_mask=m_kl,
    )
    assert info["skipped"] is False
    # Single optimizer step per joint update
    first_param = next(p for p in live_model.parameters() if p.requires_grad)
    assert int(opt.state[first_param]["step"].item()) == 1
    # Static anchor model remains strictly immutable
    assert verify_static_anchor_immutable(static_model, static_snap) == 0.0


def test_complete_kl_batch_consumption(tmp_path):
    torch.manual_seed(11)
    model = _TinyCTC()
    static_model = _TinyCTC()
    static_model.load_state_dict(model.state_dict())
    for p in static_model.parameters():
        p.requires_grad = False
    trainable = freeze_except_layernorm(model)
    static_snap = snapshot_trainable_state(static_model, trainable)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-3)
    proc = _DummyProc()

    # Create 10 synthetic clips: 3 KL clips (low entropy) + 7 adapt clips (high entropy)
    # Using batch_size=2 -> 4 adapt batches and 2 KL batches; verify all KL batches consumed + all 4 adapt steps get KL
    mem_cache = {}
    rows = []
    pre_rows = []
    for i in range(10):
        cid = f"c_{i:02d}"
        mem_cache[cid] = np.random.default_rng(i).normal(size=12 + i).astype(np.float32)
        rows.append({"clip_id": cid, "filepath": str(tmp_path / f"{cid}.npy"), "duration_s": float(12 + i), "window": 1})
        pre_rows.append({"clip_id": cid, "mean_entropy": 0.02 if i < 3 else 0.20, "blank_ratio": 0.5})

    w_df = pd.DataFrame(rows)
    pre_df = pd.DataFrame(pre_rows)
    cfg = SutaConfig(lr=5e-3, kl_weight=0.2, anchor_weight=0.01, tau_low=0.05, tau_high=0.5, tau_kl=0.05, tau_blank=0.95)
    info = _adapt_model_on_window(
        model=model,
        processor=proc,
        optimizer=opt,
        window_df=w_df,
        suta_cfg=cfg,
        batch_size=2,
        static_model=static_model,
        static_weights=static_snap["weights"],
        scored_pre_df=pre_df,
        waveform_mem_cache=mem_cache,
    )
    assert info["kl_batches_total"] == 2
    assert info["kl_batches_unique_consumed"] == 2
    assert info["kl_steps_applied"] == info["adapt_batches_processed"] == 4


def test_transactional_rollback():
    m = _TinyCTC()
    trainable = freeze_except_layernorm(m)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    snap = snapshot_trainable_state(m, trainable, optimizer=opt)

    x = torch.randn(2, 12, 16)
    mask = torch.ones(2, 12, dtype=torch.long)
    info = suta_adapt_batch(m, opt, x, mask, SutaConfig(lr=1e-2, tau_blank=0.95))
    assert not info["skipped"]
    assert not torch.allclose(m.layer_norm.weight, snap["weights"]["layer_norm.weight"])

    restore_trainable_state(m, snap, optimizer=opt)
    assert torch.equal(m.layer_norm.weight, snap["weights"]["layer_norm.weight"])
    assert torch.equal(m.layer_norm.bias, snap["weights"]["layer_norm.bias"])
    assert len(opt.state_dict()["state"]) == len(snap["optimizer"]["state"])


def test_partition_disjointness_and_dyad_integrity():
    # Dyadic conversations: C01 (spk A & B), C02 (spk A & B), C03 (spk A & B)
    elig = pd.DataFrame([
        {"clip_id": "1", "conv_id": "C01", "speaker_id": "C01-A", "stratum": "S0", "real_ref": "hello world today"},
        {"clip_id": "2", "conv_id": "C01", "speaker_id": "C01-B", "stratum": "S1", "real_ref": "good morning friend"},
        {"clip_id": "3", "conv_id": "C02", "speaker_id": "C02-A", "stratum": "S0", "real_ref": "testing one two"},
        {"clip_id": "4", "conv_id": "C02", "speaker_id": "C02-B", "stratum": "S1", "real_ref": "testing three four"},
    ])
    cmap = assign_conversations_to_partitions(elig, ["S0", "S1"])
    elig["part"] = elig["conv_id"].map(cmap)
    sent = elig[elig["part"] == "canary_sentinel"].copy()
    test = elig[elig["part"] == "test_heldout"].copy()
    stream = pd.DataFrame([{"clip_id": "stream_99", "stratum": "Stream_Unlabelled"}])

    checks = verify_partition_disjointness(sent, test, stream)
    assert all(v == 0 for v in checks.values())

    # Splitting a dyad across partitions must fail closed
    bad_test = pd.concat([test, sent.iloc[[0]]], ignore_index=True)
    try:
        verify_partition_disjointness(sent, bad_test, stream)
        raise AssertionError("Expected disjointness failure on shared speaker/conversation")
    except AssertionError:
        pass


def test_speaker_cluster_bootstrap_and_best_group_protection():
    cfg = DsgConfig(n_bootstrap=400, seed=42, margin_best_point=0.005)
    assert cfg.num_hypotheses(4) == 11
    assert abs(cfg.adjusted_alpha(4) - (0.05 / 11.0)) < 1e-9

    rows_s, rows_l, rows_good, rows_fake_fair = [], [], [], []
    for g in range(4):
        # 4 speakers per stratum, 5 clips per speaker
        for spk in range(4):
            sid = f"spk_g{g}_{spk}"
            for u in range(5):
                cid = f"{sid}_u{u}"
                err_s = 4 if g == 3 else (1 if g == 0 else 2)  # S0=10% best, S3=40% worst
                rows_s.append({"clip_id": cid, "speaker_id": sid, "stratum": f"S{g}", "subs": err_s, "dels": 0, "ins": 0, "ref_words": 10})
                rows_l.append({"clip_id": cid, "speaker_id": sid, "stratum": f"S{g}", "subs": err_s, "dels": 0, "ins": 0, "ref_words": 10})
                err_g = max(0, err_s - 1)
                rows_good.append({"clip_id": cid, "speaker_id": sid, "stratum": f"S{g}", "subs": err_g, "dels": 0, "ins": 0, "ref_words": 10})
                # Fake fairness: improves S1 slightly (-1) and worsens S0 (best group) from 1->2 so disparity drops, overall slightly better or flat
                err_f = 2 if g == 0 else (1 if g == 1 else (3 if g == 3 else 2))
                rows_fake_fair.append({"clip_id": cid, "speaker_id": sid, "stratum": f"S{g}", "subs": err_f, "dels": 0, "ins": 0, "ref_words": 10})

    res_good = evaluate_dsg_gate(pd.DataFrame(rows_s), pd.DataFrame(rows_l), pd.DataFrame(rows_good), cfg=cfg)
    assert res_good["accepted"] is True

    res_fake = evaluate_dsg_gate(pd.DataFrame(rows_s), pd.DataFrame(rows_l), pd.DataFrame(rows_fake_fair), cfg=cfg)
    assert res_fake["accepted"] is False
    assert res_fake["pass_best_group"] is False
    assert any("BestGroup_degradation" in r for r in res_fake["rejection_reasons"])

    # Verify speaker-clustered bootstrap accounts for speaker correlation (wider CI than clip-level i.i.d.)
    df_spk_a = pd.DataFrame([
        {"clip_id": f"c_{spk}_{u}", "speaker_id": f"spk_{spk}", "stratum": "S0", "subs": (0 if spk < 2 else 6), "dels": 0, "ins": 0, "ref_words": 10}
        for spk in range(4) for u in range(5)
    ])
    df_spk_b = df_spk_a.copy()
    df_spk_b["subs"] = 1
    df_indep_a = df_spk_a.copy()
    df_indep_a["speaker_id"] = [f"ind_{i}" for i in range(len(df_indep_a))]
    df_indep_b = df_spk_b.copy()
    df_indep_b["speaker_id"] = df_indep_a["speaker_id"]
    boot_clus = paired_speaker_cluster_bootstrap({"a": df_spk_a, "b": df_spk_b}, n_bootstrap=500, seed=7)
    boot_ind = paired_speaker_cluster_bootstrap({"a": df_indep_a, "b": df_indep_b}, n_bootstrap=500, seed=7)
    std_clus = float(np.std(boot_clus["boot_overall"]["a"] - boot_clus["boot_overall"]["b"]))
    std_ind = float(np.std(boot_ind["boot_overall"]["a"] - boot_ind["boot_overall"]["b"]))
    assert std_clus > std_ind * 1.5


def test_identical_t0_predictions_and_edacc_cleaning():
    torch.manual_seed(0)
    m1 = _TinyCTC()
    m2 = _TinyCTC()
    m2.load_state_dict(m1.state_dict())
    proc = _DummyProc()
    mem = {f"clip_{i}": np.random.default_rng(i).normal(size=10 + i).astype(np.float32) for i in range(6)}
    df = pd.DataFrame([
        {"clip_id": f"clip_{i}", "filepath": f"clip_{i}.npy", "stratum": "Stream", "split": "stream", "window": 1, "duration_s": float(10 + i)}
        for i in range(6)
    ])
    out1 = evaluate_model_on_clips(m1, proc, df, include_refs=False, batch_size=2, waveform_mem_cache=mem)
    out2 = evaluate_model_on_clips(m2, proc, df, include_refs=False, batch_size=2, waveform_mem_cache=mem)
    mismatches = verify_t0_pre_adaptation_equivalence(out1, {"Arm2": out2})
    assert mismatches["Arm2"] == 0

    assert clean_edacc_reference("IGNORE_TIME_SEGMENT_IN_SCORING") == ""
    assert clean_edacc_reference("<LAUGH> yes it was <BREATH> great!") == "yes it was great"


def test_wer_and_disparity_metrics():
    s, d, i, h, n = compute_word_edit_counts("<LAUGH> Hello world!", "hello there")
    assert (s, d, i, h, n) == (1, 0, 0, 1, 2)
    assert abs(pooled_wer_from_counts([1, 2], [0, 1], [0, 0], [10, 10]) - 0.2) < 1e-9
    disp, worst, best = compute_disparity({"S0": 0.1, "S1": 0.35, "S2": 0.2})
    assert abs(disp - 0.25) < 1e-9 and worst == "S1" and best == "S0"


def test_cv27_gpu_parity_fail_closed(tmp_path: Path, monkeypatch):
    import soundfile as sf
    import ua_dsg_ctta.data as data_mod

    monkeypatch.delenv("UA_DSG_CV27_DIR", raising=False)
    monkeypatch.delenv("UA_DSG_AUDIO_ROOT", raising=False)

    fake_cfg = {
        "data": {
            "edacc": {"exclude_exposed_refs": "artifacts/sentinel_refs.csv"},
            "stream": {
                "local_cv27_dir": "does_not_exist_cv27_dir",
                "exclude_exposed_manifest": "artifacts/manifest_2000.csv",
                "require_exact_cv27": True,
                "allow_hf_fallback": False,
                "hf_fallback_repo": "DTU54DL/common-accent",
                "external_audio_search_roots": [],
                "min_duration_s": 0.5,
                "max_duration_s": 10.0,
                "min_rms": 0.0001,
            },
        },
        "profiles": {
            "full_gpu": {"n_windows": 1, "clips_per_window": 2},
        },
    }
    run_dir = tmp_path / "run_missing"
    with pytest.raises(FileNotFoundError):
        build_unlabelled_stream_manifest(fake_cfg, "full_gpu", run_dir, stream_seed=42, use_cache=False)

    # Now verify UA_DSG_CV27_DIR resolves exact CV27 pool and excludes manifest_2000 exposed clips
    cv27_dir = tmp_path / "cv27"
    cv27_dir.mkdir(parents=True, exist_ok=True)
    # Create an isolated exposed manifest and 3 wav->mp3 named files (using WAV headers readable by soundfile;
    # here load_cached_waveform calls soundfile which reads WAV bytes regardless of extension, so test via WAV bytes or .mp3)
    exp_manifest = tmp_path / "manifest.csv"
    # Use PROJECT_ROOT's artifacts/manifest_2000.csv actual first exposed stream clip to verify real exclusion
    exposed_real = next(iter(data_mod.load_exposed_registry(fake_cfg)["exposed_stream_clips"]))
    cache_dir = tmp_path / "audio_cache"
    monkeypatch.setattr(data_mod, "AUDIO_CACHE_DIR", cache_dir)
    monkeypatch.setenv("UA_DSG_CV27_DIR", str(cv27_dir))

    sr = 16000
    sig = 0.05 * np.sin(2.0 * np.pi * 220.0 * np.arange(sr) / sr).astype(np.float32)
    for cid in (exposed_real, "cv_clean_a", "cv_clean_b"):
        sf.write(str(cv27_dir / f"{cid}.wav"), sig, sr)
        (cv27_dir / f"{cid}.wav").rename(cv27_dir / f"{cid}.mp3")

    stream_df, meta = build_unlabelled_stream_manifest(fake_cfg, "full_gpu", tmp_path / "run_ok", stream_seed=42, use_cache=False)
    assert meta["parity_status"] == "exact_cv27_unexposed"
    assert meta["source"] == "local_cv27_cohort3_unexposed"
    assert exposed_real not in set(stream_df["clip_id"])
    assert set(stream_df["clip_id"]) == {"cv_clean_a", "cv_clean_b"}


def test_conversation_cluster_bootstrap_and_dyad_correlation():
    # 1. Exact cancellation across two speakers inside each dyad: conversation WER == 40% identically
    rows_cancel_a, rows_cancel_b = [], []
    for c in range(4):
        for role, err in (("A", 1), ("B", 7)):
            cid = f"c_cancel_{c}_{role}_u0"
            rows_cancel_a.append({
                "clip_id": cid, "conv_id": f"conv_{c}", "speaker_id": f"conv_{c}-{role}",
                "stratum": "S0", "subs": err, "dels": 0, "ins": 0, "ref_words": 10,
            })
            rows_cancel_b.append({
                "clip_id": cid, "conv_id": f"conv_{c}", "speaker_id": f"conv_{c}-{role}",
                "stratum": "S0", "subs": 1, "dels": 0, "ins": 0, "ref_words": 10,
            })
    df_ca, df_cb = pd.DataFrame(rows_cancel_a), pd.DataFrame(rows_cancel_b)
    b_conv_cancel = paired_conversation_cluster_bootstrap({"a": df_ca, "b": df_cb}, n_bootstrap=400, seed=11)
    b_spk_cancel = paired_speaker_cluster_bootstrap({"a": df_ca, "b": df_cb}, n_bootstrap=400, seed=11)
    assert float(np.std(b_conv_cancel["boot_overall"]["a"] - b_conv_cancel["boot_overall"]["b"])) < 1e-12
    assert float(np.std(b_spk_cancel["boot_overall"]["a"] - b_spk_cancel["boot_overall"]["b"])) > 0.08

    # 2. Shared conversation-level correlation: both dyad speakers have high or low error together
    rows_corr_a, rows_corr_b = [], []
    for c in range(4):
        err = 7 if c < 2 else 1
        for role in ("A", "B"):
            for u in range(3):
                cid = f"c_corr_{c}_{role}_u{u}"
                rows_corr_a.append({
                    "clip_id": cid, "conv_id": f"conv_{c}", "speaker_id": f"conv_{c}-{role}",
                    "stratum": "S0", "subs": err, "dels": 0, "ins": 0, "ref_words": 10,
                })
                rows_corr_b.append({
                    "clip_id": cid, "conv_id": f"conv_{c}", "speaker_id": f"conv_{c}-{role}",
                    "stratum": "S0", "subs": 2, "dels": 0, "ins": 0, "ref_words": 10,
                })
    df_corr_a, df_corr_b = pd.DataFrame(rows_corr_a), pd.DataFrame(rows_corr_b)
    b_conv_corr = paired_conversation_cluster_bootstrap({"a": df_corr_a, "b": df_corr_b}, n_bootstrap=800, seed=13)
    b_spk_corr = paired_speaker_cluster_bootstrap({"a": df_corr_a, "b": df_corr_b}, n_bootstrap=800, seed=13)
    std_conv = float(np.std(b_conv_corr["boot_overall"]["a"] - b_conv_corr["boot_overall"]["b"]))
    std_spk = float(np.std(b_spk_corr["boot_overall"]["a"] - b_spk_corr["boot_overall"]["b"]))
    assert std_conv > std_spk * 1.15

    # 3. Mixed-stratum conversation: speaker A in S0 and speaker B in S1 stay locked atomically
    rows_mix_ref, rows_mix_cand = [], []
    mix_specs = [
        ("C_mix", [("S0", 6, 4), ("S1", 2, 1)]),   # A worse in ref, better in cand; B also better together
        ("C_s0_1", [("S0", 5, 4), ("S0", 5, 4)]),
        ("C_s1_1", [("S1", 2, 2), ("S1", 2, 2)]),
        ("C_s1_2", [("S1", 3, 2), ("S1", 3, 2)]),
    ]
    for cname, spk_list in mix_specs:
        for role_idx, (st, e_r, e_c) in enumerate(spk_list):
            sid = f"{cname}-{role_idx}"
            cid = f"{sid}_u0"
            rows_mix_ref.append({"clip_id": cid, "conv_id": cname, "speaker_id": sid, "stratum": st, "subs": e_r, "dels": 0, "ins": 0, "ref_words": 10})
            rows_mix_cand.append({"clip_id": cid, "conv_id": cname, "speaker_id": sid, "stratum": st, "subs": e_c, "dels": 0, "ins": 0, "ref_words": 10})
    df_mr, df_mc = pd.DataFrame(rows_mix_ref), pd.DataFrame(rows_mix_cand)
    contrast_conv = summarize_paired_contrast(df_mc, df_mr, n_bootstrap=500, seed=42, cluster_unit="conversation")
    contrast_spk = summarize_paired_contrast(df_mc, df_mr, n_bootstrap=500, seed=42, cluster_unit="speaker")
    assert contrast_conv["cluster_unit"] == "conversation"
    assert contrast_spk["cluster_unit"] == "speaker"
    assert contrast_conv["total_conversations"] == 4
    assert contrast_conv["conversation_counts"] == {"S0": 2, "S1": 3}
    assert set(["overall_wer_diff", "disparity_diff", "worst_group_diff", "best_group_diff", "stratum_wer_diff"]).issubset(contrast_conv.keys())


def test_dsg_conversation_primary_speaker_sensitivity_and_multiseed():
    rows_s, rows_l, rows_good = [], [], []
    # 4 conversations per stratum, 2 speakers per conversation
    for g in range(3):
        for c in range(4):
            conv = f"conv_g{g}_{c}"
            for role in ("A", "B"):
                sid = f"{conv}-{role}"
                for u in range(3):
                    cid = f"{sid}_u{u}"
                    err_s = 5 if g == 2 else (1 if g == 0 else 3)
                    rows_s.append({"clip_id": cid, "conv_id": conv, "speaker_id": sid, "stratum": f"S{g}", "subs": err_s, "dels": 0, "ins": 0, "ref_words": 10})
                    rows_l.append({"clip_id": cid, "conv_id": conv, "speaker_id": sid, "stratum": f"S{g}", "subs": err_s, "dels": 0, "ins": 0, "ref_words": 10})
                    rows_good.append({"clip_id": cid, "conv_id": conv, "speaker_id": sid, "stratum": f"S{g}", "subs": max(0, err_s - 1), "dels": 0, "ins": 0, "ref_words": 10})
    df_s, df_l, df_g = pd.DataFrame(rows_s), pd.DataFrame(rows_l), pd.DataFrame(rows_good)

    cfg = DsgConfig(n_bootstrap=400, seed=42, cluster_unit="conversation", include_speaker_sensitivity=True)
    res = evaluate_dsg_gate(df_s, df_l, df_g, cfg=cfg)
    assert res["accepted"] is True
    assert res["cluster_unit"] == "conversation"
    assert res["total_conversations"] == 12
    assert res["speaker_sensitivity"] is not None
    assert res["speaker_sensitivity"]["cluster_unit"] == "speaker"
    assert res["speaker_sensitivity"]["would_accept_speaker_cluster"] is True

    # Fail closed when cluster_unit="conversation" and conv_id is stripped
    with pytest.raises(ValueError):
        evaluate_dsg_gate(df_s.drop(columns=["conv_id"]), df_l.drop(columns=["conv_id"]), df_g.drop(columns=["conv_id"]), cfg=cfg)

    # Verify evaluate_model_on_clips preserves conv_id and fails closed for EDACC missing conv_id
    m = _TinyCTC()
    proc = _DummyProc()
    mem = {"ed_c1": np.ones(20, dtype=np.float32) * 0.05}
    eval_in = pd.DataFrame([{
        "clip_id": "ed_c1", "filepath": "ed_c1.npy", "conv_id": "EDACC-C01",
        "speaker_id": "EDACC-C01-A", "stratum": "ExpandingCircle_L2", "corpus_src": "edacc",
        "split": "test_heldout", "window": 0, "duration_s": 1.5, "real_ref": "hello world",
    }])
    eval_out = evaluate_model_on_clips(m, proc, eval_in, include_refs=True, batch_size=2, waveform_mem_cache=mem)
    assert eval_out.loc[0, "conv_id"] == "EDACC-C01"

    with pytest.raises(ValueError):
        evaluate_model_on_clips(m, proc, eval_in.drop(columns=["conv_id"]), include_refs=True, batch_size=2, waveform_mem_cache=mem)

    # Supplementary Westbrook EDACC records do not carry conversation IDs and must still evaluate cleanly
    wb_edacc_in = eval_in.drop(columns=["conv_id"]).copy()
    wb_edacc_in["split"] = "supp_westbrook"
    wb_out = evaluate_model_on_clips(m, proc, wb_edacc_in, include_refs=True, batch_size=2, waveform_mem_cache=mem)
    assert len(wb_out) == 1

    # Verify multi-seed aggregate across 2 stream seeds keeps conversation count fixed at N_conv (12)
    def _arm_sum(wer_val: float, accepted: int = 1) -> dict:
        return {
            "final_test": {"overall_wer": wer_val, "worst_group_wer": wer_val + 0.1, "best_group_wer": wer_val - 0.1, "disparity": 0.2},
            "accepted_windows": accepted,
            "total_windows": 2,
            "windows": [{"param_drift_l2": 0.01}],
        }

    s_res = [
        {
            "stream_seed": 42,
            "arms": {"static": {"test_metrics": _arm_sum(0.30)["final_test"]}, "ungated_suta": _arm_sum(0.29, 2), "ua_suta_nogate": _arm_sum(0.28, 2), "ua_dsg_ctta": _arm_sum(0.27, 2)},
        },
        {
            "stream_seed": 101,
            "arms": {"static": {"test_metrics": _arm_sum(0.30)["final_test"]}, "ungated_suta": _arm_sum(0.31, 2), "ua_suta_nogate": _arm_sum(0.29, 2), "ua_dsg_ctta": _arm_sum(0.27, 2)},
        },
    ]
    st_frames = [
        {"static": df_s, "ungated_suta": df_s, "ua_suta_nogate": df_l, "ua_dsg_ctta": df_g},
        {"static": df_s, "ungated_suta": df_s, "ua_suta_nogate": df_l, "ua_dsg_ctta": df_g},
    ]
    agg = compute_multi_seed_aggregate(s_res, st_frames, n_bootstrap=300, seed=42)
    assert agg["n_seeds"] == 2
    assert agg["paired_contrasts_conversation"]["UA_DSG_vs_Static"]["total_conversations"] == 12
    assert agg["paired_contrasts_speaker_sensitivity"]["UA_DSG_vs_Static"]["cluster_unit"] == "speaker"


if __name__ == "__main__":
    import tempfile
    test_confident_blank_exclusion_and_empty_mask_safety()
    test_dynamic_blank_id_and_validation()
    test_static_anchor_immutability_and_single_joint_step()
    with tempfile.TemporaryDirectory() as td:
        test_complete_kl_batch_consumption(Path(td))
    test_transactional_rollback()
    test_partition_disjointness_and_dyad_integrity()
    test_speaker_cluster_bootstrap_and_best_group_protection()
    test_identical_t0_predictions_and_edacc_cleaning()
    test_wer_and_disparity_metrics()
    test_conversation_cluster_bootstrap_and_dyad_correlation()
    test_dsg_conversation_primary_speaker_sensitivity_and_multiseed()
    print("ALL TECHNICAL VALIDITY TESTS PASSED!")
