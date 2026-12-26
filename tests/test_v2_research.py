"""Stage 3A deterministic fixture & boundary verification tests for v2_research.

Note: All unit and trajectory checks here use synthetic fixtures (_TinyCTC, _DummyProc)
to establish implementation correctness, architectural boundaries, and internal consistency;
they are never scientific/ASR performance findings.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ua_dsg_ctta.v2 import (
    ARM_MANIFEST,
    TIER2_REFERENCES,
    AWMCAdapter,
    CanaryEvalFrame,
    CSUTAAdapter,
    DMSUTABankAdapter,
    DSUTAAdapter,
    EpisodicSUTARunner,
    IsolatedOfflineEvaluator,
    NI_MARGIN_DEFAULT,
    SealedHeldOutVault,
    UnlabelledStreamBatch,
    V2DsgConfig,
    V2ValidationCache,
    aggregate_multi_seed_clip_counts,
    apply_holm_bonferroni,
    assess_bootstrap_tail_stability,
    assert_model_frozen_for_sealed_eval,
    build_apptek_connected_components,
    build_edacc_v2_partitions,
    build_machine_readable_arm_manifest,
    build_v2_unlabelled_stream_manifest,
    capture_atomic_state,
    classify_gate_usefulness,
    clean_v2_text,
    collect_reproducibility_manifest,
    compute_audio_collection_sha256,
    compute_cv27_pool_inventory_sha256,
    compute_model_weight_sha256,
    compute_ni_operating_characteristics,
    compute_official_suta_loss,
    compute_state_sha256,
    decode_v2_hf_audio_entry,
    evaluate_deferred_heldout_suite,
    evaluate_v2_dsg_gate,
    evaluate_v2_model_unlabelled,
    fetch_edacc_v2_blind_canary_candidates,
    freeze_model_for_sealed_eval,
    get_v2_revision_cache_path,
    load_dialects_v2_df,
    load_official_apptek_word_mappings,
    load_or_populate_hf_v2_waveform,
    load_v2_config,
    load_v2_source_hashed_waveform,
    load_v2_wav2vec2_asr,
    restore_atomic_state,
    run_v2_arm_trajectory,
    run_v2_gpu_preflight,
    run_v2_suite,
    run_v2_tier2_reference_arm,
    score_apptek_segments_df,
    summarize_apptek_sealed_evaluation,
    summarize_v2_paired_contrast,
    summarize_v2_primary_comparisons,
    summarize_westbrook_by_corpus,
    validate_immutable_revision,
    validate_v2_provenance_config,
    validate_v2_soundfile_mp3_support,
)
from ua_dsg_ctta.v2.runner_v2 import _compact_trajectory_for_deferred_eval, _load_batch_tensors
from ua_dsg_ctta.v2.state import capture_rng_state, restore_rng_state
from ua_dsg_ctta.v2.stats import _unstratified_rejection_conv_bootstrap


class _TinyV2CTC(torch.nn.Module):
    """Minimal deterministic fixture matching Wav2Vec2 LayerNorm/proj/encoder.bias structure."""

    def __init__(self, d_model: int = 16, vocab: int = 10, pad_token_id: int = 0):
        super().__init__()
        self.config = type("Cfg", (), {"pad_token_id": pad_token_id})()
        self.proj = torch.nn.Linear(d_model, d_model)
        self.encoder = torch.nn.Module()
        self.encoder.layers = torch.nn.ModuleList(
            [
                torch.nn.ModuleDict({
                    "lin": torch.nn.Linear(d_model, d_model),
                    "layer_norm": torch.nn.LayerNorm(d_model),
                })
            ]
        )
        self.head = torch.nn.Linear(d_model, vocab)

    def forward(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None):
        x = self.proj(input_values)
        blk = self.encoder.layers[0]
        x = blk["layer_norm"](blk["lin"](x))
        return type("Out", (), {"logits": self.head(x)})()

    def _get_feat_extract_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        return input_lengths


class _DummyV2Proc:
    def __init__(self, pad_token_id: int = 0):
        self.tokenizer = type("Tok", (), {"pad_token_id": pad_token_id})()

    def __call__(self, audios, sampling_rate=16000, return_tensors="pt", padding=True, return_attention_mask=True):
        max_len = max(len(a) for a in audios)
        vals = torch.zeros((len(audios), max_len, 16), dtype=torch.float32)
        mask = torch.zeros((len(audios), max_len), dtype=torch.long)
        for i, a in enumerate(audios):
            n = len(a)
            t = torch.tensor(a, dtype=torch.float32).unsqueeze(-1).repeat(1, 16)
            vals[i, :n, :] = t
            mask[i, :n] = 1
        return type("Batch", (), {"input_values": vals, "attention_mask": mask})()

    def batch_decode(self, ids):
        return [" ".join(str(int(x)) for x in row if int(x) != 0) or "1" for row in ids]


def _make_edacc_fixture_df(split: str, conv_prefix: str, strata_list: list[str], n_convs_per_stratum: int = 2) -> pd.DataFrame:
    rows = []
    cid_num = 0
    for g in strata_list:
        for k in range(n_convs_per_stratum):
            conv_id = f"{conv_prefix}_{g}_{k}"
            for spk_idx in range(2):
                spk_id = f"{conv_id}_spk{spk_idx}"
                for u in range(2):
                    cid_num += 1
                    rows.append({
                        "clip_id": f"{conv_prefix}_clip_{cid_num:03d}",
                        "conv_id": conv_id,
                        "speaker_id": spk_id,
                        "stratum": g,
                        "split": split,
                        "window": 0,
                        "duration_s": 0.2,
                        "corpus_src": "edacc",
                        "ref": f"{g.split('_')[0]} word {cid_num}",
                        "waveform": np.linspace(0.05, 0.25, 16, dtype=np.float32) + 0.01 * spk_idx,
                    })
    return pd.DataFrame(rows)


def test_reconciled_9_arm_manifest_and_yaml_parity():
    cfg = load_v2_config()
    manifest = build_machine_readable_arm_manifest(cfg)
    assert manifest["comparable_cross_corpus_arm_count"] == 9
    assert manifest["protocol_matched_v2_primary_count"] == 8
    assert manifest["historical_bridge_comparator_count"] == 1
    assert manifest["historical_bridge_comparator_ids"] == ["legacy_ungated_continual"]
    assert ARM_MANIFEST["legacy_ungated_continual"].comparison_role == "historical_bridge_comparator"
    assert ARM_MANIFEST["ua_dsg_ctta"].comparison_role == "protocol_matched_v2_primary"
    assert "DMSUTA-Inspired" in ARM_MANIFEST["dmsuta_bank"].display_name
    assert len(ARM_MANIFEST) == 9
    assert "legacy_ungated_continual" in ARM_MANIFEST
    assert manifest["tier2_target_reference_count"] == 2
    assert set(manifest["tier2_target_reference_ids"]) == {"tier2_episodic_suta", "tier2_dsuta_full"}
    assert set(manifest["comparable_cross_corpus_arm_ids"]).isdisjoint(set(TIER2_REFERENCES.keys()))

    assert cfg["model"]["revision"] == "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
    assert cfg["data"]["edacc"]["revision"] == "d9ae7bd344f0562b766ec93ee5ce8f2f9568ce66"
    assert cfg["data"]["external"]["apptek_revision"] == "8e1faa723f9b65fccc1ffb701323ec707ceb3b97"
    assert cfg["data"]["external"]["westbrook_revision"] == "7b840c4249fdb79e196bef1f747bccde5eedb4fc"
    assert cfg["data"]["external"]["dialects_revision"] == "ed3d69abb765fd304ccdcc646ec6ca3c49740d15"
    assert cfg["profiles"]["full_gpu"]["stress_n_windows"] == 6
    assert cfg["data"]["edacc"]["stratum_map"]["Irish English"] == "UK_British_Isles"
    assert cfg["data"]["stream"]["require_exact_cv27"] is True
    assert cfg["data"]["stream"]["allow_hf_fallback"] is False
    assert cfg["data"]["external"]["require_official_scorer_parity"] is True
    assert cfg["baselines"]["dmsuta"]["n_augmentations"] == 5
    assert cfg["baselines"]["dmsuta"]["conf_mult"] == pytest.approx(1.2)
    assert cfg["baselines"]["dmsuta"]["inf_seed"] == 10007
    assert cfg["baselines"]["dmsuta"]["implementation_status"] == "dmsuta_inspired_independent_reimplementation_no_official_code"
    assert cfg["dsg"]["multiplicity_rule"] == "nominal_uniform_bonferroni_allocation"
    assert cfg["dsg"]["formal_fwer_proven"] is False
    assert cfg["dsg"]["resampling_method"] == "unstratified_rejection"
    assert cfg["dsg"]["error_control_scope"] == "per_trajectory"
    assert cfg["dsg"]["research_cross_seed_scope"] == "cross_seed_experiment"
    assert cfg["dsg"]["n_bootstrap_gate"] == 200000
    assert cfg["dsg"]["n_bootstrap_cross_seed_sensitivity"] == 1000000
    assert clean_v2_text("hello ((unintelligible)) WORLD") == "hello world"


def test_official_suta_loss_and_episodic_vs_csuta_reset():
    # Custom blank_id=3 verifies non-hardcoded blank indexing
    logits = torch.full((1, 8, 8), -4.0)
    logits[0, :5, 3] = 6.0
    logits[0, 5:, 2] = 1.5
    loss_val, info = compute_official_suta_loss(logits, torch.tensor([8]), blank_id=3, non_blank=True, reweight_mcc=True)
    assert torch.isfinite(loss_val) and info["collapse"] is False
    assert info["n_non_blank_em_frames"] == 3

    # All-blank frames cleanly return collapse=True without NaN
    blank_logits = torch.full((1, 6, 8), -5.0)
    blank_logits[0, :, 3] = 5.0
    loss_b, info_b = compute_official_suta_loss(blank_logits, torch.tensor([6]), blank_id=3, non_blank=True)
    assert torch.isfinite(loss_b) and info_b["collapse"] is True

    torch.manual_seed(0)
    model_ep = _TinyV2CTC()
    proc = _DummyV2Proc()
    ep = EpisodicSUTARunner(model=model_ep, processor=proc, lr=1e-2, steps=3, blank_id=0)
    init_snap = {k: v.clone() for k, v in ep.init_weights.items()}
    x = torch.randn(1, 6, 16)
    _hyp, _ = ep.adapt_and_predict_single(x)
    # Episodic must restore init_weights & init_opt after decoding
    for n, p in model_ep.named_parameters():
        if n in init_snap:
            assert torch.allclose(p, init_snap[n], atol=0.0)
    assert len(ep.optimizer.state_dict()["state"]) == 0

    # CSUTA keeps updates continually across utterances
    model_cs = _TinyV2CTC()
    cs = CSUTAAdapter(model=model_cs, lr=1e-2, steps=1, blank_id=0)
    before = model_cs.proj.weight.clone()
    cs.step_utterance(x)
    assert cs.adapt_count == 1
    assert not torch.allclose(model_cs.proj.weight, before)


def test_dsuta_slow_lii_reset_zero_std_and_tier2_fast_steps():
    torch.manual_seed(1)
    model = _TinyV2CTC()
    proc = _DummyV2Proc()
    dsuta = DSUTAAdapter(
        model=model,
        processor=proc,
        lr=5e-3,
        buffer_size=5,
        fast_steps=3,
        domain_k=10,
        patience=2,
        z_threshold=2.0,
        blank_id=0,
    )
    x = torch.ones(1, 6, 16) * 0.25
    # First 4 steps buffer only -> no optimizer update
    for _ in range(4):
        st = dsuta.step_utterance(x)
        assert st["did_slow_update"] is False
    st5 = dsuta.step_utterance(x)
    assert st5["did_slow_update"] is True

    # Force domain construction complete at K=10 with zero std edge case + high incoming LII -> triggers patience=2 reset
    for _ in range(5):
        dsuta.step_utterance(x)
    assert dsuta.domain_weights is not None
    dsuta.stat_mu = 0.0
    dsuta.stat_std = 0.0  # Must not divide by zero
    # Make LII strongly positive by monkeypatching _compute_lii_list cleanly
    orig_lii = dsuta._compute_lii_list
    dsuta._compute_lii_list = lambda samples: [1.0 for _ in samples]
    for _ in range(5):
        res_p1 = dsuta.step_utterance(x)
    assert dsuta.fail_cnt == 1 and res_p1["did_reset"] is False
    for _ in range(5):
        res_p2 = dsuta.step_utterance(x)
    assert res_p2["did_reset"] is True
    assert len(dsuta.reset_steps) == 1
    assert dsuta.domain_weights is None
    dsuta._compute_lii_list = orig_lii

    # Tier 2 fast adaptation restores slow meta-weights cleanly after decoding
    meta_snap = {n: p.detach().clone() for n, p in model.named_parameters() if n in dsuta.trainable_names}
    _ = dsuta.adapt_and_predict_fast(x)
    for n, p in model.named_parameters():
        if n in meta_snap:
            assert torch.allclose(p, meta_snap[n], atol=0.0)


def test_awmc_and_dmsuta_bank_internal_consistency():
    """Verify internal consistency of AWMC and independent DMSUTA Eq. 1-5 reimplementation."""
    torch.manual_seed(2)
    m_aw = _TinyV2CTC()
    proc = _DummyV2Proc()
    aw = AWMCAdapter(m_aw, proc, lr=1e-3, ema_alpha=0.99, steps=1, blank_id=0)
    assert any("layer_norm" in n for n in aw.trainable_names)
    assert any(n.startswith("encoder.") and n.endswith(".bias") for n in aw.trainable_names)
    anchor_before = {k: v.clone() for k, v in aw.anchor_weights.items()}
    x = torch.randn(1, 6, 16)
    aw.step_utterance(x)
    for k, v in aw.anchor_weights.items():
        assert torch.allclose(v, anchor_before[k], atol=0.0)
    assert aw.ema_task_vector is not None

    # DMSUTA-inspired baseline: 5 named augmentations, conf_mult=1.2, Eq. 5 reset, zero-mutation inference
    m_dm = _TinyV2CTC()
    dm = DMSUTABankAdapter(m_dm, proc, bank_size=4, n_augmentations=5, conf_mult=1.2, lr=5e-3, ema_alpha=0.94, max_updates=2, inactivity_limit=1, aug_seed=7)
    assert dm.active_mask == [True, False, False, False]
    assert dm.conf_mult == pytest.approx(1.2)
    wave_2d = torch.sin(torch.linspace(0.0, 20.0, 16000)).unsqueeze(0)
    augs_2d = dm._augment_tensor(wave_2d)
    assert len(augs_2d) == 5
    for aug_w in augs_2d:
        assert aug_w.shape == wave_2d.shape and torch.isfinite(aug_w).all()
        assert not torch.allclose(aug_w, wave_2d, atol=1e-7)
    augs_3d = dm._augment_tensor(x)
    assert len(augs_3d) == 5 and all(a.shape == x.shape and torch.isfinite(a).all() for a in augs_3d)
    res_u = dm.step_utterance(x)
    assert sum(dm.update_counts) == 1
    sel_idx = res_u["selected_members"][0]
    assert dm.update_counts[sel_idx] == 1
    # Trigger Eq. 5 reset on max_updates > 2
    dm.update_counts[sel_idx] = 3
    dm.step_utterance(x)
    assert dm.resets_count >= 1

    # predict_bank_inference must leave bank weights, counts, resets, train_aug_rng, and caller model params untouched
    snap_state = copy.deepcopy(dm.get_mutable_state())
    pre_call_params = {k: p.detach().clone() for k, p in m_dm.named_parameters() if k in dm.trainable_names}
    _txt, picked = dm.predict_bank_inference(x, clip_id="test_utt_0")
    assert len(picked) >= 1
    after_state = dm.get_mutable_state()
    assert after_state["update_counts"] == snap_state["update_counts"]
    assert after_state["resets_count"] == snap_state["resets_count"]
    assert after_state["active_mask"] == snap_state["active_mask"]
    assert after_state["aug_rng_state"] == snap_state["aug_rng_state"]
    for k, p in m_dm.named_parameters():
        if k in pre_call_params:
            assert torch.equal(p, pre_call_params[k])
    for b0, b1 in zip(snap_state["bank_weights"], after_state["bank_weights"]):
        for k in b0:
            assert torch.allclose(b0[k], b1[k], atol=0.0)


def test_v2_dsg_15_hypotheses_ucb_checks_and_tail_stability():
    cfg_traj = V2DsgConfig(alpha_seq=0.05, n_windows=8, n_seeds_experiment=5, error_control_scope="per_trajectory", gate_mode="full_v2")
    assert cfg_traj.num_hypotheses_per_look(4) == 15
    assert cfg_traj.total_family_hypotheses(4) == 120
    assert abs(cfg_traj.adjusted_alpha_per_look(4) - (0.05 / 120.0)) < 1e-12
    assert abs(cfg_traj.ucb_percentile(4) - (100.0 * (1.0 - 0.05 / 120.0))) < 1e-8

    cfg_cross = V2DsgConfig(alpha_seq=0.05, n_windows=8, n_seeds_experiment=5, error_control_scope="cross_seed_experiment", gate_mode="full_v2")
    assert cfg_cross.total_family_hypotheses(4) == 600
    assert V2DsgConfig(gate_mode="wer_only", n_windows=8).num_hypotheses_per_look(4) == 2

    # Build 4-stratum Canary DataFrame where overall & disparity look safe in point estimate,
    # BUT worst stratum regresses > UCB limit (+2.00 pp) -> must fail closed on H11/H12!
    strata = ["ExpandingCircle_L2", "OuterCircle_English", "UK_British_Isles", "US_Mainstream"]
    rows_s, rows_c = [], []
    cid = 0
    for g in strata:
        for conv_k in range(4):
            conv_id = f"can_{g}_{conv_k}"
            for u in range(2):
                cid += 1
                ref_w = 20
                base_err = {"ExpandingCircle_L2": 10, "OuterCircle_English": 6, "UK_British_Isles": 4, "US_Mainstream": 2}[g]
                rows_s.append({"clip_id": f"c_{cid:03d}", "conv_id": conv_id, "speaker_id": f"{conv_id}_s", "stratum": g, "split": "canary", "subs": base_err, "dels": 0, "ins": 0, "ref_words": ref_w})
                # Make worst stratum worsen cleanly by 1 error while best improves slightly (point overall ~ neutral, UCB worst > +2.0 pp)
                c_err = base_err + (1 if g == "ExpandingCircle_L2" and conv_k in (0, 1) else 0)
                rows_c.append({"clip_id": f"c_{cid:03d}", "conv_id": conv_id, "speaker_id": f"{conv_id}_s", "stratum": g, "split": "canary", "subs": c_err, "dels": 0, "ins": 0, "ref_words": ref_w})

    sdf = pd.DataFrame(rows_s)
    cdf = pd.DataFrame(rows_c)
    gate_cfg = V2DsgConfig(n_bootstrap=2000, n_windows=8, gate_mode="full_v2")
    res = evaluate_v2_dsg_gate(sdf, sdf, cdf, cfg=gate_cfg)
    assert res["accepted"] is False
    assert res["multiplicity_rule"] == "nominal_uniform_bonferroni_allocation"
    assert res["formal_fwer_proven"] is False
    assert res["resampling_method"] == "unstratified_rejection"
    assert res["pass_flags"]["worst_vs_live"] is False
    assert any("H11_worst_vs_live" in r for r in res["rejection_reasons"])

    # Rarest-block sensitivity path and mixed-stratum detection also execute cleanly
    mixed_sdf = sdf.copy()
    mixed_cdf = cdf.copy()
    mixed_sdf.iloc[0, mixed_sdf.columns.get_loc("stratum")] = "OuterCircle_English"
    mixed_cdf.iloc[0, mixed_cdf.columns.get_loc("stratum")] = "OuterCircle_English"
    res_mixed = evaluate_v2_dsg_gate(mixed_sdf, mixed_sdf, mixed_cdf, cfg=gate_cfg)
    assert res_mixed["mixed_stratum_conversations"] >= 1
    res_rb = evaluate_v2_dsg_gate(
        sdf, sdf, cdf,
        cfg=V2DsgConfig(n_bootstrap=2000, n_windows=8, gate_mode="full_v2", resampling_method="rarest_block"),
    )
    assert res_rb["resampling_method"] == "rarest_block"
    assert res_rb["accepted"] is False

    # Stability trajectory check on synthetic DataFrames
    stab = assess_bootstrap_tail_stability(sdf, sdf, cdf, replicate_counts=(500, 1000, 2000), base_cfg=gate_cfg, seed=42)
    assert len(stab["trajectory"]) == 3
    assert stab["effective_canary_conversations"] == 16


def test_complete_atomic_rollback_all_mutable_states():
    torch.manual_seed(11)
    model = _TinyV2CTC()
    proc = _DummyV2Proc()
    adapter = DMSUTABankAdapter(model, proc, bank_size=3, lr=1e-2, aug_seed=99)
    scheduler = torch.optim.lr_scheduler.StepLR(adapter.optimizer, step_size=1, gamma=0.5)
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    ext_gen = np.random.default_rng(777)
    ctrl_state = {"eff_lr": 1e-2, "window": 1, "accepted_count": 2}

    # Prime AdamW moment estimates before capturing atomic snapshot
    x0 = torch.randn(1, 5, 16)
    adapter.step_utterance(x0)
    scheduler.step()

    random.seed(123)
    np.random.seed(123)
    snap = capture_atomic_state(
        model=model,
        trainable_names=adapter.trainable_names,
        optimizer=adapter.optimizer,
        scheduler=scheduler,
        controller_state=ctrl_state,
        adapter_obj=adapter,
        scaler=scaler,
        np_generator=ext_gen,
    )
    sha_before = compute_state_sha256(snap)
    expected_py = random.random()
    expected_np = float(np.random.random())
    expected_gen = float(ext_gen.random())
    expected_torch = float(torch.rand(1).item())
    expected_aug = float(adapter.aug_rng.random())

    # Mutate all domains (weights, AdamW moments, scheduler, scaler, bank/aug_rng, controller, all RNGs)
    adapter.step_utterance(x0 * 2.0)
    scheduler.step()
    scaler.load_state_dict({**scaler.state_dict(), "scale": 256.0, "_growth_tracker": 17})
    ctrl_state["eff_lr"] = 1e-5
    ctrl_state["accepted_count"] = 99
    _ = [random.random() for _ in range(5)]
    _ = np.random.random(5)
    _ = ext_gen.random(5)
    _ = torch.rand(5)
    _ = adapter.aug_rng.random(5)

    # Mutated state must produce a strictly different SHA-256 digest
    mutated_snap = capture_atomic_state(
        model=model, trainable_names=adapter.trainable_names, optimizer=adapter.optimizer,
        scheduler=scheduler, controller_state=ctrl_state, adapter_obj=adapter, scaler=scaler, np_generator=ext_gen,
    )
    assert compute_state_sha256(mutated_snap) != sha_before

    # Execute complete atomic rollback
    restore_atomic_state(
        snap,
        model=model,
        optimizer=adapter.optimizer,
        scheduler=scheduler,
        controller_target=ctrl_state,
        adapter_obj=adapter,
        scaler=scaler,
        np_generator=ext_gen,
        restore_rng=True,
    )

    # Reset random/numpy/torch/gen draws match bit-for-bit AND live state SHA-256 matches pre-update SHA-256
    post_restore_snap = capture_atomic_state(
        model=model, trainable_names=adapter.trainable_names, optimizer=adapter.optimizer,
        scheduler=scheduler, controller_state=ctrl_state, adapter_obj=adapter, scaler=scaler, np_generator=ext_gen,
    )
    assert compute_state_sha256(post_restore_snap) == sha_before
    for n, p in model.named_parameters():
        if n in snap.weights:
            assert torch.equal(p, snap.weights[n])
    assert scaler.state_dict() == snap.scaler_state
    assert scheduler.state_dict() == snap.scheduler_state
    assert ctrl_state == {"eff_lr": 1e-2, "window": 1, "accepted_count": 2}
    assert random.random() == expected_py
    assert float(np.random.random()) == expected_np
    assert float(ext_gen.random()) == expected_gen
    assert float(torch.rand(1).item()) == expected_torch
    assert float(adapter.aug_rng.random()) == expected_aug


def test_cuda_rng_capture_and_restore_fail_closed(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [])
    with pytest.raises(RuntimeError):
        capture_rng_state()

    dummy_a = torch.tensor([1, 2, 3], dtype=torch.uint8)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [dummy_a])
    snap = capture_rng_state()
    assert len(snap["torch_cuda"]) == 1 and torch.equal(snap["torch_cuda"][0], dummy_a)

    # Missing CUDA tensor when CUDA is available must fail closed
    bad_snap = dict(snap)
    bad_snap["torch_cuda"] = None
    with pytest.raises(RuntimeError):
        restore_rng_state(bad_snap)

    # Device count mismatch when restoring CUDA state must fail closed
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    with pytest.raises(RuntimeError):
        restore_rng_state(snap)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    # Driver/device error inside set_rng_state_all must raise RuntimeError, not swallow
    def _boom(_states):
        raise RuntimeError("cuda rng restore failure")

    monkeypatch.setattr(torch.cuda, "set_rng_state_all", _boom)
    with pytest.raises(RuntimeError):
        restore_rng_state(snap)

    # Valid restore path preserves exact cloned state list
    restored = []
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda states: restored.extend(states))
    restore_rng_state(snap)
    assert len(restored) == 1 and torch.equal(restored[0], dummy_a)


def test_architectural_heldout_firewall_and_counterfactual_isolation():
    strata = ["ExpandingCircle_L2", "OuterCircle_English", "UK_British_Isles", "US_Mainstream"]
    can_df = _make_edacc_fixture_df("canary_sentinel", "can", strata, n_convs_per_stratum=2)
    ho_clean = _make_edacc_fixture_df("test_heldout", "ho", strata, n_convs_per_stratum=2)
    ho_corrupt = ho_clean.copy()
    ho_corrupt["ref"] = "TOTALLY SCRAMBLED CORRUPT HELD OUT TRANSCRIPTS 999 ZZZ"

    stream_rows = []
    for w in (1, 2):
        for i in range(4):
            stream_rows.append({
                "clip_id": f"st_w{w}_{i}",
                "stratum": strata[i % 4],
                "split": "stream",
                "window": w,
                "duration_s": 0.2,
                "corpus_src": "cv27",
                "speaker_id": f"cv_spk_{w}_{i}",
                "waveform": np.linspace(0.1, 0.4, 16, dtype=np.float32) + 0.02 * w,
                "ref": "SHOULD BE STRIPPED",
            })
    stream_df = pd.DataFrame(stream_rows)

    # Architectural firewall tests
    with pytest.raises(PermissionError):
        UnlabelledStreamBatch(window_id=1, clips_df=stream_df[stream_df["window"] == 1])
    with pytest.raises(PermissionError):
        UnlabelledStreamBatch.from_manifest(ho_clean, window_id=1)
    with pytest.raises(PermissionError):
        CanaryEvalFrame(ho_clean)
    with pytest.raises(PermissionError):
        evaluate_v2_dsg_gate(ho_clean, ho_clean, ho_clean)
    with pytest.raises(PermissionError):
        run_v2_suite(allow_stage3b_execution=False)

    canary_frame = CanaryEvalFrame(can_df)
    vault_a = SealedHeldOutVault(ho_clean)
    vault_b = SealedHeldOutVault(ho_corrupt)
    canary_frame.assert_disjoint_from(vault_a)

    # Passing vault.unlabelled_eval_manifest() directly into CanaryEvalFrame or gate must fail closed
    with pytest.raises(PermissionError):
        CanaryEvalFrame(vault_a.unlabelled_eval_manifest(), require_refs=False)

    # Adversarial attacks: disguise Held-Out clip/conv IDs or offline_audit_only rows as split="canary"
    disguised_ho = ho_clean.copy()
    disguised_ho["split"] = "canary"
    with pytest.raises(PermissionError):
        evaluate_v2_dsg_gate(
            disguised_ho, disguised_ho, disguised_ho,
            forbidden_clip_ids=vault_a.clip_ids, forbidden_conv_ids=vault_a.conv_ids,
        )
    spoofed_audit = can_df.copy()
    spoofed_audit["offline_audit_only"] = True
    with pytest.raises(PermissionError):
        evaluate_v2_dsg_gate(spoofed_audit, spoofed_audit, spoofed_audit)

    cfg = load_v2_config()
    cfg["profiles"]["full_gpu"]["adapt_batch_size"] = 2
    proc = _DummyV2Proc()
    gate_cfg = V2DsgConfig(n_bootstrap=1000, n_windows=2, gate_mode="full_v2")

    # Passing labelled held-out transcripts into trajectories must fail closed
    with pytest.raises(PermissionError):
        run_v2_arm_trajectory(
            "static", cfg, stream_df=stream_df, canary_frame=canary_frame,
            heldout_unlabelled_manifest=ho_clean, model_and_processor=(_TinyV2CTC(), proc), eval_bs_override=4,
        )

    def _run_once(vault: SealedHeldOutVault) -> dict:
        torch.manual_seed(42)
        m0 = _TinyV2CTC()
        teacher = copy.deepcopy(m0)
        unlabelled_ho = vault.unlabelled_eval_manifest()
        assert "ref" not in unlabelled_ho.columns
        st_res = run_v2_arm_trajectory(
            "static", cfg, stream_df=stream_df, canary_frame=canary_frame,
            heldout_unlabelled_manifest=unlabelled_ho,
            model_and_processor=(copy.deepcopy(m0), proc), eval_bs_override=4,
        )
        out = run_v2_arm_trajectory(
            "ua_dsg_ctta", cfg, stream_df=stream_df, canary_frame=canary_frame,
            heldout_unlabelled_manifest=unlabelled_ho,
            static_canary_scored_df=st_res["canary_final_df"],
            static_heldout_pred_df=st_res["heldout_final_pred_df"],
            model_and_processor=(m0, proc), static_teacher_model=teacher,
            eval_bs_override=4, dsg_cfg_override=gate_cfg,
        )
        # No counterfactual label or Held-Out score exists during trajectory execution
        for wl in out["window_logs"]:
            assert "counterfactual_label" not in wl and "heldout_wer" not in wl
        deferred = evaluate_deferred_heldout_suite(
            vault, {"static": st_res, "ua_dsg_ctta": out}, strata=strata,
            n_bootstrap=500, n_bootstrap_counterfactual=200, seed=42,
        )
        assert deferred["deferred_scoring_only"] is True
        return {"traj": out, "cf_df": deferred["counterfactual_tables"]["ua_dsg_ctta"]}

    r_clean = _run_once(vault_a)
    r_corr = _run_once(vault_b)

    # Gate decisions & adapted weights MUST be invariant to corrupting Held-Out transcripts
    assert [l["accepted"] for l in r_clean["traj"]["window_logs"]] == [l["accepted"] for l in r_corr["traj"]["window_logs"]]
    assert [l["rejection_reason"] for l in r_clean["traj"]["window_logs"]] == [l["rejection_reason"] for l in r_corr["traj"]["window_logs"]]
    for p1, p2 in zip(r_clean["traj"]["model"].parameters(), r_corr["traj"]["model"].parameters()):
        assert torch.equal(p1, p2)
    # Only deferred offline Held-Out scores reflect vault transcript change
    assert not r_clean["cf_df"]["heldout_wer"].equals(r_corr["cf_df"]["heldout_wer"])


def test_v2_statistics_probabilities_ni_duality_holm_and_usefulness():
    strata = ["A", "B"]
    rows_b, rows_a = [], []
    cid = 0
    for g in strata:
        n_c = 1 if g == "A" else 6  # Test unstratified rejection (stratum A occasionally absent)
        for c in range(n_c):
            cid += 1
            rows_b.append({"clip_id": f"x_{cid}", "conv_id": f"cv_{cid}", "speaker_id": f"sp_{cid}", "stratum": g, "subs": 5, "dels": 0, "ins": 0, "ref_words": 50})
            rows_a.append({"clip_id": f"x_{cid}", "conv_id": f"cv_{cid}", "speaker_id": f"sp_{cid}", "stratum": g, "subs": 5 + (1 if (g == "B" and c < 2) else 0), "dels": 0, "ins": 0, "ref_words": 50})

    df_b = pd.DataFrame(rows_b)
    df_a = pd.DataFrame(rows_a)
    res = summarize_v2_paired_contrast(
        df_a, df_b, "cand", "static", strata=strata, n_bootstrap=4000, seed=42,
        non_inferiority_margin=NI_MARGIN_DEFAULT, is_primary_non_inferiority=True,
        include_rarest_block_sensitivity=True, include_speaker_sensitivity=True,
    )
    ov = res["overall_wer_diff"]
    # Explicit terminology separation & exact bootstrap diagnostic accounting
    assert res["resampling_method"] == "unstratified_rejection"
    assert res["valid_draws_retained"] == 4000
    assert (
        res["total_proposed_draws"]
        == res["invalid_missing_stratum_draws"] + res["valid_draws_retained"] + res["extra_valid_draws_discarded"]
    )
    assert res["invalid_missing_stratum_draws"] > 0
    assert res["invalid_rejection_rate"] == pytest.approx(res["invalid_missing_stratum_draws"] / res["total_proposed_draws"])
    assert res["unused_valid_draw_fraction"] == pytest.approx(res["extra_valid_draws_discarded"] / res["total_proposed_draws"])
    assert res["bootstrap_rejection_rate"] == pytest.approx(res["invalid_rejection_rate"])
    assert "ci_95_basic" in ov and "ci_95_bca" in ov and "ci_95_centered" not in ov
    assert "p_two_sided_cluster_t" in ov and "p_two_sided_centered_hall_wilson" in ov
    assert "boot_prob_exceeds_ni_margin" in ov and "p_non_inferiority" not in ov
    assert "ni_p_value_cluster_t" in ov and "ni_ucb_975_bca" in ov
    assert ov["non_inferior_at_alpha_025"] == ((ov["ni_ucb_975_bca"] < NI_MARGIN_DEFAULT) and (ov["ni_p_value_cluster_t"] < 0.025))
    assert "rarest_block_sensitivity" in res

    # Zero-missing-stratum case (e.g. single large stratum) must keep invalid_rejection_rate == 0.0 even if extra valid draws exist
    bal_b = df_b.assign(stratum="ALL")
    bal_a = df_a.assign(stratum="ALL")
    bal_res = summarize_v2_paired_contrast(bal_a, bal_b, "cand", "static", strata=["ALL"], n_bootstrap=333, seed=42)
    assert bal_res["invalid_missing_stratum_draws"] == 0
    assert bal_res["invalid_rejection_rate"] == 0.0
    assert bal_res["extra_valid_draws_discarded"] > 0
    assert bal_res["unused_valid_draw_fraction"] > 0.0

    # Non-significance != non-inferiority: verify margin too tight yields non_inferior=False even if p_two_sided >= 0.05
    tight = summarize_v2_paired_contrast(
        df_a, df_b, "cand", "static", strata=strata, n_bootstrap=4000, seed=42, non_inferiority_margin=0.001,
    )
    assert tight["overall_wer_diff"]["p_two_sided"] > 0.05
    assert tight["overall_wer_diff"]["non_inferior_at_alpha_025"] is False

    # Holm-Bonferroni monotonicity
    hb = apply_holm_bonferroni({"h1": 0.01, "h2": 0.03, "h3": 0.20})
    assert hb["h1"]["holm_adjusted_p"] == pytest.approx(0.03)
    assert hb["h2"]["holm_adjusted_p"] == pytest.approx(0.06)
    assert hb["h1"]["reject_at_alpha"] is True
    assert hb["h2"]["reject_at_alpha"] is False

    # Gate usefulness classifications + multi-seed clip count averaging
    assert classify_gate_usefulness(True, -0.01, -0.02, -0.001)["usefulness_label"] == "useful_accept"
    assert classify_gate_usefulness(True, +0.01, -0.002, +0.02)["usefulness_label"] == "uncertain_regression"
    assert classify_gate_usefulness(True, +0.02, +0.005, +0.03)["usefulness_label"] == "confirmed_false_safe_accept"
    assert classify_gate_usefulness(False, +0.02, +0.005, +0.03)["usefulness_label"] == "useful_rejection"
    assert classify_gate_usefulness(False, -0.02, -0.03, -0.005)["usefulness_label"] == "missed_gain_rejection"

    avg = aggregate_multi_seed_clip_counts({42: df_b, 101: df_a})
    assert len(avg) == len(df_b)
    assert (avg["subs"] >= df_b["subs"]).all()


def test_apptek_connected_components_and_sealed_inference_guards():
    # Two calls sharing speaker s1/s2 form 1 component; triad across 2 calls forms 1 component; separate call forms 3rd
    seg_rows = [
        {"clip_id": "seg1", "call_id": "c1", "speaker_id": "s1,s2", "accent": "en-US_General", "ref": "hello world"},
        {"clip_id": "seg2", "call_id": "c2", "speaker_id": "s1,s2", "accent": "en-US_General", "ref": "good morning"},
        {"clip_id": "seg3", "call_id": "c3", "speaker_id": "s3,s4", "accent": "en-GB", "ref": "tea time"},
        {"clip_id": "seg4", "call_id": "c4", "speaker_id": "s4,s5", "accent": "en-GB", "ref": "cup of tea"},
        {"clip_id": "seg5", "call_id": "c5", "speaker_id": "s6,s7", "accent": "en-IN", "ref": "thank you"},
    ]
    df_seg, comp_sum = build_apptek_connected_components(pd.DataFrame(seg_rows))
    assert comp_sum["total_calls"] == 5
    assert comp_sum["total_components"] == 3
    assert comp_sum["any_single_accent_confirmatory"] is False
    assert df_seg.set_index("clip_id").loc["seg1", "conv_id"] == df_seg.set_index("clip_id").loc["seg2", "conv_id"]
    assert df_seg.set_index("clip_id").loc["seg3", "conv_id"] == df_seg.set_index("clip_id").loc["seg4", "conv_id"]

    hyps = {r["clip_id"]: r["ref"] for r in seg_rows}
    scored, _ = score_apptek_segments_df(df_seg, hyps)

    # Architectural guards forbid tier2 arms, training mode, or trainable params on AppTek sealed evaluation
    m = _TinyV2CTC()
    m.train()
    with pytest.raises(PermissionError):
        assert_model_frozen_for_sealed_eval(m, "ua_dsg_ctta")
    m.eval()
    with pytest.raises(PermissionError):
        assert_model_frozen_for_sealed_eval(m, "ua_dsg_ctta")  # requires_grad=True still enabled
    with pytest.raises(PermissionError):
        summarize_apptek_sealed_evaluation({"static": scored, "tier2_episodic_suta": scored})
    with pytest.raises(PermissionError):
        run_v2_tier2_reference_arm("tier2_episodic_suta", m, _DummyV2Proc(), df_seg)

    freeze_model_for_sealed_eval(m)
    res_app = summarize_apptek_sealed_evaluation(
        {"static": scored, "ua_dsg_ctta": scored}, models_by_arm={"static": m, "ua_dsg_ctta": m}, n_bootstrap=500
    )
    assert res_app["cluster_unit"] == "connected_component"
    assert res_app["total_components"] == 3
    assert res_app["descriptive_per_accent"]["en-GB"]["underpowered_descriptive_only"] is True

    # Westbrook strictly separates by corpus_src
    wb = pd.concat([
        scored.assign(corpus_src="vctk", clip_id=lambda d: "v_" + d["clip_id"]),
        scored.assign(corpus_src="voxpopuli", clip_id=lambda d: "x_" + d["clip_id"]),
    ], ignore_index=True)
    wb_sum = summarize_westbrook_by_corpus({"static": wb, "ua_dsg_ctta": wb}, n_bootstrap=500)
    assert wb_sum["pooling_across_corpora_allowed"] is False
    assert set(wb_sum["corpora"].keys()) == {"vctk", "voxpopuli"}


def test_all_9_plus_2_arms_end_to_end_synthetic_smoke():
    """End-to-end synthetic fixture smoke verification across all 9 Tier 0/1 arms and 2 Tier 2 refs."""
    strata = ["ExpandingCircle_L2", "OuterCircle_English", "UK_British_Isles", "US_Mainstream"]
    can_df = _make_edacc_fixture_df("canary_sentinel", "can2", strata, n_convs_per_stratum=2)
    ho_df = _make_edacc_fixture_df("test_heldout", "ho2", strata, n_convs_per_stratum=2)
    stream_rows = []
    for w in (1, 2):
        for i in range(4):
            stream_rows.append({
                "clip_id": f"s2_w{w}_{i}",
                "stratum": strata[i % 4],
                "split": "stream",
                "window": w,
                "duration_s": 0.2,
                "corpus_src": "cv27",
                "speaker_id": f"s2_spk_{w}_{i}",
                "waveform": np.linspace(0.1, 0.35, 16, dtype=np.float32) + 0.01 * i,
            })
    stream_df = pd.DataFrame(stream_rows)
    canary_frame = CanaryEvalFrame(can_df)
    vault = SealedHeldOutVault(ho_df)
    unlabelled_ho = vault.unlabelled_eval_manifest()

    cfg = load_v2_config()
    cfg["profiles"]["full_gpu"]["adapt_batch_size"] = 2
    cfg["baselines"]["dmsuta"]["bank_size"] = 2
    cfg["baselines"]["dmsuta"]["n_augmentations"] = 2
    cfg["baselines"]["dsuta"]["domain_k"] = 4
    gate_cfg = V2DsgConfig(n_bootstrap=400, n_windows=2, gate_mode="full_v2")
    wer_cfg = V2DsgConfig(n_bootstrap=400, n_windows=2, gate_mode="wer_only")

    torch.manual_seed(42)
    base_model = _TinyV2CTC()
    proc = _DummyV2Proc()
    st_res = run_v2_arm_trajectory(
        "static", cfg, stream_df=stream_df, canary_frame=canary_frame,
        heldout_unlabelled_manifest=unlabelled_ho,
        model_and_processor=(copy.deepcopy(base_model), proc), eval_bs_override=4,
    )
    arm_trajectories = {"static": st_res}
    dsuta_slow_adapter = None

    for arm_id in list(ARM_MANIFEST.keys()):
        if arm_id == "static":
            continue
        cur_gate = wer_cfg if arm_id == "ua_wer_gate" else gate_cfg
        res = run_v2_arm_trajectory(
            arm_id,
            cfg,
            stream_df=stream_df,
            canary_frame=canary_frame,
            heldout_unlabelled_manifest=unlabelled_ho,
            static_canary_scored_df=st_res["canary_final_df"],
            static_heldout_pred_df=st_res["heldout_final_pred_df"],
            model_and_processor=(copy.deepcopy(base_model), proc),
            static_teacher_model=copy.deepcopy(base_model),
            eval_bs_override=4,
            dsg_cfg_override=cur_gate,
        )
        assert len(res["window_logs"]) == 2
        assert all("counterfactual_label" not in wl for wl in res["window_logs"])
        arm_trajectories[arm_id] = res
        if arm_id == "dsuta_slow":
            dsuta_slow_adapter = res["adapter_obj"]

    assert len(arm_trajectories) == 9
    t2_ep = run_v2_tier2_reference_arm(
        "tier2_episodic_suta", copy.deepcopy(base_model), proc, unlabelled_ho, episodic_steps=2
    )
    t2_ds = run_v2_tier2_reference_arm(
        "tier2_dsuta_full", dsuta_slow_adapter.model, proc, unlabelled_ho,
        dsuta_slow_adapter=dsuta_slow_adapter, fast_steps=2,
    )
    assert t2_ep["uses_test_clip_backprop"] is True and t2_ds["uses_test_clip_backprop"] is True

    deferred = evaluate_deferred_heldout_suite(
        vault,
        arm_trajectories,
        strata=strata,
        tier2_trajectories={"tier2_episodic_suta": t2_ep, "tier2_dsuta_full": t2_ds},
        n_bootstrap=300,
        n_bootstrap_counterfactual=200,
        seed=42,
    )
    assert deferred["deferred_scoring_only"] is True
    assert len(deferred["scored_arms"]) == 9
    assert len(deferred["usefulness_summaries"]) == 8
    comp = deferred["primary_comparisons"]
    assert comp["primary_non_inferiority_comparison"] == "UA_DSG_vs_Static"
    assert "UA_DSG_vs_Static" in comp["non_inferiority_vs_static"]
    assert len(comp["pairwise_comparisons"]) == 6
    repro = collect_reproducibility_manifest(cfg)
    assert repro["arm_manifest_counts"]["tier0_1_comparable_arms"] == 9
    assert repro["arm_manifest_counts"]["tier2_separate_references"] == 2


def test_gate_numerical_indeterminacy_fail_closed():
    """Verify borderline nominal passes inside mc_indeterminacy_tol fail closed deterministically."""
    strata = ["A", "B"]
    rows_s, rows_c = [], []
    cid = 0
    for g in strata:
        for k in range(3):
            cid += 1
            rows_s.append({"clip_id": f"c{cid}", "conv_id": f"cv{cid}", "speaker_id": f"s{cid}", "stratum": g, "split": "canary", "subs": 5, "dels": 0, "ins": 0, "ref_words": 100})
            rows_c.append({"clip_id": f"c{cid}", "conv_id": f"cv{cid}", "speaker_id": f"s{cid}", "stratum": g, "split": "canary", "subs": 5, "dels": 0, "ins": 0, "ref_words": 100})
    sdf = pd.DataFrame(rows_s)
    cdf = pd.DataFrame(rows_c)
    # Identical counts -> ucb_a = 0.0; set margin_vs_static = 0.0001 < mc_indeterminacy_tol = 0.0002 -> borderline must fail closed
    cfg_border = V2DsgConfig(n_bootstrap=2000, n_windows=8, gate_mode="wer_only", margin_vs_static=0.0001, mc_indeterminacy_tol=0.0002)
    res = evaluate_v2_dsg_gate(sdf, sdf, cdf, cfg=cfg_border, strata=strata)
    assert res["indeterminacy_triggered"] is True
    assert res["indeterminacy_rejected"] is True
    assert res["accepted"] is False
    assert any("MC_NUMERICAL_INDETERMINACY" in r for r in res["rejection_reasons"])


def test_apptek_official_score_py_differential_parity_and_fail_closed():
    """Verify AppTek scorer matches Whisper EnglishTextNormalizer + official word_mappings and fails closed without them."""
    import jiwer
    from whisper.normalizers import EnglishTextNormalizer

    word_map, sha = load_official_apptek_word_mappings()
    assert len(word_map) >= 350 and len(sha) == 64

    df_seg, _ = build_apptek_connected_components(pd.DataFrame([
        {"clip_id": "t1", "call_id": "c1", "speaker_id": "s1,s2", "accent": "en-US_General", "ref": "Wait, wor~ 05:30 p.m. ohh 453 122 okay"},
    ]))
    hyp_str = "Wait it's oh 5 30 pm huh 453 122 okay"
    scored, meta = score_apptek_segments_df(df_seg, {"t1": hyp_str}, require_official_scorer_parity=True)
    assert meta["official_whisper_parity"] is True
    assert meta["word_mappings_loaded"] is True
    assert meta["word_mapping_count"] == len(word_map)

    # Compute exact reference AppTek score.py logic directly for differential comparison
    norm = EnglishTextNormalizer()
    ref_s = norm(jiwer.SubstituteRegexes({r"\b(\w+)~(?=\W|$)": ""}).process_string("Wait, wor~ 05:30 p.m. ohh 453 122 okay"))
    pred_s = norm(jiwer.SubstituteWords({"oh": ""}).process_string(hyp_str))
    import re
    ref_s = re.sub(r"\b\d+(?:\s+\d+)+\b", lambda m: m.group(0).replace(" ", ""), ref_s)
    pred_s = re.sub(r"\b\d+(?:\s+\d+)+\b", lambda m: m.group(0).replace(" ", ""), pred_s)
    tr = jiwer.Compose([jiwer.ToLowerCase(), jiwer.RemovePunctuation(), jiwer.RemoveMultipleSpaces(), jiwer.Strip(), jiwer.SubstituteWords(word_map), jiwer.ReduceToListOfListOfWords()])
    expected = jiwer.process_words([ref_s], [pred_s], reference_transform=tr, hypothesis_transform=tr)
    assert int(scored["subs"].iloc[0]) == int(expected.substitutions)
    assert int(scored["dels"].iloc[0]) == int(expected.deletions)
    assert int(scored["ins"].iloc[0]) == int(expected.insertions)
    assert int(scored["ref_words"].iloc[0]) == int(expected.hits + expected.substitutions + expected.deletions)

    # Empty word_map must fail closed when require_official_scorer_parity=True
    with pytest.raises(RuntimeError):
        score_apptek_segments_df(df_seg, {"t1": hyp_str}, word_dict_to_map={}, require_official_scorer_parity=True)


def test_ni_operating_characteristics_bounds():
    oc = compute_ni_operating_characteristics([0.05, 0.15, 0.30], n_conv=21, margin_pp=0.50)
    assert oc["max_tolerable_se_at_delta0_normal_pp"] == pytest.approx(0.2551067, rel=1e-4)
    assert oc["rows"][0]["passes_delta0_under_normal"] is True
    assert oc["rows"][2]["passes_delta0_under_normal"] is False
    assert oc["rows"][0]["power_noncentral_t_exact"]["delta_+0.50_pp"] == pytest.approx(0.025, rel=1e-4)
    assert oc["rows"][0]["power_noncentral_t_exact"]["delta_+0.00_pp"] > oc["rows"][1]["power_noncentral_t_exact"]["delta_+0.00_pp"]
    assert "power_normal_z_approx" in oc["rows"][0]


class _TinyWaveform2DCTC(torch.nn.Module):
    """Minimal 2D waveform CTC fixture testing STFT/time-shift/distortion + parameter restoration."""

    def __init__(self, vocab: int = 8, d_model: int = 16, pad_token_id: int = 0):
        super().__init__()
        self.config = type("Cfg", (), {"pad_token_id": pad_token_id})()
        self.conv = torch.nn.Conv1d(1, d_model, kernel_size=160, stride=160)
        self.encoder = torch.nn.Module()
        self.encoder.layers = torch.nn.ModuleList(
            [torch.nn.ModuleDict({"lin": torch.nn.Linear(d_model, d_model), "layer_norm": torch.nn.LayerNorm(d_model)})]
        )
        self.head = torch.nn.Linear(d_model, vocab)

    def forward(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None):
        x = self.conv(input_values.unsqueeze(1)).transpose(1, 2)  # (B, T, D)
        blk = self.encoder.layers[0]
        x = blk["layer_norm"](blk["lin"](x))
        return type("Out", (), {"logits": self.head(x)})()

    def _get_feat_extract_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        return torch.clamp(input_lengths // 160, min=1)


def test_dmsuta_inference_isolation_varied_lengths_and_trajectory_invariance():
    torch.manual_seed(123)
    proc = _DummyV2Proc()
    m1 = _TinyWaveform2DCTC()
    dm = DMSUTABankAdapter(m1, proc, bank_size=4, n_augmentations=5, conf_mult=1.2, var_mult=6.0, aug_seed=17, inf_seed=10007)

    # Activate and diverge slot 1 so model parameters must be restored carefully after scoring multiple bank slots
    w_adapt = torch.sin(torch.linspace(0.0, 12.0, 1600)).unsqueeze(0)
    dm.step_utterance(w_adapt)
    snap_rng_before = copy.deepcopy(dm.train_aug_rng.bit_generator.state)
    snap_bank_before = copy.deepcopy(dm.get_mutable_state())

    # Inject distinct sentinel caller weights on shared model
    with torch.no_grad():
        for k, p in m1.named_parameters():
            if k in dm.trainable_names:
                p.add_(0.25)
    caller_snap = {k: p.detach().clone() for k, p in m1.named_parameters() if k in dm.trainable_names}

    # Varied-length 2D audio inference calls (Canary short + Held-Out long + None clip_id)
    w_short = torch.sin(torch.linspace(0.0, 15.0, 3200)).unsqueeze(0)
    w_long = torch.cos(torch.linspace(0.0, 40.0, 16000)).unsqueeze(0)
    det_short_a = dm.predict_bank_inference(w_short, clip_id="can_short_01", return_details=True)
    det_long = dm.predict_bank_inference(w_long, clip_id="ho_long_99", return_details=True)
    det_short_b = dm.predict_bank_inference(w_short, clip_id="can_short_01", return_details=True)
    _ = dm.predict_bank_inference(w_short)

    # Training RNG and mutable bank state must remain bit-exact invariant; caller model weights must be restored
    assert dm.train_aug_rng.bit_generator.state == snap_rng_before
    after_bank = dm.get_mutable_state()
    assert after_bank["update_counts"] == snap_bank_before["update_counts"]
    assert after_bank["inactivity_counts"] == snap_bank_before["inactivity_counts"]
    assert after_bank["active_mask"] == snap_bank_before["active_mask"]
    assert after_bank["aug_rng_state"] == snap_bank_before["aug_rng_state"]
    for k, p in m1.named_parameters():
        if k in caller_snap:
            assert torch.equal(p, caller_snap[k])

    # Per-clip deterministic ensemble inference & ensemble-derived metrics
    assert det_short_a["metrics_source"] == "ensemble_mean_probs"
    assert torch.allclose(det_short_a["mean_probs"], det_short_b["mean_probs"], atol=0.0)
    p_valid = det_long["mean_probs"][0].clamp_min(1e-12)
    expected_ent = float(-(p_valid * p_valid.log()).sum(dim=-1).mean().item())
    assert det_long["mean_entropy"] == pytest.approx(expected_ent, rel=1e-6)

    # Freezing shared model for sealed external evaluation still passes after DMSUTA inference
    freeze_model_for_sealed_eval(m1)
    assert_model_frozen_for_sealed_eval(m1, "dmsuta_bank")
    ext_df = pd.DataFrame([
        {"clip_id": "app_1", "stratum": "NorthAmerica", "split": "apptek_shortform", "waveform": w_short.squeeze(0).numpy()},
    ])
    # Evaluate 2D frozen tensor through direct _TinyWaveform2DCTC call via return_details already verified; ensure frozen stays frozen
    _ = dm.predict_bank_inference(w_short, clip_id="app_1", return_details=True)
    assert_model_frozen_for_sealed_eval(m1, "dmsuta_bank")

    # Full two-trajectory invariance test: Held-Out inference calls inserted vs omitted
    torch.manual_seed(99)
    base_a = _TinyWaveform2DCTC()
    base_b = copy.deepcopy(base_a)
    dm_with_ho = DMSUTABankAdapter(base_a, proc, bank_size=4, n_augmentations=5, conf_mult=1.2, aug_seed=42, inf_seed=10007)
    dm_no_ho = DMSUTABankAdapter(base_b, proc, bank_size=4, n_augmentations=5, conf_mult=1.2, aug_seed=42, inf_seed=10007)

    s1 = torch.sin(torch.linspace(0.0, 22.0, 4800)).unsqueeze(0)
    s2 = torch.cos(torch.linspace(0.0, 31.0, 6400)).unsqueeze(0)
    step1_a = dm_with_ho.step_utterance(s1)
    step1_b = dm_no_ho.step_utterance(s1)
    assert step1_a == step1_b

    # Only dm_with_ho runs extra varied-length Held-Out + Canary inference between adaptation steps
    for k_idx, length in enumerate((2400, 5120, 9600, 16000)):
        w_ho = torch.linspace(-0.2, 0.3, length, dtype=torch.float32).unsqueeze(0)
        dm_with_ho.predict_bank_inference(w_ho, clip_id=f"ho_extra_{k_idx}", return_details=True)
    dm_no_ho.predict_bank_inference(w_short, clip_id="can_only_0", return_details=True)

    step2_a = dm_with_ho.step_utterance(s2)
    step2_b = dm_no_ho.step_utterance(s2)
    assert step2_a["selected_members"] == step2_b["selected_members"]
    assert dm_with_ho.update_counts == dm_no_ho.update_counts
    assert dm_with_ho.inactivity_counts == dm_no_ho.inactivity_counts
    assert dm_with_ho.active_mask == dm_no_ho.active_mask
    assert dm_with_ho.get_mutable_state()["aug_rng_state"] == dm_no_ho.get_mutable_state()["aug_rng_state"]
    for bw_a, bw_b in zip(dm_with_ho.bank_weights, dm_no_ho.bank_weights):
        for k in bw_a:
            assert torch.equal(bw_a[k], bw_b[k])


def test_stage3b_runner_dry_run_end_to_end_and_deferred_guard(tmp_path):
    with pytest.raises(PermissionError):
        run_v2_suite(allow_stage3b_execution=False, dry_run=False, output_dir_override=tmp_path / "blocked")

    res = run_v2_suite(allow_stage3b_execution=False, dry_run=True, output_dir_override=tmp_path)
    assert res["status"] == "dry_run_completed"
    assert res["execution_mode"] == "dry_run_fixture"
    assert res["seeds_completed"] == [42, 101, 202, 303, 404]
    assert len(res["tier0_1_arms_completed"]) == 9
    assert set(res["tier2_references_completed"]) == {"tier2_episodic_suta", "tier2_dsuta_full"}

    # Canonical files and strictly deferred logs across all 5 seeds, stress, external benchmarks
    for rel in (
        "frozen_experiment_v2.yaml",
        "git_commit.txt",
        "reproducibility_manifest.json",
        "edacc_inventory.json",
        "suite_summary_v2.json",
        "experiment_receipt.json",
        "acoustic_stress/stress_summary_v2.json",
        "acoustic_stress/stress_ua_dsg_ctta_test_history.csv",
        "acoustic_stress/stress_ua_dsg_ctta_counterfactual_cand_test.csv",
        "external/apptek_shortform_76comp_summary.json",
        "external/westbrook_by_corpus_summary.json",
        "external/english_dialects_summary.json",
    ):
        assert (tmp_path / rel).is_file(), f"Missing Stage 3B artifact: {rel}"

    for seed in (42, 101, 202, 303, 404):
        sdir = tmp_path / f"seed_{seed}"
        assert (sdir / "static_sentinel.csv").is_file()
        assert (sdir / "ua_dsg_ctta_sentinel_history.csv").is_file()
        assert (sdir / "ua_dsg_ctta_test_history.csv").is_file()
        assert (sdir / "ua_dsg_ctta_counterfactual_cand_test.csv").is_file()
        assert (sdir / "seed_results_v2.json").is_file()
        wl_df = pd.read_csv(sdir / "ua_dsg_ctta_window_logs.csv")
        assert "counterfactual_label" not in wl_df.columns and "heldout_wer" not in wl_df.columns

    suite = json.loads((tmp_path / "suite_summary_v2.json").read_text(encoding="utf-8"))
    assert suite["deferred_scoring_verified"] is True
    assert suite["gate_horizons"] == {
        "primary_n_windows": 8,
        "primary_total_hypotheses_per_trajectory": 120,
        "stress_n_windows": 6,
        "stress_total_hypotheses_per_trajectory": 90,
    }
    lc = suite["retained_model_lifecycle"]
    assert lc["primary_external_seed"] == 42
    assert all(v == [] for v in lc["trajectories_retained_model_keys"].values())
    assert lc["stress_retained_model_keys"] == []
    assert lc["post_external_checkpoints_released"] is True
    assert lc["deferred_eval_uses_compact_predictions_only"] is True
    assert suite["pooled_multi_seed"]["primary_non_inferiority_comparison"] == "UA_DSG_vs_Static"
    assert suite["external_benchmarks"]["apptek_summary"]["inference_only_sealed"] is True
    assert "tier2_episodic_suta" not in suite["external_benchmarks"]["apptek_summary"]["contrasts_vs_reference"]
    assert set(suite["external_benchmarks"]["westbrook_summary"]["corpora"].keys()) == {"vctk", "voxpopuli"}
    assert suite["external_benchmarks"]["english_dialects_summary"]["pooled_with_edacc_allowed"] is False

    receipt = json.loads((tmp_path / "experiment_receipt.json").read_text(encoding="utf-8"))
    assert receipt["deferred_scoring_verified"] is True
    assert len(receipt["model_provenance"]["weight_sha256"]) == 64
    assert receipt["model_provenance"]["revision"] == "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
    assert receipt["gate_horizons"] == suite["gate_horizons"]
    assert len(receipt["pinned_revisions"]) == 5
    ds_prov = receipt["dataset_provenance"]
    assert len(ds_prov["edacc"]["canary_audio_content_sha256"]) == 64
    assert len(ds_prov["edacc"]["heldout_audio_content_sha256"]) == 64
    assert len(ds_prov["acoustic_stress"]["audio_content_sha256"]) == 64
    assert len(ds_prov["apptek"]["audio_content_sha256"]) == 64
    assert len(ds_prov["westbrook"]["audio_content_sha256"]) == 64
    assert len(ds_prov["english_dialects"]["audio_content_sha256"]) == 64
    assert all(len(v["audio_content_sha256"]) == 64 for v in ds_prov["cv27_streams"].values())
    assert receipt["artifact_count"] >= 25
    for rel_p, expected_sha in receipt["artifact_sha256"].items():
        actual_sha = hashlib.sha256((tmp_path / rel_p).read_bytes()).hexdigest()
        assert actual_sha == expected_sha


def test_provenance_fail_closed_and_revision_passing(monkeypatch):
    for bad_rev in (None, "", "main", "latest", "HEAD", "1234abcd"):
        with pytest.raises(ValueError):
            validate_immutable_revision(bad_rev, label="test_repo")
        with pytest.raises(ValueError):
            load_v2_wav2vec2_asr("facebook/wav2vec2-base-960h", bad_rev)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        load_official_apptek_word_mappings(revision="main")

    cfg = copy.deepcopy(load_v2_config())
    revs = validate_v2_provenance_config(cfg)
    assert len(revs) == 5
    bad_cfg = copy.deepcopy(cfg)
    bad_cfg["data"]["edacc"]["revision"] = "main"
    with pytest.raises(ValueError):
        validate_v2_provenance_config(bad_cfg)

    seen_calls: list[tuple[str, str, str | None]] = []

    class _FakeProcCls:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            seen_calls.append(("processor", str(model_id), kwargs.get("revision")))
            return _DummyV2Proc()

    class _FakeModelCls:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            seen_calls.append(("model", str(model_id), kwargs.get("revision")))
            return _TinyV2CTC()

    import ua_dsg_ctta.v2.provenance as prov_mod

    monkeypatch.setattr(prov_mod, "Wav2Vec2Processor", _FakeProcCls)
    monkeypatch.setattr(prov_mod, "Wav2Vec2ForCTC", _FakeModelCls)
    target_rev = "22aad52d435eb6dbaf354bdad9b0da84ce7d6156"
    m, p, info = load_v2_wav2vec2_asr("facebook/wav2vec2-base-960h", target_rev, device="cpu", local_files_only=True)
    assert seen_calls == [
        ("processor", "facebook/wav2vec2-base-960h", target_rev),
        ("model", "facebook/wav2vec2-base-960h", target_rev),
    ]
    assert info["revision"] == target_rev
    assert len(info["weight_sha256"]) == 64
    assert len(compute_model_weight_sha256(m)) == 64 and p is not None


def test_stress_6_window_vs_primary_8_window_gate_horizons():
    cfg_primary = V2DsgConfig(n_windows=8, gate_mode="full_v2")
    cfg_stress = V2DsgConfig(n_windows=6, gate_mode="full_v2")
    assert cfg_primary.total_family_hypotheses(4) == 120
    assert cfg_stress.total_family_hypotheses(4) == 90
    assert cfg_primary.adjusted_alpha_per_look(4) == pytest.approx(0.05 / 120.0)
    assert cfg_stress.adjusted_alpha_per_look(4) == pytest.approx(0.05 / 90.0)

    df = _make_edacc_fixture_df("canary_sentinel", "hor", ["A", "B", "C", "D"], n_convs_per_stratum=2)
    df["subs"] = 1
    df["dels"] = 0
    df["ins"] = 0
    df["ref_words"] = 20
    res_p = evaluate_v2_dsg_gate(df, df, df, cfg=V2DsgConfig(n_windows=8, n_bootstrap=500, gate_mode="full_v2"))
    res_s = evaluate_v2_dsg_gate(df, df, df, cfg=V2DsgConfig(n_windows=6, n_bootstrap=500, gate_mode="full_v2"))
    assert res_p["n_windows"] == 8 and res_p["total_family_hypotheses"] == 120
    assert res_s["n_windows"] == 6 and res_s["total_family_hypotheses"] == 90
    assert res_p["ucb_percentile"] > res_s["ucb_percentile"]


def test_bootstrap_underfill_fail_closed_and_accounting_cases():
    # (1) Normal success + (2) conservation accounting (invalid vs extra unused valid draws)
    rows_b, rows_a = [], []
    cid = 0
    for g, n_c in (("A", 1), ("B", 6)):
        for k in range(n_c):
            cid += 1
            rows_b.append({"clip_id": f"u_{cid}", "conv_id": f"ucv_{cid}", "speaker_id": f"sp_{cid}", "stratum": g, "subs": 2, "dels": 0, "ins": 0, "ref_words": 20})
            rows_a.append({"clip_id": f"u_{cid}", "conv_id": f"ucv_{cid}", "speaker_id": f"sp_{cid}", "stratum": g, "subs": 2 + (1 if (g == "B" and k == 0) else 0), "dels": 0, "ins": 0, "ref_words": 20})
    df_b, df_a = pd.DataFrame(rows_b), pd.DataFrame(rows_a)
    ok = _unstratified_rejection_conv_bootstrap(df_a, df_b, "cand", "ref", ["A", "B"], n_bootstrap=500, seed=42, max_attempts_factor=20)
    assert ok["valid_draws_retained"] == 500
    assert ok["total_proposed_draws"] == (
        ok["invalid_missing_stratum_draws"] + ok["valid_draws_retained"] + ok["extra_valid_draws_discarded"]
    )
    assert ok["invalid_missing_stratum_draws"] > 0 and ok["invalid_rejection_rate"] > 0.0

    # (3) Zero valid draws (one stratum has 0 reference words across all clusters -> impossible to populate)
    df_zero_b = df_b.copy()
    df_zero_b.loc[df_zero_b["stratum"] == "A", "ref_words"] = 0
    with pytest.raises(RuntimeError, match="collected only 0/"):
        _unstratified_rejection_conv_bootstrap(df_a, df_zero_b, "cand", "ref", ["A", "B"], n_bootstrap=200, seed=42, max_attempts_factor=1)

    # (4) Partial collection under proposal budget (0 < collected < n_bootstrap -> must fail closed, never return partial)
    rows_pb, rows_pa = [], []
    cid = 0
    for g, n_c in (("A", 1), ("B", 25)):
        for _ in range(n_c):
            cid += 1
            rows_pb.append({"clip_id": f"p_{cid}", "conv_id": f"pcv_{cid}", "speaker_id": f"psp_{cid}", "stratum": g, "subs": 2, "dels": 0, "ins": 0, "ref_words": 20})
            rows_pa.append({"clip_id": f"p_{cid}", "conv_id": f"pcv_{cid}", "speaker_id": f"psp_{cid}", "stratum": g, "subs": 3 if g == "B" else 2, "dels": 0, "ins": 0, "ref_words": 20})
    with pytest.raises(RuntimeError, match="underfilled"):
        _unstratified_rejection_conv_bootstrap(
            pd.DataFrame(rows_pa), pd.DataFrame(rows_pb), "cand", "ref", ["A", "B"],
            n_bootstrap=3000, seed=42, max_attempts_factor=1,
        )


def test_compact_deferred_evaluation_works_without_model_objects():
    strata = ["A", "B"]
    ho_df = _make_edacc_fixture_df("test_heldout", "cmp", strata, n_convs_per_stratum=2)
    vault = SealedHeldOutVault(ho_df)
    unlabelled_ho = vault.unlabelled_eval_manifest()
    pred_df = unlabelled_ho[["clip_id", "stratum", "conv_id", "speaker_id"]].copy()
    pred_df["hyp"] = "hello word"

    fake_traj_with_model = {
        "arm_id": "static",
        "accepted_windows": 0,
        "total_windows": 1,
        "canary_final_df": ho_df.head(1),
        "heldout_final_pred_df": pred_df,
        "pre_rollback_cand_preds": {1: pred_df},
        "window_logs": [{"window": 1, "accepted": True, "rejection_reason": ""}],
        "model": _TinyV2CTC(),
        "adapter_obj": object(),
    }
    compact_st = _compact_trajectory_for_deferred_eval(fake_traj_with_model)
    compact_ad = _compact_trajectory_for_deferred_eval({**fake_traj_with_model, "arm_id": "ua_dsg_ctta"})
    assert "model" not in compact_st and "adapter_obj" not in compact_st
    assert "model" not in compact_ad and "adapter_obj" not in compact_ad

    out = evaluate_deferred_heldout_suite(
        vault,
        {"static": compact_st, "ua_dsg_ctta": compact_ad},
        strata=strata,
        n_bootstrap=200,
        n_bootstrap_counterfactual=100,
        seed=42,
    )
    assert out["deferred_scoring_only"] is True
    assert set(out["scored_arms"].keys()) == {"static", "ua_dsg_ctta"}


def test_hf_audio_decode_false_path_bytes_missing_and_dialects_loader(tmp_path, monkeypatch):
    # Case 1: path-backed Audio(decode=False) with bytes=None (stereo 22.05kHz wav -> mono 16kHz float32)
    t_path = tmp_path / "dialect_stereo.wav"
    t_arr = np.column_stack([
        0.2 * np.sin(np.linspace(0.0, 20.0, 44100, dtype=np.float32)),
        0.4 * np.sin(np.linspace(0.0, 20.0, 44100, dtype=np.float32)),
    ])
    sf.write(str(t_path), t_arr, 22050)
    arr_from_path, orig_sr, dur_p = decode_v2_hf_audio_entry({"bytes": None, "path": str(t_path)}, target_sr=16000)
    assert orig_sr == 22050 and dur_p == pytest.approx(2.0, abs=0.01)
    assert arr_from_path.ndim == 1 and abs(len(arr_from_path) - 32000) <= 20

    # Case 2: embedded bytes Audio(decode=False)
    buf = io.BytesIO()
    mono_src = 0.25 * np.cos(np.linspace(0.0, 15.0, 24000, dtype=np.float32))
    sf.write(buf, mono_src, 16000, format="WAV")
    arr_from_bytes, orig_sr_b, dur_b = decode_v2_hf_audio_entry({"bytes": buf.getvalue(), "path": None}, target_sr=16000)
    assert orig_sr_b == 16000 and dur_b == pytest.approx(1.5, abs=0.01)
    assert np.allclose(arr_from_bytes, mono_src, atol=1e-3)

    # Case 3: missing both bytes and path OR nonexistent path must fail closed
    with pytest.raises(ValueError, match="neither embedded 'bytes' nor a valid 'path'"):
        decode_v2_hf_audio_entry({"bytes": None, "path": None})
    with pytest.raises(FileNotFoundError):
        decode_v2_hf_audio_entry({"bytes": None, "path": str(tmp_path / "does_not_exist.wav")})

    # End-to-end load_dialects_v2_df test covering both path-backed (bytes=None) and bytes-backed rows
    class _FakeDS:
        def __init__(self, rows):
            self._rows = rows

        def cast_column(self, col, _feature):
            assert col == "audio"
            return self

        def __len__(self):
            return len(self._rows)

        def __getitem__(self, idx):
            return self._rows[idx]

    fake_rows = [
        {"line_id": "001", "speaker_id": "spk1", "text": "hello dialect world path", "audio": {"bytes": None, "path": str(t_path)}},
        {"line_id": "002", "speaker_id": "spk2", "text": "hello dialect world bytes", "audio": {"bytes": buf.getvalue(), "path": None}},
    ]
    import datasets

    monkeypatch.setattr(datasets, "load_dataset", lambda repo, sub, split, revision: _FakeDS(fake_rows))
    cfg = copy.deepcopy(load_v2_config())
    df_dial, dial_meta = load_dialects_v2_df(
        cfg, configs_subset=["irish_male"], max_per_config=10, seed=42, cache_root=tmp_path / "hf_cache"
    )
    assert len(df_dial) == 2
    assert dial_meta["revision"] == cfg["data"]["external"]["dialects_revision"]
    assert len(dial_meta["audio_content_sha256"]) == 64
    for p_str in df_dial["filepath"]:
        assert Path(p_str).parent.name == cfg["data"]["external"]["dialects_revision"]
        assert Path(p_str).with_suffix(".prov.json").is_file()


def test_revision_and_source_hashed_waveform_caches_prevent_stale_reuse(tmp_path):
    rev_old = "a" * 40
    rev_new = "b" * 40
    w_old = np.full(1600, 0.11, dtype=np.float32)
    w_new = np.full(1600, 0.77, dtype=np.float32)

    # Case 4a: Existing cache entry under rev_old must NEVER satisfy rev_new
    arr_a, path_a, sha_a, st_a = load_or_populate_hf_v2_waveform(
        dataset_slug="edacc", revision=rev_old, clip_id="clip_01", loader_fn=lambda: w_old, cache_root=tmp_path
    )
    arr_b, path_b, sha_b, st_b = load_or_populate_hf_v2_waveform(
        dataset_slug="edacc", revision=rev_new, clip_id="clip_01", loader_fn=lambda: w_new, cache_root=tmp_path
    )
    assert st_a == "miss" and st_b == "miss"
    assert path_a != path_b and sha_a != sha_b
    assert path_a == get_v2_revision_cache_path("edacc", rev_old, "clip_01", cache_root=tmp_path)
    assert np.allclose(arr_b, w_new) and not np.allclose(arr_b, arr_a)

    # Case 4b: Stale .npy placed in rev_new dir without valid matching rev_new sidecar must be rejected & regenerated
    stale_path = get_v2_revision_cache_path("edacc", rev_new, "clip_tamper", cache_root=tmp_path)
    stale_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(stale_path), w_old)
    stale_path.with_suffix(".prov.json").write_text(
        json.dumps({"source": "edacc", "revision": rev_old, "clip_id": "clip_tamper", "npy_sha256": "0" * 64}),
        encoding="utf-8",
    )
    arr_fixed, _, _, st_fixed = load_or_populate_hf_v2_waveform(
        dataset_slug="edacc", revision=rev_new, clip_id="clip_tamper", loader_fn=lambda: w_new, cache_root=tmp_path
    )
    assert st_fixed == "regenerated_mismatch"
    assert np.allclose(arr_fixed, w_new)

    # Case 5: Local CV27/stress cache whose underlying source file changes on disk must regenerate cleanly
    src_wav = tmp_path / "cv27_clip_01.wav"
    sig_v1 = 0.1 * np.sin(np.linspace(0.0, 10.0, 1600, dtype=np.float32))
    sf.write(str(src_wav), sig_v1, 16000)

    w1, npy_loc, m1 = load_v2_source_hashed_waveform("cv27_clip_01", src_wav, source_tag="cv27_stream", cache_root=tmp_path / "local")
    assert m1["cache_status"] == "miss"
    _, _, m1_hit = load_v2_source_hashed_waveform("cv27_clip_01", src_wav, source_tag="cv27_stream", cache_root=tmp_path / "local")
    assert m1_hit["cache_status"] == "hit"

    # Mutate underlying source WAV file -> cache must reject old npy & regenerate
    sig_v2 = 0.8 * np.cos(np.linspace(0.0, 25.0, 1600, dtype=np.float32))
    sf.write(str(src_wav), sig_v2, 16000)
    w2, npy_loc2, m2 = load_v2_source_hashed_waveform("cv27_clip_01", src_wav, source_tag="cv27_stream", cache_root=tmp_path / "local")
    assert npy_loc2 == npy_loc
    assert m2["cache_status"] == "regenerated_stale_source"
    assert m2["source_sha256"] != m1["source_sha256"]
    assert m2["npy_sha256"] != m1["npy_sha256"]
    assert np.allclose(w2, sig_v2, atol=1e-3) and not np.allclose(w2, w1, atol=1e-2)
    h1 = compute_audio_collection_sha256([("cv27_clip_01", m1["source_sha256"], m1["npy_sha256"])])
    h2 = compute_audio_collection_sha256([("cv27_clip_01", m2["source_sha256"], m2["npy_sha256"])])
    assert h1 != h2


def test_cv27_manifest_cache_integrity_and_soundfile_mp3(tmp_path, monkeypatch):
    import ua_dsg_ctta.v2.provenance as prov_mod

    cfg = copy.deepcopy(load_v2_config())
    sf_info = validate_v2_soundfile_mp3_support(cfg)
    assert sf_info["mp3_supported"] is True

    cv27_dir = tmp_path / "cv27_mp3s"
    cv27_dir.mkdir(parents=True, exist_ok=True)
    empty_exposed_csv = tmp_path / "empty_manifest.csv"
    empty_refs_csv = tmp_path / "empty_refs.csv"
    pd.DataFrame({"split": ["other"], "clip_id": ["unused"]}).to_csv(empty_exposed_csv, index=False)
    pd.DataFrame({"speaker_id": ["unused"], "corpus_src": ["other"]}).to_csv(empty_refs_csv, index=False)

    cfg["data"]["stream"]["local_cv27_dir"] = str(cv27_dir)
    cfg["data"]["stream"]["exclude_exposed_manifest"] = str(empty_exposed_csv)
    cfg["data"]["edacc"]["exclude_exposed_refs"] = str(empty_refs_csv)
    cfg["profiles"]["full_gpu"]["n_windows"] = 1
    cfg["profiles"]["full_gpu"]["clips_per_window"] = 2

    orig_freqs = {"cv27_mp3_01": 220.0, "cv27_mp3_02": 330.0}
    t_axis = np.linspace(0.0, 1.5, 24000, endpoint=False, dtype=np.float32)
    for cid, freq in orig_freqs.items():
        sig = 0.25 * np.sin(2.0 * np.pi * freq * t_axis).astype(np.float32)
        sf.write(str(cv27_dir / f"{cid}.mp3"), sig, 16000, format="MP3")

    run_dir = tmp_path / "run_out"
    cache_root = tmp_path / "cache_v2"
    vcache = V2ValidationCache()

    # 1. Build manifest on real MP3s; second call with unchanged files accepts cache
    df1, meta1 = build_v2_unlabelled_stream_manifest(
        cfg, "full_gpu", run_dir, stream_seed=42, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert meta1["cache_status"] == "built"
    assert len(df1) == 2

    # Confirm cache hit avoids redundant source/NPY SHA-256 passes beyond the single validation pass
    sha_calls: list[Path] = []
    orig_sha_fn = prov_mod.sha256_file

    def _counting_sha(p):
        sha_calls.append(Path(p))
        return orig_sha_fn(p)

    monkeypatch.setattr(prov_mod, "sha256_file", _counting_sha)
    df2, meta2 = build_v2_unlabelled_stream_manifest(
        cfg, "full_gpu", run_dir, stream_seed=42, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert meta2["cache_status"] == "hit"
    assert meta2["audio_content_sha256"] == meta1["audio_content_sha256"]
    assert df2["clip_id"].tolist() == df1["clip_id"].tolist()
    assert df2["source_sha256"].tolist() == df1["source_sha256"].tolist()
    # 1 exposed manifest csv + 1 stream csv + 2 source mp3s + 2 cached npys = 6 total hashes (no duplicate audio/csv hashing)
    assert len(sha_calls) == 6
    assert len(sha_calls) == len(set(p.resolve() for p in sha_calls))
    monkeypatch.undo()

    # 2. Mutate original source MP3 on disk -> next call with use_cache=True rejects cache & rebuilds
    first_row = df1.iloc[0].to_dict()
    mutated_mp3 = Path(first_row["source_path"])
    old_npy_arr = np.load(str(first_row["filepath"])).astype(np.float32)
    new_sig = 0.35 * np.cos(2.0 * np.pi * 660.0 * t_axis).astype(np.float32)
    sf.write(str(mutated_mp3), new_sig, 16000, format="MP3")

    df3, meta3 = build_v2_unlabelled_stream_manifest(
        cfg, "full_gpu", run_dir, stream_seed=42, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    # Pool inventory SHA-256 validates all eligible source MP3s upfront before row checks
    assert meta3["cache_status"] == "rebuilt_eligible_pool_inventory_mismatch"
    assert meta3["audio_content_sha256"] != meta1["audio_content_sha256"]
    row3 = df3.loc[df3["clip_id"] == first_row["clip_id"]].iloc[0].to_dict()
    assert row3["source_sha256"] != first_row["source_sha256"]
    assert row3["npy_sha256"] != first_row["npy_sha256"]
    new_npy_arr = np.load(str(row3["filepath"])).astype(np.float32)
    assert not np.allclose(new_npy_arr, old_npy_arr, atol=1e-2)

    # 3. Corrupt cached NPY while source remains unchanged -> rejected and NPY regenerated from source MP3
    npy_p = Path(row3["filepath"])
    np.save(str(npy_p), np.zeros(24000, dtype=np.float32))
    df4, meta4 = build_v2_unlabelled_stream_manifest(
        cfg, "full_gpu", run_dir, stream_seed=42, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert meta4["cache_status"] == "rebuilt_npy_sha256_mismatch"
    row4 = df4.loc[df4["clip_id"] == first_row["clip_id"]].iloc[0].to_dict()
    assert row4["npy_sha256"] == row3["npy_sha256"]
    regen_arr = np.load(str(npy_p)).astype(np.float32)
    assert np.allclose(regen_arr, new_npy_arr, atol=1e-5)

    # 4. Tamper .prov.json sidecar (wrong source_tag) -> cached entry rejected & sidecar restored
    sidecar_p = npy_p.with_suffix(".prov.json")
    sc_data = json.loads(sidecar_p.read_text(encoding="utf-8"))
    sc_data["source_tag"] = "tampered_tag"
    sidecar_p.write_text(json.dumps(sc_data, indent=2), encoding="utf-8")
    _, meta5 = build_v2_unlabelled_stream_manifest(
        cfg, "full_gpu", run_dir, stream_seed=42, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert meta5["cache_status"] == "rebuilt_sidecar_mismatch"
    restored_sc = json.loads(sidecar_p.read_text(encoding="utf-8"))
    assert restored_sc["source_tag"] == "cv27_stream"
    assert restored_sc["npy_sha256"] == row3["npy_sha256"]

    # 5. Tamper manifest metadata collection digest -> cached manifest rejected & digest restored
    meta_p = run_dir / "stream_metadata_seed42.json"
    meta_tampered = json.loads(meta_p.read_text(encoding="utf-8"))
    meta_tampered["audio_content_sha256"] = "f" * 64
    meta_p.write_text(json.dumps(meta_tampered, indent=2), encoding="utf-8")
    _, meta6 = build_v2_unlabelled_stream_manifest(
        cfg, "full_gpu", run_dir, stream_seed=42, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert meta6["cache_status"] == "rebuilt_audio_content_digest_mismatch"
    assert meta6["audio_content_sha256"] == meta3["audio_content_sha256"]

    # Fail-closed SoundFile MP3 check when libsndfile lacks MP3 codec OR exact version mismatches
    monkeypatch.setattr(prov_mod.sf, "__version__", "0.13.1")
    with pytest.raises(RuntimeError, match="SoundFile MP3 support check failed"):
        validate_v2_soundfile_mp3_support(cfg)
    monkeypatch.undo()
    monkeypatch.setattr(prov_mod.sf, "available_formats", lambda: {"WAV": "WAV"})
    with pytest.raises(RuntimeError, match="SoundFile MP3 support check failed"):
        validate_v2_soundfile_mp3_support(cfg)


def test_edacc_cached_partition_integrity_rejects_csv_inventory_and_npy_tampering(tmp_path, monkeypatch):
    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq
    import ua_dsg_ctta.v2.provenance as prov_mod

    cfg = copy.deepcopy(load_v2_config())
    empty_exposed_csv = tmp_path / "empty_manifest.csv"
    empty_refs_csv = tmp_path / "empty_refs.csv"
    pd.DataFrame({"split": ["other"], "clip_id": ["unused"]}).to_csv(empty_exposed_csv, index=False)
    pd.DataFrame({"speaker_id": ["unused"], "corpus_src": ["other"]}).to_csv(empty_refs_csv, index=False)
    cfg["data"]["stream"]["exclude_exposed_manifest"] = str(empty_exposed_csv)
    cfg["data"]["edacc"]["exclude_exposed_refs"] = str(empty_refs_csv)
    cfg["profiles"]["full_gpu"]["sentinel_max_clips"] = 8
    cfg["profiles"]["full_gpu"]["test_max_clips"] = 8

    # Build tiny synthetic EDACC shard (2 conversations x 2 speakers x 4 utterances)
    shard_path = tmp_path / "edacc_test_shard.parquet"
    meta_rows = []
    audio_col = []
    t_axis = np.linspace(0.0, 1.5, 24000, endpoint=False, dtype=np.float32)
    row_idx = 0
    for accent_lbl, conv_prefix in (("Mainstream US English", "C10"), ("Mainstream US English", "C11")):
        for spk_suffix in ("A", "B"):
            spk_id = f"{conv_prefix}-{spk_suffix}"
            for _ in range(4):
                freq = 180.0 + 30.0 * row_idx
                sig = 0.2 * np.sin(2.0 * np.pi * freq * t_axis).astype(np.float32)
                buf = io.BytesIO()
                sf.write(buf, sig, 16000, format="WAV")
                audio_col.append({"bytes": buf.getvalue(), "path": None})
                meta_rows.append({
                    "speaker": spk_id,
                    "speaker_id": spk_id,
                    "conv_id": conv_prefix,
                    "clip_id": f"edacc_test_{spk_id}_{row_idx}",
                    "text": f"clean test transcript utterance {row_idx}",
                    "accent": accent_lbl,
                    "raw_accent": accent_lbl,
                    "gender": "F",
                    "l1": "English",
                    "hf_split": "test",
                    "shard": "data/test-00000-of-00001.parquet",
                    "shard_row": row_idx,
                })
                row_idx += 1

    pq.write_table(pa.table({"audio": audio_col}), str(shard_path))
    raw_ed_df = pd.DataFrame(meta_rows)

    fetch_calls = {"meta": 0, "download": 0}

    def _fake_meta(repo_id, revision, *, cache_path=None, use_cache=True):
        fetch_calls["meta"] += 1
        return raw_ed_df.copy()

    def _fake_download(repo_id, filename, repo_type="dataset", revision=None):
        assert revision == cfg["data"]["edacc"]["revision"]
        fetch_calls["download"] += 1
        return str(shard_path)

    monkeypatch.setattr(prov_mod, "fetch_edacc_v2_metadata_inventory", _fake_meta)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fake_download)

    run_dir = tmp_path / "edacc_run"
    cache_root = tmp_path / "edacc_cache"
    vcache = V2ValidationCache()
    rev = cfg["data"]["edacc"]["revision"]

    s1, t1, inv1 = build_edacc_v2_partitions(
        cfg, "full_gpu", run_dir, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert inv1["cache_status"] == "built"
    assert fetch_calls["meta"] == 1 and fetch_calls["download"] == 2
    assert len(s1) > 0 and len(t1) > 0

    # Unchanged second call hits cache without re-fetching metadata or parquet shards
    s2, t2, inv2 = build_edacc_v2_partitions(
        cfg, "full_gpu", run_dir, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert inv2["cache_status"] == "hit"
    assert fetch_calls["meta"] == 1 and fetch_calls["download"] == 2
    assert s2["clip_id"].tolist() == s1["clip_id"].tolist()
    assert t2["clip_id"].tolist() == t1["clip_id"].tolist()

    # Reject if cached CSV is altered (without modifying NPY or inventory digests)
    sent_csv = run_dir / f"edacc_canary_sentinel_{rev[:12]}.csv"
    tampered_csv = pd.read_csv(sent_csv)
    tampered_csv.loc[0, "real_ref"] = "tampered transcript"
    tampered_csv.to_csv(sent_csv, index=False)
    s3, _, inv3 = build_edacc_v2_partitions(
        cfg, "full_gpu", run_dir, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert inv3["cache_status"] == "rebuilt_csv_digest_mismatch"
    assert s3.loc[0, "real_ref"] == s1.loc[0, "real_ref"]

    # Reject if inventory digest is altered
    inv_json = run_dir / "edacc_inventory.json"
    tampered_inv = json.loads(inv_json.read_text(encoding="utf-8"))
    tampered_inv["heldout_audio_content_sha256"] = "e" * 64
    inv_json.write_text(json.dumps(tampered_inv, indent=2), encoding="utf-8")
    _, _, inv4 = build_edacc_v2_partitions(
        cfg, "full_gpu", run_dir, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert inv4["cache_status"] == "rebuilt_collection_digest_mismatch"

    # Reject if referenced EDACC NPY file is modified on disk -> re-fetches from pinned shard & restores NPY
    dl_before = fetch_calls["download"]
    target_npy = Path(str(s1.iloc[0]["filepath"]))
    orig_arr = np.load(str(target_npy)).astype(np.float32)
    np.save(str(target_npy), np.zeros_like(orig_arr))
    _, _, inv5 = build_edacc_v2_partitions(
        cfg, "full_gpu", run_dir, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert inv5["cache_status"] == "rebuilt_canary_npy_hash_mismatch"
    assert fetch_calls["download"] > dl_before
    assert np.allclose(np.load(str(target_npy)), orig_arr, atol=1e-5)


def test_runner_waveform_mem_cache_binds_source_and_npy_hashes(tmp_path):
    cfg = copy.deepcopy(load_v2_config())
    repro = collect_reproducibility_manifest(cfg)
    assert repro["environment"]["mp3_supported"] is True
    assert repro["environment"]["required_soundfile_version"] == "0.14.0"
    assert repro["environment"]["require_exact_soundfile_version"] is True
    assert "requirements_v2.txt" in repro["file_sha256"]
    assert len(repro["environment"]["soundfile"]) > 0
    assert len(repro["environment"]["libsndfile"]) > 0

    w_a = np.full(32, 0.12, dtype=np.float32)
    w_b = np.full(32, 0.88, dtype=np.float32)
    pa = tmp_path / "a.npy"
    pb = tmp_path / "b.npy"
    np.save(str(pa), w_a)
    np.save(str(pb), w_b)
    sa = hashlib.sha256(pa.read_bytes()).hexdigest()
    sb = hashlib.sha256(pb.read_bytes()).hexdigest()

    mem_cache: dict[str, np.ndarray] = {}
    proc = _DummyV2Proc()
    df_a = pd.DataFrame([{"clip_id": "same_cid", "filepath": str(pa), "source_sha256": "src_a", "npy_sha256": sa}])
    df_b = pd.DataFrame([{"clip_id": "same_cid", "filepath": str(pb), "source_sha256": "src_b", "npy_sha256": sb}])

    iv_a, _ = _load_batch_tensors(df_a, proc, "cpu", mem_cache)
    iv_b, _ = _load_batch_tensors(df_b, proc, "cpu", mem_cache)
    assert len(mem_cache) == 2
    assert torch.allclose(iv_a[0, :, 0], torch.full((32,), 0.12))
    assert torch.allclose(iv_b[0, :, 0], torch.full((32,), 0.88))


def test_cache_config_identity_window_layout_and_cv27_dir_switching(tmp_path):
    from ua_dsg_ctta.data import sha256_file as data_sha256_file

    cfg = copy.deepcopy(load_v2_config())
    empty_exposed_csv = tmp_path / "empty_manifest.csv"
    empty_refs_csv = tmp_path / "empty_refs.csv"
    pd.DataFrame({"split": ["other"], "clip_id": ["unused"]}).to_csv(empty_exposed_csv, index=False)
    pd.DataFrame({"speaker_id": ["unused"], "corpus_src": ["other"]}).to_csv(empty_refs_csv, index=False)

    cv27_dir_a = tmp_path / "cv27_a"
    cv27_dir_b = tmp_path / "cv27_b"
    cv27_dir_a.mkdir(parents=True, exist_ok=True)
    cv27_dir_b.mkdir(parents=True, exist_ok=True)
    t_axis = np.linspace(0.0, 1.5, 24000, endpoint=False, dtype=np.float32)
    for idx in range(4):
        sf.write(str(cv27_dir_a / f"dira_{idx:02d}.mp3"), 0.25 * np.sin(2.0 * np.pi * (200.0 + 40.0 * idx) * t_axis), 16000, format="MP3")
        sf.write(str(cv27_dir_b / f"dirb_{idx:02d}.mp3"), 0.25 * np.cos(2.0 * np.pi * (300.0 + 50.0 * idx) * t_axis), 16000, format="MP3")

    cfg["data"]["stream"]["local_cv27_dir"] = str(cv27_dir_a)
    cfg["data"]["stream"]["exclude_exposed_manifest"] = str(empty_exposed_csv)
    cfg["data"]["edacc"]["exclude_exposed_refs"] = str(empty_refs_csv)
    cfg["profiles"]["full_gpu"]["n_windows"] = 2
    cfg["profiles"]["full_gpu"]["clips_per_window"] = 2

    run_dir = tmp_path / "cv27_cfg_run"
    cache_root = tmp_path / "cv27_cfg_cache"
    vcache = V2ValidationCache()

    df1, meta1 = build_v2_unlabelled_stream_manifest(
        cfg, "full_gpu", run_dir, stream_seed=42, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert meta1["cache_status"] == "built"
    assert df1["window"].value_counts().to_dict() == {1: 2, 2: 2}

    # 1. Change n_windows / clips_per_window keeping product constant (2x2 -> 1x4): must rebuild!
    cfg["profiles"]["full_gpu"]["n_windows"] = 1
    cfg["profiles"]["full_gpu"]["clips_per_window"] = 4
    df2, meta2 = build_v2_unlabelled_stream_manifest(
        cfg, "full_gpu", run_dir, stream_seed=42, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert meta2["cache_status"] == "rebuilt_config_digest_mismatch"
    assert df2["window"].value_counts().to_dict() == {1: 4}

    # 2. Tamper CSV window distribution manually keeping same config digest/product -> window_distribution_mismatch!
    cfg["profiles"]["full_gpu"]["n_windows"] = 2
    cfg["profiles"]["full_gpu"]["clips_per_window"] = 2
    df_2x2, meta_2x2 = build_v2_unlabelled_stream_manifest(
        cfg, "full_gpu", run_dir, stream_seed=42, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert meta_2x2["cache_status"] == "rebuilt_config_digest_mismatch"
    stream_csv = run_dir / "stream_manifest_seed42.csv"
    meta_json = run_dir / "stream_metadata_seed42.json"
    tampered_win_df = df_2x2.copy()
    tampered_win_df["window"] = [1, 1, 1, 2]
    tampered_win_df.to_csv(stream_csv, index=False)
    m_obj = json.loads(meta_json.read_text(encoding="utf-8"))
    m_obj["manifest_sha256"] = data_sha256_file(stream_csv)
    meta_json.write_text(json.dumps(m_obj, indent=2), encoding="utf-8")
    df_win_fix, meta_win_fix = build_v2_unlabelled_stream_manifest(
        cfg, "full_gpu", run_dir, stream_seed=42, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert meta_win_fix["cache_status"] == "rebuilt_window_distribution_mismatch"
    assert df_win_fix["window"].value_counts().to_dict() == {1: 2, 2: 2}

    # 3. Switch CV27 directory (while old dir_a still exists on disk!) -> must reject & load from dir_b
    cfg["data"]["stream"]["local_cv27_dir"] = str(cv27_dir_b)
    df_dirb, meta_dirb = build_v2_unlabelled_stream_manifest(
        cfg, "full_gpu", run_dir, stream_seed=42, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    # Changing to dir_b with different clips alters the eligible pool inventory checked upfront
    assert meta_dirb["cache_status"] == "rebuilt_eligible_pool_inventory_mismatch"
    assert meta_dirb["resolved_cv27_dir"] == str(cv27_dir_b.resolve())
    assert all(Path(sp).resolve().parent == cv27_dir_b.resolve() for sp in df_dirb["source_path"])


def test_edacc_cache_rejects_profile_selection_and_exposed_refs_changes(tmp_path, monkeypatch):
    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq
    import ua_dsg_ctta.v2.provenance as prov_mod

    cfg = copy.deepcopy(load_v2_config())
    empty_exposed_csv = tmp_path / "empty_manifest.csv"
    empty_refs_csv = tmp_path / "empty_refs.csv"
    pd.DataFrame({"split": ["other"], "clip_id": ["unused"]}).to_csv(empty_exposed_csv, index=False)
    pd.DataFrame({"speaker_id": ["unused"], "corpus_src": ["other"]}).to_csv(empty_refs_csv, index=False)
    cfg["data"]["stream"]["exclude_exposed_manifest"] = str(empty_exposed_csv)
    cfg["data"]["edacc"]["exclude_exposed_refs"] = str(empty_refs_csv)
    cfg["profiles"]["full_gpu"]["sentinel_max_clips"] = 8
    cfg["profiles"]["full_gpu"]["test_max_clips"] = 8

    shard_path = tmp_path / "edacc_cfg_shard.parquet"
    meta_rows, audio_col = [], []
    t_axis = np.linspace(0.0, 1.5, 24000, endpoint=False, dtype=np.float32)
    row_idx = 0
    for conv_prefix in ("C20", "C21", "C22", "C23"):
        for spk_suffix in ("A", "B"):
            spk_id = f"{conv_prefix}-{spk_suffix}"
            for _ in range(2):
                sig = 0.2 * np.sin(2.0 * np.pi * (200.0 + 20.0 * row_idx) * t_axis).astype(np.float32)
                buf = io.BytesIO()
                sf.write(buf, sig, 16000, format="WAV")
                audio_col.append({"bytes": buf.getvalue(), "path": None})
                meta_rows.append({
                    "speaker": spk_id,
                    "speaker_id": spk_id,
                    "conv_id": conv_prefix,
                    "clip_id": f"edcfg_{spk_id}_{row_idx}",
                    "text": f"alpha beta gamma delta {row_idx}",
                    "accent": "Mainstream US English",
                    "raw_accent": "Mainstream US English",
                    "gender": "F",
                    "l1": "English",
                    "hf_split": "test",
                    "shard": "data/test-00000-of-00001.parquet",
                    "shard_row": row_idx,
                })
                row_idx += 1

    pq.write_table(pa.table({"audio": audio_col}), str(shard_path))
    raw_ed_df = pd.DataFrame(meta_rows)
    monkeypatch.setattr(prov_mod, "fetch_edacc_v2_metadata_inventory", lambda repo_id, revision, **kw: raw_ed_df.copy())
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda *a, **kw: str(shard_path))

    run_dir = tmp_path / "ed_cfg_run"
    cache_root = tmp_path / "ed_cfg_cache"
    s1, _, inv1 = build_edacc_v2_partitions(cfg, "full_gpu", run_dir, cache_root=cache_root, use_cache=True)
    assert inv1["cache_status"] == "built"

    # Changing selection setting (sentinel_max_clips) inside the SAME profile_name must invalidate cache!
    cfg["profiles"]["full_gpu"]["sentinel_max_clips"] = 4
    s2, _, inv2 = build_edacc_v2_partitions(cfg, "full_gpu", run_dir, cache_root=cache_root, use_cache=True)
    assert inv2["cache_status"] == "rebuilt_config_digest_mismatch"
    assert len(s2) <= 4 and len(s1) > len(s2)


def test_run_v2_gpu_preflight_checks_cv27_rng_firewall_and_9ckpt_lifecycle(tmp_path):
    from ua_dsg_ctta.v2.runner_v2 import _DryRunDummyProc, _DryRunTinyCTC

    cv27_dir = tmp_path / "pf_cv27"
    cv27_dir.mkdir(parents=True, exist_ok=True)
    t_axis = np.linspace(0.0, 1.5, 24000, endpoint=False, dtype=np.float32)
    for idx in range(3):
        sf.write(str(cv27_dir / f"pf_{idx}.mp3"), 0.25 * np.sin(2.0 * np.pi * (240.0 + 40.0 * idx) * t_axis), 16000, format="MP3")

    pf_out = tmp_path / "pf_out"
    report = run_v2_gpu_preflight(
        output_dir_override=pf_out,
        max_cv27_samples=2,
        run_hf_dataset_checks=False,
        run_vram_lifecycle=True,
        require_cuda=False,
        cv27_dir_override=cv27_dir,
        model_factory=lambda: (_DryRunTinyCTC(), _DryRunDummyProc()),
        dataset_loader_override=lambda cfg: {"status": "mocked_pinned_ok", "heldout_transcripts_touched": False},
    )
    assert report["stage3b_execution_blocked_by_default"] is True
    assert report["overall_status"] == "partial_or_cpu_only_not_gpu_ready"
    assert report["heldout_firewall"]["deferred_scoring_boundary_verified"] is True
    assert report["heldout_firewall"]["unlabelled_manifest_strips_transcripts"] is True
    assert report["heldout_firewall"]["edacc_preflight_transcript_text_materialized"] is False
    assert report["heldout_firewall"]["edacc_preflight_heldout_transcripts_scored"] is False
    assert report["soundfile_support"]["mp3_supported"] is True
    assert report["soundfile_support"]["soundfile"] == "0.14.0"
    assert report["rng_parity"]["cpu_rng_parity"] is True
    assert report["cv27_mp3_preflight"]["decoded_sample_count"] == 2
    assert len(report["cv27_mp3_preflight"]["audio_content_sha256"]) == 64
    assert report["vram_lifecycle_preflight"]["status"] == "cpu_synthetic_not_cuda"
    assert report["vram_lifecycle_preflight"]["adapt_batch_size_exercised"] == 4
    assert report["vram_lifecycle_preflight"]["eval_batch_size_exercised"] == 16
    assert report["vram_lifecycle_preflight"]["simultaneously_retained_checkpoints"] == 9
    assert report["vram_lifecycle_preflight"]["dmsuta_bank_retained"] is True
    assert (pf_out / "preflight_report.json").is_file()


def test_preflight_fail_closed_vram_budget_cuda_guard_and_batch_sizes(tmp_path):
    from ua_dsg_ctta.v2.runner_v2 import _DryRunDummyProc, _DryRunTinyCTC

    cv27_dir = tmp_path / "pf_vram_cv27"
    cv27_dir.mkdir(parents=True, exist_ok=True)
    t_axis = np.linspace(0.0, 1.5, 24000, endpoint=False, dtype=np.float32)
    for idx in range(2):
        sf.write(str(cv27_dir / f"vram_pf_{idx}.mp3"), 0.20 * np.sin(2.0 * np.pi * (260.0 + 30.0 * idx) * t_axis), 16000, format="MP3")

    # 1. require_cuda=True on CPU-only host fails closed
    with pytest.raises(RuntimeError, match="CUDA"):
        run_v2_gpu_preflight(
            max_cv27_samples=2,
            run_hf_dataset_checks=False,
            run_vram_lifecycle=True,
            require_cuda=True,
            cv27_dir_override=cv27_dir,
            model_factory=lambda: (_DryRunTinyCTC(), _DryRunDummyProc()),
        )

    # 2. Simulated CUDA probe within conservative 16GB T4 budget verifies batch sizes & passes
    def _within_budget_probe(*args, **kwargs):
        return {
            "device_name": "Tesla T4 (sim)",
            "total_vram_mb": 15360.0,
            "device_total_vram_mb": 15360.0,
            "pre_alloc_mb": 380.0,
            "peak_allocated_mb": 4200.0,
            "peak_vram_allocated_mb": 4200.0,
            "peak_reserved_mb": 5600.0,
            "peak_vram_reserved_mb": 5600.0,
            "post_alloc_mb": 500.0,
            "post_release_allocated_mb": 500.0,
            "post_release_vram_allocated_mb": 500.0,
            "post_res_mb": 640.0,
            "post_release_reserved_mb": 640.0,
            "post_release_vram_reserved_mb": 640.0,
        }

    ok_report = run_v2_gpu_preflight(
        max_cv27_samples=2,
        run_hf_dataset_checks=False,
        run_vram_lifecycle=True,
        require_cuda=False,
        cv27_dir_override=cv27_dir,
        model_factory=lambda: (_DryRunTinyCTC(), _DryRunDummyProc()),
        dataset_loader_override=lambda cfg: {"status": "mocked_pinned_ok", "heldout_transcripts_materialized": False, "heldout_transcripts_scored": False},
        cuda_mem_probe=_within_budget_probe,
    )
    ok_vram = ok_report["vram_lifecycle_preflight"]
    assert ok_vram["status"] == "verified_cuda"
    assert ok_vram["fits_16gb_t4_budget"] is True
    assert ok_vram["adapt_batch_size_exercised"] == 4
    assert ok_vram["eval_batch_size_exercised"] == 16
    assert ok_vram["adapt_tensor_shape"][0] == 4
    assert ok_vram["eval_tensor_shape"][0] == 16
    assert ok_vram["simultaneously_retained_checkpoints"] == 9
    assert ok_vram["dmsuta_bank_retained"] is True
    assert ok_vram["effective_budget_mb"] == pytest.approx(13824.0)

    # 3. Over-budget peak reserved VRAM must never report "verified" even without require_t4_budget
    def _over_budget_probe(*args, **kwargs):
        return {
            "device_name": "Tesla T4 (sim-over)",
            "total_vram_mb": 15360.0,
            "device_total_vram_mb": 15360.0,
            "pre_alloc_mb": 400.0,
            "peak_allocated_mb": 11800.0,
            "peak_vram_allocated_mb": 11800.0,
            "peak_reserved_mb": 14100.0,
            "peak_vram_reserved_mb": 14100.0,
            "post_alloc_mb": 600.0,
            "post_release_allocated_mb": 600.0,
            "post_release_vram_allocated_mb": 600.0,
            "post_res_mb": 800.0,
            "post_release_reserved_mb": 800.0,
            "post_release_vram_reserved_mb": 800.0,
        }

    bad_report = run_v2_gpu_preflight(
        max_cv27_samples=2,
        run_hf_dataset_checks=False,
        run_vram_lifecycle=True,
        require_cuda=False,
        require_t4_budget=False,
        cv27_dir_override=cv27_dir,
        model_factory=lambda: (_DryRunTinyCTC(), _DryRunDummyProc()),
        dataset_loader_override=lambda cfg: {"status": "mocked_pinned_ok", "heldout_transcripts_materialized": False, "heldout_transcripts_scored": False},
        cuda_mem_probe=_over_budget_probe,
    )
    assert bad_report["vram_lifecycle_preflight"]["status"] == "failed_over_t4_budget"
    assert bad_report["vram_lifecycle_preflight"]["fits_16gb_t4_budget"] is False
    assert bad_report["overall_status"] == "failed_over_t4_budget"

    # 4. Over-budget with require_t4_budget=True fails closed (and writes diagnostic JSON first)
    fail_out = tmp_path / "pf_fail_out"
    with pytest.raises(RuntimeError, match="T4 budget"):
        run_v2_gpu_preflight(
            output_dir_override=fail_out,
            max_cv27_samples=2,
            run_hf_dataset_checks=False,
            run_vram_lifecycle=True,
            require_cuda=False,
            require_t4_budget=True,
            cv27_dir_override=cv27_dir,
            model_factory=lambda: (_DryRunTinyCTC(), _DryRunDummyProc()),
            dataset_loader_override=lambda cfg: {"status": "mocked_pinned_ok", "heldout_transcripts_materialized": False, "heldout_transcripts_scored": False},
            cuda_mem_probe=_over_budget_probe,
        )
    written = json.loads((fail_out / "preflight_report.json").read_text(encoding="utf-8"))
    assert written["overall_status"] == "failed_over_t4_budget"
    assert written["vram_lifecycle_preflight"]["fits_16gb_t4_budget"] is False


def test_cv27_eligible_pool_inventory_fingerprints_add_remove_rename_modify(tmp_path):
    cfg = copy.deepcopy(load_v2_config())
    cv27_dir = tmp_path / "cv27_pool"
    cv27_dir.mkdir(parents=True, exist_ok=True)
    exposed_csv = tmp_path / "exposed_manifest.csv"
    refs_csv = tmp_path / "exposed_refs.csv"
    pd.DataFrame({"split": ["train"], "clip_id": ["cv27_exposed_00"]}).to_csv(exposed_csv, index=False)
    pd.DataFrame({"speaker_id": ["unused_spk"], "corpus_src": ["other"]}).to_csv(refs_csv, index=False)

    cfg["data"]["stream"]["local_cv27_dir"] = str(cv27_dir)
    cfg["data"]["stream"]["exclude_exposed_manifest"] = str(exposed_csv)
    cfg["data"]["edacc"]["exclude_exposed_refs"] = str(refs_csv)
    cfg["profiles"]["full_gpu"]["n_windows"] = 1
    cfg["profiles"]["full_gpu"]["clips_per_window"] = 2

    t_axis = np.linspace(0.0, 1.5, 24000, endpoint=False, dtype=np.float32)
    sf.write(str(cv27_dir / "cv27_exposed_00.mp3"), 0.25 * np.sin(2.0 * np.pi * 150.0 * t_axis).astype(np.float32), 16000, format="MP3")
    for idx in range(1, 7):
        sf.write(
            str(cv27_dir / f"cv27_pool_{idx:02d}.mp3"),
            0.25 * np.sin(2.0 * np.pi * (200.0 + 35.0 * idx) * t_axis).astype(np.float32),
            16000,
            format="MP3",
        )

    run_dir = tmp_path / "run_pool"
    cache_root = tmp_path / "cache_pool"
    vcache = V2ValidationCache()

    df1, meta1 = build_v2_unlabelled_stream_manifest(
        cfg, "full_gpu", run_dir, stream_seed=42, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert meta1["cache_status"] == "built"
    assert len(meta1["eligible_pool_sha256"]) == 64

    df2, meta2 = build_v2_unlabelled_stream_manifest(
        cfg, "full_gpu", run_dir, stream_seed=42, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert meta2["cache_status"] == "hit"
    assert meta2["eligible_pool_sha256"] == meta1["eligible_pool_sha256"]

    # 1. Modifying an unselected eligible MP3 invalidates cache via eligible_pool_sha256
    unselected = [p for p in sorted(cv27_dir.glob("cv27_pool_*.mp3")) if p.stem not in set(df1["clip_id"])]
    assert len(unselected) == 4
    sf.write(str(unselected[0]), 0.30 * np.cos(2.0 * np.pi * 710.0 * t_axis).astype(np.float32), 16000, format="MP3")
    df_mod, meta_mod = build_v2_unlabelled_stream_manifest(
        cfg, "full_gpu", run_dir, stream_seed=42, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert meta_mod["cache_status"] == "rebuilt_eligible_pool_inventory_mismatch"
    assert meta_mod["eligible_pool_sha256"] != meta1["eligible_pool_sha256"]

    # 2. Adding a new eligible MP3 invalidates cache
    sf.write(str(cv27_dir / "cv27_pool_added.mp3"), 0.25 * np.sin(2.0 * np.pi * 820.0 * t_axis).astype(np.float32), 16000, format="MP3")
    df_add, meta_add = build_v2_unlabelled_stream_manifest(
        cfg, "full_gpu", run_dir, stream_seed=42, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert meta_add["cache_status"] == "rebuilt_eligible_pool_inventory_mismatch"
    assert meta_add["eligible_pool_sha256"] != meta_mod["eligible_pool_sha256"]

    # 3. Renaming an unselected eligible MP3 invalidates cache
    unselected_add = [p for p in sorted(cv27_dir.glob("cv27_pool_*.mp3")) if p.stem not in set(df_add["clip_id"])]
    unselected_add[0].rename(cv27_dir / "cv27_pool_renamed.mp3")
    df_ren, meta_ren = build_v2_unlabelled_stream_manifest(
        cfg, "full_gpu", run_dir, stream_seed=42, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert meta_ren["cache_status"] == "rebuilt_eligible_pool_inventory_mismatch"
    assert meta_ren["eligible_pool_sha256"] != meta_add["eligible_pool_sha256"]

    # 4. Removing an unselected eligible MP3 invalidates cache
    unselected_ren = [p for p in sorted(cv27_dir.glob("cv27_pool_*.mp3")) if p.stem not in set(df_ren["clip_id"])]
    unselected_ren[0].unlink()
    df_rem, meta_rem = build_v2_unlabelled_stream_manifest(
        cfg, "full_gpu", run_dir, stream_seed=42, cache_root=cache_root, use_cache=True, validation_cache=vcache
    )
    assert meta_rem["cache_status"] == "rebuilt_eligible_pool_inventory_mismatch"
    assert meta_rem["eligible_pool_sha256"] != meta_ren["eligible_pool_sha256"]
    assert len(df_rem) == 2


def test_edacc_blind_preflight_never_reads_text_column_and_reports_accurately(tmp_path, monkeypatch):
    import huggingface_hub
    import pyarrow as pa
    import pyarrow.parquet as pq

    refs_csv = tmp_path / "empty_exposed_refs.csv"
    pd.DataFrame({"speaker_id": ["EDACC-EXPOSED-A"], "corpus_src": ["edacc"]}).to_csv(refs_csv, index=False)

    cfg = copy.deepcopy(load_v2_config())
    cfg["data"]["edacc"]["exclude_exposed_refs"] = str(refs_csv)

    def _make_shard(path: Path, conv_specs: list[tuple[str, str]]) -> None:
        speakers, accents, raw_accents, genders, l1s, texts = [], [], [], [], [], []
        for idx, (spk, acc) in enumerate(conv_specs):
            speakers.append(spk)
            accents.append(acc)
            raw_accents.append(acc)
            genders.append("female" if idx % 2 == 0 else "male")
            l1s.append("English")
            texts.append(f"SECRET_HELDOUT_TRANSCRIPT_DO_NOT_READ_{spk}_{idx}")
        tbl = pa.table({
            "speaker": speakers,
            "accent": accents,
            "raw_accent": raw_accents,
            "gender": genders,
            "l1": l1s,
            "text": texts,
        })
        pq.write_table(tbl, str(path))

    val_pq = tmp_path / "validation-00000-of-00001.parquet"
    test_pq = tmp_path / "test-00000-of-00001.parquet"
    val_convs = []
    for c_i in range(1, 5):
        val_convs.append((f"EDACC-C{c_i:02d}-A", "Scottish English"))
        val_convs.append((f"EDACC-C{c_i:02d}-B", "Scottish English"))
    test_convs = []
    for c_i in range(5, 9):
        test_convs.append((f"EDACC-C{c_i:02d}-A", "Indian English"))
        test_convs.append((f"EDACC-C{c_i:02d}-B", "Indian English"))
    _make_shard(val_pq, val_convs)
    _make_shard(test_pq, test_convs)

    requested_cols_log: list[list[str] | None] = []
    orig_parquet_file = pq.ParquetFile

    class _SpyParquetFile:
        def __init__(self, source, *args, **kwargs):
            self._inner = orig_parquet_file(source, *args, **kwargs)
            self.schema_arrow = self._inner.schema_arrow
            self.metadata = self._inner.metadata

        def read(self, columns=None, *args, **kwargs):
            requested_cols_log.append(list(columns) if columns is not None else None)
            if columns is None or "text" in columns:
                raise AssertionError(f"Blind preflight attempted to read forbidden 'text' column: {columns}")
            return self._inner.read(columns=columns, *args, **kwargs)

    from types import SimpleNamespace
    import requests
    from requests.structures import CaseInsensitiveDict

    monkeypatch.setattr(pq, "ParquetFile", _SpyParquetFile)
    shard_paths = [
        "data/validation-00000-of-00001.parquet",
        "data/test-00000-of-00001.parquet",
    ]
    shard_blobs = {
        "https://mock-hf.local/data/validation-00000-of-00001.parquet": val_pq.read_bytes(),
        "https://mock-hf.local/data/test-00000-of-00001.parquet": test_pq.read_bytes(),
    }

    class _FakeResp:
        def __init__(self, url: str, content: bytes = b"", status_code: int = 200, headers=None):
            self.url = url
            self.content = content
            self.status_code = status_code
            self.headers = CaseInsensitiveDict(headers or {})

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def head(self, url, **kwargs):
            blob = shard_blobs[url]
            return _FakeResp(url, b"", 200, {"Content-Length": str(len(blob))})

        def get(self, url, headers=None, **kwargs):
            blob = shard_blobs[url]
            rng = (headers or {}).get("Range", "")
            if rng.startswith("bytes="):
                s_str, e_str = rng[6:].split("-", 1)
                start = int(s_str)
                end = int(e_str) if e_str else len(blob) - 1
                return _FakeResp(url, blob[start : end + 1], 206, {"Content-Length": str(end - start + 1)})
            return _FakeResp(url, blob, 200, {"Content-Length": str(len(blob))})

    monkeypatch.setattr(requests, "Session", _FakeSession)
    monkeypatch.setattr(
        huggingface_hub.HfApi,
        "dataset_info",
        lambda self, repo_id, revision=None, **kwargs: SimpleNamespace(
            siblings=[SimpleNamespace(rfilename=p) for p in shard_paths]
        ),
    )
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_url",
        lambda repo_id, filename, revision=None, repo_type=None, **kwargs: f"https://mock-hf.local/{filename}",
    )

    canary_df, meta = fetch_edacc_v2_blind_canary_candidates(
        str(cfg["data"]["edacc"]["repo_id"]),
        str(cfg["data"]["edacc"]["revision"]),
        cfg,
    )
    assert len(requested_cols_log) == 2
    for cols in requested_cols_log:
        assert cols is not None
        assert "text" not in cols
        assert "audio" not in cols
        assert set(cols) == {"speaker", "accent", "raw_accent", "gender", "l1"}
    assert set(canary_df.columns).isdisjoint({"text", "ref", "audio"})
    assert len(canary_df) > 0
    assert 0 < canary_df["conv_id"].nunique() < 8
    assert meta["heldout_transcripts_materialized"] is False
    assert meta["heldout_transcripts_read"] is False
    assert meta["heldout_transcripts_scored"] is False




