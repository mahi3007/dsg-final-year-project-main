"""Unit and research-validity tests for UA-DSG-CTTA."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ua_dsg_ctta.dsg import DsgConfig, evaluate_dsg_gate
from ua_dsg_ctta.metrics import compute_disparity, compute_word_edit_counts, pooled_wer_from_counts
from ua_dsg_ctta.models import freeze_except_layernorm, restore_trainable_state, snapshot_trainable_state
from ua_dsg_ctta.suta import SutaConfig, compute_suta_loss, suta_adapt_batch


class _TinyCTC(torch.nn.Module):
    def __init__(self, d_model: int = 16, vocab: int = 10):
        super().__init__()
        self.proj = torch.nn.Linear(d_model, d_model)
        self.layer_norm = torch.nn.LayerNorm(d_model)
        self.head = torch.nn.Linear(d_model, vocab)

    def forward(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None):
        x = self.layer_norm(self.proj(input_values))
        logits = self.head(x)
        return type("Out", (), {"logits": logits})()

    def _get_feat_extract_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        return input_lengths


def test_freeze_except_layernorm():
    m = _TinyCTC()
    trainable = freeze_except_layernorm(m)
    assert set(trainable) == {"layer_norm.weight", "layer_norm.bias"}
    for name, p in m.named_parameters():
        assert p.requires_grad == ("layer_norm" in name)


def test_transactional_rollback():
    m = _TinyCTC()
    trainable = freeze_except_layernorm(m)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    snap = snapshot_trainable_state(m, trainable, optimizer=opt)

    x = torch.randn(2, 12, 16)
    mask = torch.ones(2, 12, dtype=torch.long)
    info = suta_adapt_batch(m, opt, x, mask, SutaConfig(lr=1e-2))
    assert not info["skipped"]

    # Weights must have changed
    assert not torch.allclose(m.layer_norm.weight, snap["weights"]["layer_norm.weight"])

    # Rollback must restore exact weights & optimizer state
    restore_trainable_state(m, snap, optimizer=opt)
    assert torch.equal(m.layer_norm.weight, snap["weights"]["layer_norm.weight"])
    assert torch.equal(m.layer_norm.bias, snap["weights"]["layer_norm.bias"])
    assert len(opt.state_dict()["state"]) == len(snap["optimizer"]["state"])


def test_padded_frame_masking():
    torch.manual_seed(0)
    logits = torch.randn(2, 10, 8)
    out_lens = torch.tensor([6, 4])
    loss1, _ = compute_suta_loss(logits, out_lens, SutaConfig())

    logits_pad_garbage = logits.clone()
    logits_pad_garbage[0, 6:, :] = 50.0
    logits_pad_garbage[1, 4:, :] = -50.0
    loss2, _ = compute_suta_loss(logits_pad_garbage, out_lens, SutaConfig())
    assert torch.allclose(loss1, loss2, atol=1e-6)

    # Also verify max_frame_entropy masking respects padding
    cfg_ent = SutaConfig(max_frame_entropy=0.45)
    loss1_e, _ = compute_suta_loss(logits, out_lens, cfg_ent)
    loss2_e, _ = compute_suta_loss(logits_pad_garbage, out_lens, cfg_ent)
    assert torch.allclose(loss1_e, loss2_e, atol=1e-6)


def test_nonfinite_and_empty_batch_guard():
    m = _TinyCTC()
    trainable = freeze_except_layernorm(m)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    w_before = m.layer_norm.weight.clone()

    res_empty = suta_adapt_batch(m, opt, torch.empty(0, 10, 16), None, SutaConfig())
    assert res_empty["skipped"] is True

    x_nan = torch.randn(2, 8, 16)
    x_nan[0, 0, 0] = float("nan")
    res_nan = suta_adapt_batch(m, opt, x_nan, None, SutaConfig())
    assert res_nan["skipped"] is True
    assert torch.equal(m.layer_norm.weight, w_before)


def test_dsg_multiplicity_and_decision():
    cfg = DsgConfig(n_bootstrap=200, seed=42)
    assert abs(cfg.adjusted_alpha - 0.00625) < 1e-9
    assert abs(cfg.ucb_percentile - 99.375) < 1e-9

    rows_s, rows_l, rows_c_good, rows_c_bad = [], [], [], []
    for g in range(5):
        for i in range(40):
            cid = f"g{g}_{i:02d}"
            # Static: 3 errors / 10 words = 30% WER
            rows_s.append({"clip_id": cid, "stratum": f"Stratum_{g}", "subs": 3, "dels": 0, "ins": 0, "ref_words": 10})
            rows_l.append({"clip_id": cid, "stratum": f"Stratum_{g}", "subs": 3, "dels": 0, "ins": 0, "ref_words": 10})
            # Good candidate: 1 error / 10 words = 10% WER uniformly
            rows_c_good.append({"clip_id": cid, "stratum": f"Stratum_{g}", "subs": 1, "dels": 0, "ins": 0, "ref_words": 10})
            # Bad candidate: Stratum_4 regresses heavily (8 errors / 10 words = 80% WER)
            err_bad = 8 if g == 4 else 1
            rows_c_bad.append({"clip_id": cid, "stratum": f"Stratum_{g}", "subs": err_bad, "dels": 0, "ins": 0, "ref_words": 10})

    res_good = evaluate_dsg_gate(pd.DataFrame(rows_s), pd.DataFrame(rows_l), pd.DataFrame(rows_c_good), cfg=cfg)
    assert res_good["accepted"] is True

    res_bad = evaluate_dsg_gate(pd.DataFrame(rows_s), pd.DataFrame(rows_l), pd.DataFrame(rows_c_bad), cfg=cfg)
    assert res_bad["accepted"] is False
    assert res_bad["pass_event_c"] is False


def test_wer_and_disparity_metrics():
    s, d, i, h, n = compute_word_edit_counts("Hello world!", "hello there")
    assert (s, d, i, h, n) == (1, 0, 0, 1, 2)
    assert abs(pooled_wer_from_counts([1, 2], [0, 1], [0, 0], [10, 10]) - 0.2) < 1e-9
    disp, worst, best = compute_disparity({"S0": 0.1, "S1": 0.35, "S2": 0.2})
    assert abs(disp - 0.25) < 1e-9
    assert worst == "S1" and best == "S0"


if __name__ == "__main__":
    test_freeze_except_layernorm()
    m_early = torch.nn.Module()
    m_early.feature_projection = torch.nn.Module()
    m_early.feature_projection.layer_norm = torch.nn.LayerNorm(4)
    m_early.encoder = torch.nn.Module()
    m_early.encoder.layers = torch.nn.ModuleList()
    for _ in range(8):
        blk = torch.nn.Module()
        blk.layer_norm = torch.nn.LayerNorm(4)
        m_early.encoder.layers.append(blk)
    kept = freeze_except_layernorm(m_early, max_layer=5)
    assert len(kept) == 14
    assert not m_early.encoder.layers[6].layer_norm.weight.requires_grad
    test_transactional_rollback()
    test_padded_frame_masking()
    test_nonfinite_and_empty_batch_guard()
    test_dsg_multiplicity_and_decision()
    test_wer_and_disparity_metrics()
    print("ALL UNIT & RESEARCH-VALIDITY TESTS PASSED!")
