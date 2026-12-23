"""SUTA (Single-Utterance / Mini-Batch Test-Time Adaptation) for CTC Wav2Vec2."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .models import get_ctc_output_lengths


@dataclass
class SutaConfig:
    lr: float = 5e-5
    weight_decay: float = 0.0
    mcc_weight: float = 0.3
    temperature: float = 2.0
    grad_clip_norm: float = 1.0
    blank_id: int = 0
    max_blank_ratio_guard: float = 0.96
    steps_per_batch: int = 1
    anchor_weight: float = 0.0  # L2 anchor toward static LayerNorm weights (for UA-DSG-CTTA)
    min_entropy_to_adapt: float = 0.0  # Legacy batch-level floor
    # Packed per-utterance entropy-band selection & Live-KL preservation (for UA-DSG-CTTA)
    tau_low: float = 0.0
    tau_high: float = 1.0
    tau_kl: float = 0.0
    kl_weight: float = 0.0
    max_utt_blank_guard: float = 0.94
    max_frame_entropy: float = 0.0  # If > 0, mask entropy minimization to frames with H < max_frame_entropy
    max_layernorm_layer: int | None = None  # If set, freeze upper encoder LayerNorms > max_layernorm_layer
    lr_decay_power: float = 0.0  # Per-window LR decay: lr / (window ** lr_decay_power)


def compute_suta_loss(
    logits: torch.Tensor,
    output_lengths: torch.Tensor,
    cfg: SutaConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute masked Entropy Minimization + Minimum Class Confusion (MCC) loss.

    Args:
        logits: Tensor of shape (B, T, V).
        output_lengths: Valid frame lengths per batch item, shape (B,).
        cfg: SutaConfig.

    Returns:
        (total_loss, diagnostics_dict)
    """
    bsz, max_t, vocab_size = logits.shape
    device = logits.device

    # Build frame validity mask (B, T)
    frame_idx = torch.arange(max_t, device=device).unsqueeze(0)
    valid_mask = frame_idx < output_lengths.to(device).unsqueeze(1)  # (B, T)
    valid_count = valid_mask.sum().clamp(min=1)

    probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)

    # 1. Masked frame-level Shannon entropy (optionally ambiguity-guarded)
    frame_ent = -(probs * log_probs).sum(dim=-1)  # (B, T)
    if cfg.max_frame_entropy > 0.0:
        ent_mask = valid_mask & (frame_ent.detach() < cfg.max_frame_entropy)
        ent_denom = ent_mask.float().sum().clamp(min=1.0)
        ent_loss = (frame_ent * ent_mask.float()).sum() / ent_denom
    else:
        ent_loss = (frame_ent * valid_mask.float()).sum() / valid_count.float()

    # Check blank ratio on valid frames for collapse guard
    pred_ids = torch.argmax(logits, dim=-1)
    blank_frames = ((pred_ids == cfg.blank_id) & valid_mask).sum().float()
    blank_ratio = float((blank_frames / valid_count.float()).item())

    # 2. Minimum Class Confusion (MCC) over non-blank classes on valid frames
    # Flatten valid frames: (N_valid, V)
    valid_logits = logits[valid_mask]
    if valid_logits.numel() == 0 or vocab_size <= 2:
        mcc_loss = torch.zeros((), device=device, dtype=logits.dtype)
    else:
        # Exclude blank_id=0 to prevent blank-collapse reinforcement
        non_blank_logits = valid_logits[:, 1:] / cfg.temperature
        p_nb = F.softmax(non_blank_logits, dim=-1)  # (N, V-1)
        # Weight frames by their non-blank probability mass so silent frames don't dominate
        non_blank_mass = (1.0 - probs[valid_mask][:, cfg.blank_id]).detach()  # (N,)
        w = non_blank_mass / (non_blank_mass.sum() + 1e-8)
        weighted_p = p_nb * w.unsqueeze(1)  # (N, V-1)
        # Class correlation matrix C = weighted_p^T @ p_nb -> (V-1, V-1)
        corr = weighted_p.t() @ p_nb
        row_sums = corr.sum(dim=1, keepdim=True).clamp(min=1e-8)
        corr_norm = corr / row_sums
        # Off-diagonal sum = 1 - mean(diag) or sum(off_diag) / (V-1)
        diag = torch.diagonal(corr_norm)
        mcc_loss = (corr_norm.sum() - diag.sum()) / max(1, corr_norm.shape[0])

    total_loss = ent_loss + cfg.mcc_weight * mcc_loss
    diag_info = {
        "ent_loss": float(ent_loss.detach().item()),
        "mcc_loss": float(mcc_loss.detach().item()),
        "total_loss": float(total_loss.detach().item()),
        "blank_ratio": blank_ratio,
    }
    return total_loss, diag_info


def suta_adapt_batch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    input_values: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cfg: SutaConfig,
    static_weights: dict[str, torch.Tensor] | None = None,
) -> dict[str, float | bool]:
    """Perform transactional SUTA adaptation step(s) on one mini-batch.

    If loss is non-finite or blank_ratio exceeds guard, skips optimizer.step().
    """
    if input_values.numel() == 0 or not torch.isfinite(input_values).all():
        return {"skipped": True, "reason": 1.0, "ent_loss": 0.0, "mcc_loss": 0.0, "blank_ratio": 0.0}

    # Keep model in eval() mode during TTA so Dropout and SpecAugment are disabled
    model.eval()
    last_info: dict[str, float | bool] = {"skipped": False}

    for _ in range(cfg.steps_per_batch):
        optimizer.zero_grad(set_to_none=True)
        out = model(input_values=input_values, attention_mask=attention_mask)
        logits = out.logits
        if not torch.isfinite(logits).all():
            optimizer.zero_grad(set_to_none=True)
            return {"skipped": True, "reason": 2.0, "ent_loss": 0.0, "mcc_loss": 0.0, "blank_ratio": 0.0}

        out_lens = get_ctc_output_lengths(model, attention_mask, logits.shape[1], logits.shape[0])
        loss, info = compute_suta_loss(logits, out_lens, cfg)

        if cfg.anchor_weight > 0.0 and static_weights is not None:
            anchor_pen = torch.zeros((), device=logits.device, dtype=logits.dtype)
            for name, param in model.named_parameters():
                if param.requires_grad and name in static_weights:
                    diff = param - static_weights[name].to(param.device)
                    anchor_pen = anchor_pen + (diff * diff).sum()
            loss = loss + cfg.anchor_weight * anchor_pen

        if (
            (not torch.isfinite(loss))
            or (info["blank_ratio"] > cfg.max_blank_ratio_guard)
            or (cfg.min_entropy_to_adapt > 0.0 and info["ent_loss"] < cfg.min_entropy_to_adapt)
        ):
            optimizer.zero_grad(set_to_none=True)
            info["skipped"] = True
            return info

        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            max_norm=cfg.grad_clip_norm,
        )
        optimizer.step()
        last_info = dict(info)
        last_info["skipped"] = False
        del out, logits, out_lens, loss

    return last_info
