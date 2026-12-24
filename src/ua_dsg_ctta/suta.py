"""Corrected SUTA loss with confident-blank exclusion, dynamic blank ID, and joint update."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .models import get_ctc_output_lengths


@dataclass
class SutaConfig:
    lr: float = 5e-5
    weight_decay: float = 0.0
    mcc_weight: float = 0.30
    temperature: float = 2.0
    grad_clip_norm: float = 1.0
    blank_id: int = 0
    tau_blank: float = 0.85            # Exclude confidently blank frames: (pred == blank) & (p_blank > tau_blank)
    max_frame_entropy: float = 0.0     # If > 0, upper-bound frame entropy for phonetic selection
    max_blank_ratio_guard: float = 0.96
    steps_per_batch: int = 1
    anchor_weight: float = 0.0         # L2 anchor toward immutable original Static weights theta_0
    kl_weight: float = 0.0             # Static-KL D_KL(p_theta0 || p_theta')
    live_kl_weight: float = 0.0        # Optional separate Live consistency D_KL(p_theta_w || p_theta')
    min_entropy_to_adapt: float = 0.0
    tau_low: float = 0.0
    tau_high: float = 10.0
    tau_kl: float = 0.0
    max_utt_blank_guard: float = 0.94
    max_layernorm_layer: int | None = None
    lr_schedule: str = "constant"      # "constant" | "window_decay" | "rollback_backoff"
    lr_decay_power: float = 0.0
    rollback_lr_backoff: float = 0.5
    min_lr: float = 1e-5


def compute_suta_loss(
    logits: torch.Tensor,
    output_lengths: torch.Tensor,
    cfg: SutaConfig,
) -> tuple[torch.Tensor, dict[str, float | int | bool]]:
    """Compute phonetic-frame Entropy Minimization + dynamic non-blank MCC loss.

    Confidently predicted CTC blank frames (``argmax == blank_id`` and
    ``p_blank > cfg.tau_blank``) are excluded from the entropy-minimization mask,
    and ``cfg.blank_id`` is excluded dynamically from the MCC vocabulary columns.
    """
    bsz, max_t, vocab_size = logits.shape
    device = logits.device
    if not (0 <= cfg.blank_id < vocab_size):
        raise ValueError(f"cfg.blank_id={cfg.blank_id} out of range for vocab_size={vocab_size}")

    frame_idx = torch.arange(max_t, device=device).unsqueeze(0)
    valid_mask = frame_idx < output_lengths.to(device).unsqueeze(1)
    n_valid = int(valid_mask.sum().item())

    probs = F.softmax(logits, dim=-1)
    log_probs = F.log_softmax(logits, dim=-1)
    frame_ent = -(probs * log_probs).sum(dim=-1)

    pred_ids = torch.argmax(logits, dim=-1)
    blank_pred_mask = (pred_ids == cfg.blank_id) & valid_mask
    n_blank_pred = int(blank_pred_mask.sum().item())
    blank_ratio = float(n_blank_pred / max(1, n_valid))

    p_blank = probs[..., cfg.blank_id]
    conf_blank_mask = blank_pred_mask & (p_blank.detach() > cfg.tau_blank)
    n_conf_blank_excluded = int(conf_blank_mask.sum().item())

    phonetic_mask = valid_mask & (~conf_blank_mask)
    if cfg.max_frame_entropy > 0.0:
        ent_mask = phonetic_mask & (frame_ent.detach() < cfg.max_frame_entropy)
        n_high_ent_excluded = int((phonetic_mask & (~ent_mask)).sum().item())
    else:
        ent_mask = phonetic_mask
        n_high_ent_excluded = 0

    n_selected = int(ent_mask.sum().item())
    empty_phonetic = n_selected == 0

    if empty_phonetic:
        ent_loss = logits.sum() * 0.0
    else:
        ent_loss = (frame_ent * ent_mask.float()).sum() / float(n_selected)

    # 2. Minimum Class Confusion (MCC) dynamically excluding cfg.blank_id
    valid_logits = logits[valid_mask]
    non_blank_mass = (1.0 - probs[valid_mask][:, cfg.blank_id]).detach() if valid_logits.numel() > 0 else None
    if (
        valid_logits.numel() == 0
        or vocab_size <= 2
        or non_blank_mass is None
        or float(non_blank_mass.sum().item()) <= 1e-8
    ):
        mcc_loss = logits.sum() * 0.0
    else:
        keep_cols = torch.arange(vocab_size, device=device) != cfg.blank_id
        non_blank_logits = valid_logits[:, keep_cols] / cfg.temperature
        p_nb = F.softmax(non_blank_logits, dim=-1)
        w = non_blank_mass / (non_blank_mass.sum() + 1e-8)
        weighted_p = p_nb * w.unsqueeze(1)
        corr = weighted_p.t() @ p_nb
        row_sums = corr.sum(dim=1, keepdim=True).clamp(min=1e-8)
        corr_norm = corr / row_sums
        diag = torch.diagonal(corr_norm)
        mcc_loss = (corr_norm.sum() - diag.sum()) / max(1, corr_norm.shape[0])

    total_loss = ent_loss + cfg.mcc_weight * mcc_loss
    diag_info: dict[str, float | int | bool] = {
        "ent_loss": float(ent_loss.detach().item()),
        "mcc_loss": float(mcc_loss.detach().item()),
        "total_loss": float(total_loss.detach().item()),
        "blank_ratio": blank_ratio,
        "n_valid_frames": n_valid,
        "n_blank_pred_frames": n_blank_pred,
        "n_conf_blank_excluded": n_conf_blank_excluded,
        "n_high_ent_excluded": n_high_ent_excluded,
        "n_selected_phonetic_frames": n_selected,
        "empty_phonetic_mask": empty_phonetic,
    }
    return total_loss, diag_info


def _compute_kl_loss(
    student_model: torch.nn.Module,
    teacher_model: torch.nn.Module,
    input_values: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Compute valid-frame KL(teacher || student) keeping teacher frozen."""
    with torch.no_grad():
        t_logits = teacher_model(input_values=input_values, attention_mask=attention_mask).logits
        t_lens = get_ctc_output_lengths(teacher_model, attention_mask, t_logits.shape[1], t_logits.shape[0])
        t_probs = F.softmax(t_logits, dim=-1)
        t_log_probs = F.log_softmax(t_logits, dim=-1)
        fidx = torch.arange(t_logits.shape[1], device=t_logits.device).unsqueeze(0)
        vmask = fidx < t_lens.unsqueeze(1)

    s_logits = student_model(input_values=input_values, attention_mask=attention_mask).logits
    s_log_probs = F.log_softmax(s_logits, dim=-1)
    if vmask.sum() == 0:
        return s_logits.sum() * 0.0
    kl_vals = (t_probs[vmask] * (t_log_probs[vmask] - s_log_probs[vmask])).sum(dim=-1)
    return kl_vals.mean()


def _compute_anchor_l2(
    model: torch.nn.Module,
    anchor_weights: dict[str, torch.Tensor],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    pen = torch.zeros((), device=device, dtype=dtype)
    for name, param in model.named_parameters():
        if param.requires_grad and name in anchor_weights:
            diff = param - anchor_weights[name].to(device)
            pen = pen + (diff * diff).sum()
    return pen


def suta_adapt_joint_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    input_values: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cfg: SutaConfig,
    static_model: torch.nn.Module | None = None,
    static_weights: dict[str, torch.Tensor] | None = None,
    kl_input_values: torch.Tensor | None = None,
    kl_attention_mask: torch.Tensor | None = None,
    live_model: torch.nn.Module | None = None,
) -> dict[str, float | int | bool | str]:
    """Perform combined-objective adaptation with a single optimizer update per step.

    Combines L_SUTA + lambda_KL * D_KL(p_theta0 || p_theta') +
    lambda_live * D_KL(p_theta_w || p_theta') + lambda_anchor * ||theta' - theta_0||_2^2
    via exact gradient accumulation before one gradient clip and one optimizer.step().
    """
    if input_values.numel() == 0 or not torch.isfinite(input_values).all():
        return {
            "skipped": True,
            "skip_reason": "empty_or_nonfinite_input",
            "ent_loss": 0.0,
            "mcc_loss": 0.0,
            "kl_loss": 0.0,
            "anchor_loss": 0.0,
            "blank_ratio": 0.0,
            "n_valid_frames": 0,
            "n_blank_pred_frames": 0,
            "n_conf_blank_excluded": 0,
            "n_high_ent_excluded": 0,
            "n_selected_phonetic_frames": 0,
            "empty_phonetic_mask": True,
        }

    model.eval()
    last_info: dict[str, float | int | bool | str] = {"skipped": False}
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    for _ in range(cfg.steps_per_batch):
        optimizer.zero_grad(set_to_none=True)
        out = model(input_values=input_values, attention_mask=attention_mask)
        logits = out.logits
        if not torch.isfinite(logits).all():
            optimizer.zero_grad(set_to_none=True)
            return {
                "skipped": True,
                "skip_reason": "nonfinite_logits",
                "ent_loss": 0.0,
                "mcc_loss": 0.0,
                "kl_loss": 0.0,
                "anchor_loss": 0.0,
                "blank_ratio": 0.0,
                "n_valid_frames": 0,
                "n_blank_pred_frames": 0,
                "n_conf_blank_excluded": 0,
                "n_high_ent_excluded": 0,
                "n_selected_phonetic_frames": 0,
                "empty_phonetic_mask": True,
            }

        out_lens = get_ctc_output_lengths(model, attention_mask, logits.shape[1], logits.shape[0])
        suta_loss, info = compute_suta_loss(logits, out_lens, cfg)

        if (
            (not torch.isfinite(suta_loss))
            or (float(info["blank_ratio"]) > cfg.max_blank_ratio_guard)
            or (bool(info["empty_phonetic_mask"]) and float(info["mcc_loss"]) == 0.0)
            or (cfg.min_entropy_to_adapt > 0.0 and float(info["ent_loss"]) < cfg.min_entropy_to_adapt)
        ):
            optimizer.zero_grad(set_to_none=True)
            info["skipped"] = True
            info["skip_reason"] = (
                "blank_ratio_guard"
                if float(info["blank_ratio"]) > cfg.max_blank_ratio_guard
                else ("empty_phonetic_mask" if bool(info["empty_phonetic_mask"]) else "entropy_or_nonfinite")
            )
            info["kl_loss"] = 0.0
            info["anchor_loss"] = 0.0
            return info

        # Accumulate L_SUTA gradient first (frees logits graph cleanly before KL forward)
        reg_loss = torch.zeros((), device=logits.device, dtype=logits.dtype)
        anchor_val = 0.0
        if cfg.anchor_weight > 0.0 and static_weights is not None:
            anc = _compute_anchor_l2(model, static_weights, logits.device, logits.dtype)
            if torch.isfinite(anc):
                reg_loss = reg_loss + cfg.anchor_weight * anc
                anchor_val = float(anc.detach().item())

        (suta_loss + reg_loss).backward()
        del out, logits, out_lens, suta_loss, reg_loss

        kl_val = 0.0
        if kl_input_values is not None and kl_input_values.numel() > 0 and torch.isfinite(kl_input_values).all():
            if cfg.kl_weight > 0.0 and static_model is not None:
                kl_static = _compute_kl_loss(model, static_model, kl_input_values, kl_attention_mask)
                if torch.isfinite(kl_static):
                    (cfg.kl_weight * kl_static).backward()
                    kl_val += float(kl_static.detach().item())
                del kl_static
            if cfg.live_kl_weight > 0.0 and live_model is not None:
                kl_live = _compute_kl_loss(model, live_model, kl_input_values, kl_attention_mask)
                if torch.isfinite(kl_live):
                    (cfg.live_kl_weight * kl_live).backward()
                del kl_live

        torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=cfg.grad_clip_norm)
        optimizer.step()

        last_info = dict(info)
        last_info["skipped"] = False
        last_info["skip_reason"] = ""
        last_info["kl_loss"] = kl_val
        last_info["anchor_loss"] = anchor_val

    return last_info


def suta_adapt_batch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    input_values: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cfg: SutaConfig,
    static_weights: dict[str, torch.Tensor] | None = None,
) -> dict[str, float | int | bool | str]:
    """Single-batch SUTA wrapper delegating to ``suta_adapt_joint_step``."""
    return suta_adapt_joint_step(
        model=model,
        optimizer=optimizer,
        input_values=input_values,
        attention_mask=attention_mask,
        cfg=cfg,
        static_weights=static_weights,
    )
