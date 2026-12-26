"""Faithful ASR TTA baseline implementations: Episodic SUTA, CSUTA, DSUTA, AWMC, and DMSUTA bank."""

from __future__ import annotations

import copy
import hashlib
import math
import statistics
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models import get_ctc_output_lengths


def compute_official_suta_loss(
    logits: torch.Tensor,
    output_lengths: torch.Tensor,
    blank_id: int = 0,
    em_coef: float = 0.30,
    temperature: float = 2.5,
    non_blank: bool = True,
    reweight_mcc: bool = True,
) -> tuple[torch.Tensor, dict[str, float | int | bool]]:
    """Compute official SUTA (Interspeech 2022) / DSUTA (EMNLP 2024) loss over valid CTC frames.

    Matches official ``Test-time-adaptation-ASR-SUTA`` / ``ASR-TTA`` math while cleanly masking padding
    frames via ``output_lengths`` and handling all-blank frames without NaNs.
    """
    bsz, max_t, vocab_size = logits.shape
    device = logits.device
    frame_idx = torch.arange(max_t, device=device).unsqueeze(0)
    valid_mask = frame_idx < output_lengths.to(device).unsqueeze(1)
    n_valid = int(valid_mask.sum().item())

    if n_valid == 0:
        zero = logits.sum() * 0.0
        return zero, {"total_loss": 0.0, "e_loss": 0.0, "c_loss": 0.0, "collapse": True}

    scaled = logits / float(temperature)
    probs = F.softmax(scaled, dim=-1)
    log_probs = F.log_softmax(scaled, dim=-1)
    frame_ent = -(probs * log_probs).sum(dim=-1)

    pred_ids = torch.argmax(logits, dim=-1)
    if non_blank:
        em_mask = valid_mask & (pred_ids != int(blank_id))
    else:
        em_mask = valid_mask

    collapse = False
    if int(em_mask.sum().item()) > 0:
        e_loss = frame_ent[em_mask].mean()
    else:
        e_loss = logits.sum() * 0.0
        collapse = True

    # MCC across valid frames (official ASR-TTA includes all vocabulary columns)
    valid_probs = probs[valid_mask]
    valid_ent = frame_ent[valid_mask].detach()
    if reweight_mcc:
        w = 1.0 + torch.exp(-valid_ent)
        w = float(len(valid_ent)) * w / (w.sum() + 1e-8)
        cov = (valid_probs * w.unsqueeze(1)).t() @ valid_probs
    else:
        cov = valid_probs.t() @ valid_probs

    row_sums = cov.sum(dim=1, keepdim=True).clamp(min=1e-8)
    cov_norm = cov / row_sums
    c_loss = (cov_norm.sum() - torch.trace(cov_norm)) / float(vocab_size)

    total_loss = float(em_coef) * e_loss + float(1.0 - em_coef) * c_loss
    return total_loss, {
        "total_loss": float(total_loss.detach().item()),
        "e_loss": float(e_loss.detach().item()),
        "c_loss": float(c_loss.detach().item()),
        "collapse": bool(collapse),
        "n_valid_frames": n_valid,
        "n_non_blank_em_frames": int(em_mask.sum().item()),
    }


def freeze_suta_ln_and_feature(model: nn.Module) -> list[str]:
    """Enable LayerNorms + feature_extractor + feature_projection (exact official SUTA/DSUTA scope)."""
    for p in model.parameters():
        p.requires_grad = False
    trainable: list[str] = []
    for mod_name, mod in model.named_modules():
        is_ln = isinstance(mod, nn.LayerNorm)
        parts = mod_name.split(".")
        is_feat = (len(parts) > 1 and parts[1] in ("feature_extractor", "feature_projection")) or mod_name in ("proj",)
        if is_ln or is_feat:
            for p_name, p in mod.named_parameters(recurse=True):
                full_name = f"{mod_name}.{p_name}" if mod_name else p_name
                if not p.requires_grad:
                    p.requires_grad = True
                    trainable.append(full_name)
    return trainable


def freeze_awmc_ln_and_bitfit(model: nn.Module) -> list[str]:
    """Enable LayerNorms + encoder biases (BitFit) matching ASR-TTA's awmc.yaml."""
    for p in model.parameters():
        p.requires_grad = False
    trainable_set: set[str] = set()
    trainable: list[str] = []
    for name, param in model.named_parameters():
        is_ln = "layer_norm" in name
        is_enc_bias = ("encoder" in name and name.endswith(".bias"))
        if is_ln or is_enc_bias:
            param.requires_grad = True
            if name not in trainable_set:
                trainable_set.add(name)
                trainable.append(name)
    return trainable


def _extract_param_dict(model: nn.Module, names: list[str]) -> dict[str, torch.Tensor]:
    name_set = set(names)
    return {n: p.detach().clone() for n, p in model.named_parameters() if n in name_set}


def _load_param_dict(model: nn.Module, weights: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in weights:
                p.copy_(weights[n].to(p.device))


def _encode_pseudo_text_for_ctc(text: str, processor: Any, vocab_size: int, blank_id: int) -> torch.Tensor:
    tok = getattr(processor, "tokenizer", None)
    if tok is not None and hasattr(tok, "get_vocab"):
        vocab = tok.get_vocab()
        ids = []
        upper = text.upper()
        word_sep = "|" if "|" in vocab else (" " if " " in vocab else None)
        for ch in upper:
            if ch == " " and word_sep is not None:
                ids.append(int(vocab[word_sep]))
            elif ch in vocab:
                ids.append(int(vocab[ch]))
        if ids:
            return torch.tensor(ids, dtype=torch.long)
    # Synthetic fallback mapping digits cleanly into valid non-blank range
    ids = [int(x) for x in text.split() if x.isdigit() and 0 <= int(x) < vocab_size and int(x) != blank_id]
    if not ids:
        ids = [1 if blank_id != 1 else 2]
    return torch.tensor(ids, dtype=torch.long)


class EpisodicSUTARunner:
    """Faithful Episodic SUTA (Interspeech 2022 official main.py: --episodic --non_blank --reweight)."""

    def __init__(
        self,
        model: nn.Module,
        processor: Any,
        lr: float = 2e-5,
        steps: int = 10,
        em_coef: float = 0.30,
        temperature: float = 2.5,
        non_blank: bool = True,
        reweight_mcc: bool = True,
        blank_id: int = 0,
    ) -> None:
        self.model = model
        self.processor = processor
        self.trainable_names = freeze_suta_ln_and_feature(self.model)
        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr)
        self.init_weights = _extract_param_dict(self.model, self.trainable_names)
        self.init_opt = copy.deepcopy(self.optimizer.state_dict())
        self.steps = int(steps)
        self.em_coef = float(em_coef)
        self.temperature = float(temperature)
        self.non_blank = bool(non_blank)
        self.reweight_mcc = bool(reweight_mcc)
        self.blank_id = int(blank_id)
        self.adapt_count = 0

    def reset_to_source(self) -> None:
        _load_param_dict(self.model, self.init_weights)
        self.optimizer.load_state_dict(copy.deepcopy(self.init_opt))

    def adapt_and_predict_single(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None) -> tuple[str, dict[str, Any]]:
        self.reset_to_source()
        self.model.eval()
        last_info: dict[str, Any] = {}
        for _ in range(self.steps):
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(input_values=input_values, attention_mask=attention_mask).logits
            out_lens = get_ctc_output_lengths(self.model, attention_mask, logits.shape[1], logits.shape[0])
            loss, last_info = compute_official_suta_loss(
                logits, out_lens, self.blank_id, self.em_coef, self.temperature, self.non_blank, self.reweight_mcc
            )
            if torch.isfinite(loss):
                loss.backward()
                self.optimizer.step()
            self.adapt_count += 1
        with torch.no_grad():
            logits = self.model(input_values=input_values, attention_mask=attention_mask).logits
            pred_ids = torch.argmax(logits, dim=-1)
            text = self.processor.batch_decode(pred_ids)[0]
        self.reset_to_source()
        return text, last_info


class CSUTAAdapter:
    """Faithful Continual SUTA (EMNLP 2024 ASR-TTA N=1 continual baseline, no reset)."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 2e-5,
        steps: int = 1,
        em_coef: float = 0.30,
        temperature: float = 2.5,
        non_blank: bool = True,
        reweight_mcc: bool = True,
        blank_id: int = 0,
    ) -> None:
        self.model = model
        self.trainable_names = freeze_suta_ln_and_feature(self.model)
        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr)
        self.steps = int(steps)
        self.em_coef = float(em_coef)
        self.temperature = float(temperature)
        self.non_blank = bool(non_blank)
        self.reweight_mcc = bool(reweight_mcc)
        self.blank_id = int(blank_id)
        self.adapt_count = 0

    def step_utterance(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None) -> dict[str, Any]:
        self.model.eval()
        info: dict[str, Any] = {}
        for _ in range(self.steps):
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(input_values=input_values, attention_mask=attention_mask).logits
            out_lens = get_ctc_output_lengths(self.model, attention_mask, logits.shape[1], logits.shape[0])
            loss, info = compute_official_suta_loss(
                logits, out_lens, self.blank_id, self.em_coef, self.temperature, self.non_blank, self.reweight_mcc
            )
            if torch.isfinite(loss):
                loss.backward()
                self.optimizer.step()
            self.adapt_count += 1
        return info

    def get_mutable_state(self) -> dict[str, Any]:
        return {"adapt_count": int(self.adapt_count)}

    def set_mutable_state(self, state: dict[str, Any]) -> None:
        self.adapt_count = int(state.get("adapt_count", 0))


class DSUTAAdapter:
    """Official-code-aligned DSUTA (EMNLP 2024 DynamicResetSystem: slow M=5 buffer + LII Z-test reset)."""

    def __init__(
        self,
        model: nn.Module,
        processor: Any,
        lr: float = 2e-5,
        buffer_size: int = 5,
        fast_steps: int = 5,
        domain_k: int = 100,
        patience: int = 2,
        z_threshold: float = 2.0,
        em_coef: float = 0.30,
        temperature: float = 2.5,
        non_blank: bool = True,
        reweight_mcc: bool = True,
        blank_id: int = 0,
    ) -> None:
        self.model = model
        self.processor = processor
        self.trainable_names = freeze_suta_ln_and_feature(self.model)
        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr)
        self.init_weights = _extract_param_dict(self.model, self.trainable_names)
        self.init_opt = copy.deepcopy(self.optimizer.state_dict())

        self.M = int(buffer_size)
        self.fast_steps = int(fast_steps)
        self.K = int(domain_k)
        self.patience = int(patience)
        self.z_threshold = float(z_threshold)
        self.em_coef = float(em_coef)
        self.temperature = float(temperature)
        self.non_blank = bool(non_blank)
        self.reweight_mcc = bool(reweight_mcc)
        self.blank_id = int(blank_id)

        self.timestep = 0
        self.t_last_reset = 0
        self.fail_cnt = 0
        self.buffer: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        self.domain_weights: dict[str, torch.Tensor] | None = None
        self.domain_stats: list[float] = []
        self.stat_mu: float | None = None
        self.stat_std: float | None = None
        self.reset_steps: list[int] = []

    def _eval_suta_loss_value(
        self,
        weights: dict[str, torch.Tensor],
        input_values: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> float:
        _load_param_dict(self.model, weights)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(input_values=input_values, attention_mask=attention_mask).logits
            out_lens = get_ctc_output_lengths(self.model, attention_mask, logits.shape[1], logits.shape[0])
            _, info = compute_official_suta_loss(
                logits, out_lens, self.blank_id, self.em_coef, self.temperature, self.non_blank, self.reweight_mcc
            )
        return float(info["total_loss"])

    def _compute_lii_list(self, samples: list[tuple[torch.Tensor, torch.Tensor | None]]) -> list[float]:
        assert self.domain_weights is not None
        cur_w = _extract_param_dict(self.model, self.trainable_names)
        liis = []
        for iv, am in samples:
            l_init = self._eval_suta_loss_value(self.init_weights, iv, am)
            l_dom = self._eval_suta_loss_value(self.domain_weights, iv, am)
            liis.append(l_dom - l_init)
        _load_param_dict(self.model, cur_w)
        return liis

    def step_utterance(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None) -> dict[str, Any]:
        iv_cpu = input_values.detach().cpu()
        am_cpu = attention_mask.detach().cpu() if attention_mask is not None else None
        self.buffer.append((iv_cpu, am_cpu))
        did_reset = False
        did_slow_update = False

        next_step = self.timestep + 1
        dev = next(self.model.parameters()).device

        if next_step % self.M == 0:
            should_reset = False
            if self.stat_mu is not None and self.stat_std is not None and self.domain_weights is not None:
                buf_dev = [(x.to(dev), m.to(dev) if m is not None else None) for x, m in self.buffer]
                liis = self._compute_lii_list(buf_dev)
                mean_lii = statistics.mean(liis)
                denom = max(self.stat_std, 1e-8) / math.sqrt(len(liis))
                z_score = (mean_lii - self.stat_mu) / denom
                if z_score > self.z_threshold:
                    self.fail_cnt += 1
                else:
                    self.fail_cnt = 0
                should_reset = self.fail_cnt >= self.patience

            if should_reset:
                _load_param_dict(self.model, self.init_weights)
                self.optimizer.load_state_dict(copy.deepcopy(self.init_opt))
                self.domain_weights = None
                self.stat_mu = None
                self.stat_std = None
                self.domain_stats = []
                self.t_last_reset = next_step
                self.fail_cnt = 0
                self.reset_steps.append(next_step)
                did_reset = True
            else:
                self.model.eval()
                self.optimizer.zero_grad(set_to_none=True)
                denom_scale = float(len(self.buffer))
                for iv_b, am_b in self.buffer:
                    iv_d = iv_b.to(dev)
                    am_d = am_b.to(dev) if am_b is not None else None
                    logits = self.model(input_values=iv_d, attention_mask=am_d).logits
                    out_lens = get_ctc_output_lengths(self.model, am_d, logits.shape[1], logits.shape[0])
                    loss, _ = compute_official_suta_loss(
                        logits, out_lens, self.blank_id, self.em_coef, self.temperature, self.non_blank, self.reweight_mcc
                    )
                    if torch.isfinite(loss):
                        (loss / denom_scale).backward()
                self.optimizer.step()
                did_slow_update = True
            self.buffer.clear()

        # Domain construction stage matching dsuta_reset.py lines 156-165
        if next_step == self.t_last_reset + (self.K // 2):
            self.domain_weights = _extract_param_dict(self.model, self.trainable_names)
        elif self.t_last_reset + (self.K // 2) <= next_step < self.t_last_reset + self.K and self.domain_weights is not None:
            self.domain_stats.extend(self._compute_lii_list([(input_values, attention_mask)]))
        if next_step == self.t_last_reset + self.K and len(self.domain_stats) >= 2:
            self.stat_mu = statistics.mean(self.domain_stats)
            self.stat_std = max(statistics.stdev(self.domain_stats), 1e-8)
            self.domain_stats = []

        self.timestep = next_step
        return {"timestep": next_step, "did_reset": did_reset, "did_slow_update": did_slow_update}

    def adapt_and_predict_fast(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None) -> str:
        """Tier 2 reference helper: copy current slow model, adapt N=fast_steps on single test clip, decode, restore slow."""
        slow_w = _extract_param_dict(self.model, self.trainable_names)
        slow_opt = copy.deepcopy(self.optimizer.state_dict())
        self.model.eval()
        for _ in range(self.fast_steps):
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(input_values=input_values, attention_mask=attention_mask).logits
            out_lens = get_ctc_output_lengths(self.model, attention_mask, logits.shape[1], logits.shape[0])
            loss, _ = compute_official_suta_loss(
                logits, out_lens, self.blank_id, self.em_coef, self.temperature, self.non_blank, self.reweight_mcc
            )
            if torch.isfinite(loss):
                loss.backward()
                self.optimizer.step()
        with torch.no_grad():
            logits = self.model(input_values=input_values, attention_mask=attention_mask).logits
            text = self.processor.batch_decode(torch.argmax(logits, dim=-1))[0]
        _load_param_dict(self.model, slow_w)
        self.optimizer.load_state_dict(slow_opt)
        return text

    def get_mutable_state(self) -> dict[str, Any]:
        return {
            "timestep": self.timestep,
            "t_last_reset": self.t_last_reset,
            "fail_cnt": self.fail_cnt,
            "buffer": copy.deepcopy(self.buffer),
            "domain_weights": {k: v.clone() for k, v in self.domain_weights.items()} if self.domain_weights else None,
            "domain_stats": list(self.domain_stats),
            "stat_mu": self.stat_mu,
            "stat_std": self.stat_std,
            "reset_steps": list(self.reset_steps),
        }

    def set_mutable_state(self, state: dict[str, Any]) -> None:
        self.timestep = int(state["timestep"])
        self.t_last_reset = int(state["t_last_reset"])
        self.fail_cnt = int(state["fail_cnt"])
        self.buffer = copy.deepcopy(state["buffer"])
        dw = state["domain_weights"]
        self.domain_weights = {k: v.clone() for k, v in dw.items()} if dw else None
        self.domain_stats = list(state["domain_stats"])
        self.stat_mu = state["stat_mu"]
        self.stat_std = state["stat_std"]
        self.reset_steps = list(state["reset_steps"])


class AWMCAdapter:
    """ASR-TTA code reproduction of AWMC (Anchor-Chaser-Leader with BitFit+LN, alpha=0.999)."""

    def __init__(
        self,
        model: nn.Module,
        processor: Any,
        lr: float = 2e-4,
        ema_alpha: float = 0.999,
        steps: int = 1,
        blank_id: int = 0,
    ) -> None:
        self.model = model  # Chaser
        self.processor = processor
        self.trainable_names = freeze_awmc_ln_and_bitfit(self.model)
        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr)
        self.anchor_weights = _extract_param_dict(self.model, self.trainable_names)
        self.leader_weights = _extract_param_dict(self.model, self.trainable_names)
        self.ema_task_vector: dict[str, torch.Tensor] | None = None
        self.alpha = float(ema_alpha)
        self.steps = int(steps)
        self.blank_id = int(blank_id)
        self.ctc_loss = nn.CTCLoss(blank=self.blank_id, reduction="mean", zero_infinity=True)

    @torch.no_grad()
    def _infer_with_weights(self, weights: dict[str, torch.Tensor], iv: torch.Tensor, am: torch.Tensor | None) -> str:
        cur = _extract_param_dict(self.model, self.trainable_names)
        _load_param_dict(self.model, weights)
        logits = self.model(input_values=iv, attention_mask=am).logits
        text = self.processor.batch_decode(torch.argmax(logits, dim=-1))[0]
        _load_param_dict(self.model, cur)
        return text

    @torch.no_grad()
    def _update_leader(self) -> None:
        cur = _extract_param_dict(self.model, self.trainable_names)
        if self.ema_task_vector is None:
            self.ema_task_vector = {n: (1.0 - self.alpha) * (cur[n] - self.anchor_weights[n]) for n in self.trainable_names}
        else:
            for n in self.trainable_names:
                tv = cur[n] - self.anchor_weights[n]
                self.ema_task_vector[n] = self.alpha * self.ema_task_vector[n] + (1.0 - self.alpha) * tv
        self.leader_weights = {n: self.anchor_weights[n] + self.ema_task_vector[n] for n in self.trainable_names}

    def step_utterance(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None) -> dict[str, Any]:
        self.model.eval()
        anchor_text = self._infer_with_weights(self.anchor_weights, input_values, attention_mask)
        losses = []
        for _ in range(self.steps):
            leader_text = self._infer_with_weights(self.leader_weights, input_values, attention_mask)
            self.optimizer.zero_grad(set_to_none=True)
            total_l = 0.0
            for txt in (anchor_text, leader_text):
                logits = self.model(input_values=input_values, attention_mask=attention_mask).logits
                log_p = logits.log_softmax(dim=-1).transpose(0, 1)  # (T, B, C)
                in_len = get_ctc_output_lengths(self.model, attention_mask, logits.shape[1], logits.shape[0])
                tgt = _encode_pseudo_text_for_ctc(txt, self.processor, logits.shape[-1], self.blank_id).to(logits.device)
                tgt_len = torch.tensor([len(tgt)], dtype=torch.long, device=logits.device)
                l_val = self.ctc_loss(log_p, tgt, in_len, tgt_len) * 0.5
                if torch.isfinite(l_val):
                    l_val.backward()
                    total_l += float(l_val.detach().item())
            self.optimizer.step()
            self._update_leader()
            losses.append(total_l)
        return {"mean_ctc_pl_loss": float(np.mean(losses)) if losses else 0.0}

    def get_mutable_state(self) -> dict[str, Any]:
        return {
            "leader_weights": {k: v.clone() for k, v in self.leader_weights.items()},
            "ema_task_vector": {k: v.clone() for k, v in self.ema_task_vector.items()} if self.ema_task_vector else None,
        }

    def set_mutable_state(self, state: dict[str, Any]) -> None:
        self.leader_weights = {k: v.clone() for k, v in state["leader_weights"].items()}
        etv = state["ema_task_vector"]
        self.ema_task_vector = {k: v.clone() for k, v in etv.items()} if etv else None


class DMSUTABankAdapter:
    """DMSUTA-inspired dynamic model-bank baseline (Wang et al. EMNLP 2025, Alg. 1, Eq. 1-5).

    Explicit Deviations from Paper (no official author code released):
    1. Table 5 reports optimum gamma_c > 1.2 (25.22% WER) whereas Sec. 4.2 prose says "2 multiples";
       we use conf_mult=1.2 (Table 5 optimum) and clamp threshold at 0.99 when conf0 > 0.825 so
       clean-speech probabilities (< 1.0) remain satisfiable without trivial fallback every step.
    2. Applies all 5 named paper audio augmentations (volume perturbation, light time-stretching,
       zero-padded time shift, STFT pitch shift, and tanh waveform distortion) in 1D/2D audio mode
       with clean deterministic fallbacks only for 3D synthetic test feature fixtures.
    3. Exact Conf_i/Var_i metric units and epsilon_c/epsilon_a maintenance bounds are unspecified in
       the paper and parameterized explicitly (max_updates=400, inactivity_limit=200).
    """

    def __init__(
        self,
        model: nn.Module,
        processor: Any,
        bank_size: int = 6,
        lr: float = 2e-5,
        ema_alpha: float = 0.94,
        n_augmentations: int = 5,
        conf_mult: float = 1.2,
        var_mult: float = 6.0,
        max_updates: int = 400,
        inactivity_limit: int = 200,
        em_coef: float = 0.30,
        temperature: float = 2.5,
        blank_id: int = 0,
        aug_seed: int = 42,
        inf_seed: int = 10007,
    ) -> None:
        self.model = model
        self.processor = processor
        self.trainable_names = freeze_suta_ln_and_feature(self.model)
        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=lr)

        self.init_weights = _extract_param_dict(self.model, self.trainable_names)
        self.init_opt = copy.deepcopy(self.optimizer.state_dict())

        self.bank_size = int(bank_size)
        self.ema_alpha = float(ema_alpha)
        self.n_aug = int(n_augmentations)
        self.conf_mult = float(conf_mult)
        self.var_mult = float(var_mult)
        self.max_updates = int(max_updates)
        self.inactivity_limit = int(inactivity_limit)
        self.em_coef = float(em_coef)
        self.temperature = float(temperature)
        self.blank_id = int(blank_id)
        self.train_aug_rng = np.random.default_rng(aug_seed)
        self.inf_seed = int(inf_seed)

        self.bank_weights: list[dict[str, torch.Tensor]] = [
            {k: v.clone() for k, v in self.init_weights.items()} for _ in range(self.bank_size)
        ]
        self.bank_opts: list[dict[str, Any]] = [copy.deepcopy(self.init_opt) for _ in range(self.bank_size)]
        self.active_mask: list[bool] = [i == 0 for i in range(self.bank_size)]  # Lazy start per Fig. 2
        self.update_counts: list[int] = [0 for _ in range(self.bank_size)]
        self.inactivity_counts: list[int] = [0 for _ in range(self.bank_size)]
        self.resets_count: int = 0

    @property
    def aug_rng(self) -> np.random.Generator:
        """Training augmentation RNG alias (strictly isolated from inference)."""
        return self.train_aug_rng

    def _make_inference_rng(self, clip_id: str | None = None) -> np.random.Generator:
        """Create deterministic per-clip inference RNG isolated from train_aug_rng."""
        if clip_id is None:
            return np.random.default_rng(self.inf_seed)
        digest = hashlib.sha256(f"{self.inf_seed}:{clip_id}".encode("utf-8")).digest()
        derived_seed = int.from_bytes(digest[:16], "little")
        return np.random.default_rng(derived_seed)

    @staticmethod
    def _resize_to_length(tensor_1d_or_3d: torch.Tensor, target_len: int) -> torch.Tensor:
        cur_len = tensor_1d_or_3d.shape[1]
        if cur_len == target_len:
            return tensor_1d_or_3d
        if cur_len > target_len:
            return tensor_1d_or_3d[:, :target_len]
        pad_n = target_len - cur_len
        if tensor_1d_or_3d.ndim == 2:
            return F.pad(tensor_1d_or_3d, (0, pad_n))
        return F.pad(tensor_1d_or_3d, (0, 0, 0, pad_n))

    def _augment_tensor(
        self, x: torch.Tensor, rng: np.random.Generator | None = None
    ) -> list[torch.Tensor]:
        """Apply the 5 DMSUTA paper augmentations: volume, time-stretch, time-shift, pitch-shift, distortion."""
        r = self.train_aug_rng if rng is None else rng
        l_len = int(x.shape[1])

        # 1. Volume perturbation
        gain = float(r.uniform(0.75, 1.25))
        aug_volume = x * gain

        # 2. Light time-stretching (resampled along time axis back to length L)
        rate = float(r.uniform(0.95, 1.05))
        stretched_len = max(2, int(round(l_len * rate)))
        if x.ndim == 2:
            t_st = F.interpolate(x.unsqueeze(1), size=stretched_len, mode="linear", align_corners=False).squeeze(1)
        else:
            t_st = F.interpolate(x.transpose(1, 2), size=stretched_len, mode="linear", align_corners=False).transpose(1, 2)
        aug_stretch = self._resize_to_length(t_st, l_len)

        # 3. Non-circular zero-padded time shift
        max_shift = max(1, min(800, l_len // 10))
        shift = int(r.integers(-max_shift, max_shift + 1))
        aug_shift = torch.zeros_like(x)
        if shift == 0:
            aug_shift.copy_(x)
        elif shift > 0 and shift < l_len:
            aug_shift[:, shift:] = x[:, : l_len - shift]
        elif shift < 0 and (-shift) < l_len:
            k = -shift
            aug_shift[:, : l_len - k] = x[:, k:]

        # 4. Pitch shift (spectral bin scaling via STFT on audio waveforms; fallback harmonic scale for tiny 3D features)
        pitch_factor = float(2.0 ** (r.uniform(-1.0, 1.0) / 12.0))
        if x.ndim == 2 and l_len >= 64:
            n_fft = min(400, max(32, l_len // 4))
            hop = max(8, n_fft // 4)
            win = torch.hann_window(n_fft, device=x.device)
            stft_c = torch.stft(x[0], n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
            n_bins, n_frames = stft_c.shape
            mag = torch.abs(stft_c).unsqueeze(0).unsqueeze(0)  # (1, 1, F, T)
            target_bins = max(2, int(round(n_bins * pitch_factor)))
            mag_scaled = F.interpolate(mag, size=(target_bins, n_frames), mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
            mag_fixed = torch.zeros((n_bins, n_frames), device=x.device, dtype=mag.dtype)
            keep_b = min(n_bins, target_bins)
            mag_fixed[:keep_b] = mag_scaled[:keep_b]
            phase = torch.angle(stft_c)
            new_c = torch.polar(mag_fixed, phase)
            aug_pitch = torch.istft(new_c, n_fft=n_fft, hop_length=hop, window=win, length=l_len).unsqueeze(0)
        else:
            # Tiny synthetic 3D feature tensor fallback
            aug_pitch = x * pitch_factor

        # 5. Waveform distortion (soft-clipping tanh saturation + mild sensor floor)
        drive = float(r.uniform(1.5, 3.0))
        noise = torch.from_numpy(
            r.normal(0.0, 5e-4, size=tuple(x.shape)).astype(np.float32)
        ).to(x.device)
        aug_distort = (torch.tanh(drive * x) / math.tanh(drive)) + noise

        all_augs = [aug_volume, aug_stretch, aug_shift, aug_pitch, aug_distort]
        return all_augs[: self.n_aug]

    @torch.no_grad()
    def _score_member(
        self,
        weights: dict[str, torch.Tensor],
        input_values: torch.Tensor,
        attention_mask: torch.Tensor | None,
        aug_inputs: list[torch.Tensor],
    ) -> tuple[float, float, torch.Tensor]:
        _load_param_dict(self.model, weights)
        self.model.eval()
        logits = self.model(input_values=input_values, attention_mask=attention_mask).logits
        out_lens = get_ctc_output_lengths(self.model, attention_mask, logits.shape[1], logits.shape[0])
        probs = F.softmax(logits, dim=-1)
        t_len = int(out_lens[0].item())
        valid_p = probs[0, :t_len, :]
        conf = float(valid_p.max(dim=-1).values.mean().item())

        aug_probs = []
        for ax in aug_inputs:
            alog = self.model(input_values=ax, attention_mask=attention_mask).logits
            aug_probs.append(F.softmax(alog, dim=-1)[0, :t_len, :])
        stacked = torch.stack(aug_probs, dim=0)  # (n_aug, T, C)
        var = float(stacked.var(dim=0, unbiased=False).mean().item())
        return conf, var, probs

    def select_members(
        self,
        input_values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[list[int], dict[int, torch.Tensor], float, float]:
        aug_inputs = self._augment_tensor(input_values, rng=rng)
        conf0, var0, probs0 = self._score_member(self.init_weights, input_values, attention_mask, aug_inputs)
        gamma_c = min(0.99, self.conf_mult * conf0)
        tau_v = max(1e-6, self.var_mult * max(var0, 1e-6))

        selected: list[int] = []
        member_probs: dict[int, torch.Tensor] = {}
        for idx in range(self.bank_size):
            if not self.active_mask[idx]:
                continue
            c_i, v_i, p_i = self._score_member(self.bank_weights[idx], input_values, attention_mask, aug_inputs)
            member_probs[idx] = p_i
            if c_i >= gamma_c and v_i <= tau_v:
                selected.append(idx)

        if not selected:
            # Fig. 2 + Sec. 3.4 fallback: activate next source member, or refresh most-updated active member
            inactive = [i for i, a in enumerate(self.active_mask) if not a]
            if inactive:
                pick = inactive[0]
                self.active_mask[pick] = True
            else:
                pick = max(range(self.bank_size), key=lambda i: self.update_counts[i])
                self._reset_member(pick)
            selected = [pick]
            member_probs[pick] = probs0

        return selected, member_probs, gamma_c, tau_v

    def _reset_member(self, idx: int) -> None:
        self.bank_weights[idx] = {k: v.clone() for k, v in self.init_weights.items()}
        self.bank_opts[idx] = copy.deepcopy(self.init_opt)
        self.update_counts[idx] = 0
        self.inactivity_counts[idx] = 0
        self.resets_count += 1

    def step_utterance(self, input_values: torch.Tensor, attention_mask: torch.Tensor | None = None) -> dict[str, Any]:
        selected, _, gamma_c, tau_v = self.select_members(input_values, attention_mask)
        sel_set = set(selected)
        self.model.eval()
        for idx in selected:
            prev_w = {k: v.clone() for k, v in self.bank_weights[idx].items()}
            _load_param_dict(self.model, self.bank_weights[idx])
            self.optimizer.load_state_dict(copy.deepcopy(self.bank_opts[idx]))
            self.optimizer.zero_grad(set_to_none=True)

            logits = self.model(input_values=input_values, attention_mask=attention_mask).logits
            out_lens = get_ctc_output_lengths(self.model, attention_mask, logits.shape[1], logits.shape[0])
            loss, _ = compute_official_suta_loss(logits, out_lens, self.blank_id, self.em_coef, self.temperature, True, True)
            if torch.isfinite(loss):
                loss.backward()
                self.optimizer.step()

            updated_w = _extract_param_dict(self.model, self.trainable_names)
            # Eq. (1): W_{t+1} = (1 - alpha) * W_hat_t + alpha * W_t (alpha=0.94 retains 94% historical bank weights)
            ema_w = {
                k: (1.0 - self.ema_alpha) * updated_w[k] + self.ema_alpha * prev_w[k].to(updated_w[k].device)
                for k in self.trainable_names
            }
            self.bank_weights[idx] = ema_w
            self.bank_opts[idx] = copy.deepcopy(self.optimizer.state_dict())
            self.update_counts[idx] += 1
            self.inactivity_counts[idx] = 0

        # Eq. (5) bank maintenance
        for idx in range(self.bank_size):
            if not self.active_mask[idx]:
                continue
            if idx not in sel_set:
                self.inactivity_counts[idx] += 1
            if self.update_counts[idx] > self.max_updates or self.inactivity_counts[idx] > self.inactivity_limit:
                self._reset_member(idx)

        return {"selected_members": selected, "gamma_c": gamma_c, "tau_v": tau_v, "active_count": sum(self.active_mask)}

    @torch.no_grad()
    def predict_bank_inference(
        self,
        input_values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        clip_id: str | None = None,
        return_details: bool = False,
    ) -> tuple[str, list[int]] | dict[str, Any]:
        """Frozen bank ensemble inference isolated from train_aug_rng and restoring self.model params."""
        was_training = self.model.training
        caller_weights = _extract_param_dict(self.model, self.trainable_names)
        inf_rng = self._make_inference_rng(clip_id)
        aug_inputs = self._augment_tensor(input_values, rng=inf_rng)
        try:
            conf0, var0, probs0 = self._score_member(self.init_weights, input_values, attention_mask, aug_inputs)
            out_lens = get_ctc_output_lengths(self.model, attention_mask, probs0.shape[1], probs0.shape[0])
            gamma_c = min(0.99, self.conf_mult * conf0)
            tau_v = max(1e-6, self.var_mult * max(var0, 1e-6))

            probs_list = []
            picked = []
            for idx in range(self.bank_size):
                if not self.active_mask[idx]:
                    continue
                c_i, v_i, p_i = self._score_member(self.bank_weights[idx], input_values, attention_mask, aug_inputs)
                if c_i >= gamma_c and v_i <= tau_v:
                    probs_list.append(p_i)
                    picked.append(idx)
            if not probs_list:
                # Read-only fallback averages active members without mutating bank state
                for idx in range(self.bank_size):
                    if self.active_mask[idx]:
                        _, _, p_i = self._score_member(self.bank_weights[idx], input_values, attention_mask, aug_inputs)
                        probs_list.append(p_i)
                        picked.append(idx)
                if not probs_list:
                    probs_list = [probs0]
        finally:
            _load_param_dict(self.model, caller_weights)
            self.model.train(was_training)

        mean_probs = torch.stack(probs_list, dim=0).mean(dim=0)
        t_len = max(1, min(int(out_lens[0].item()), int(mean_probs.shape[1])))
        valid_p = mean_probs[0, :t_len, :].clamp_min(1e-12)
        mean_entropy = float(-(valid_p * valid_p.log()).sum(dim=-1).mean().item())
        pred_ids = torch.argmax(mean_probs, dim=-1)
        blank_ratio = float((pred_ids[0, :t_len] == self.blank_id).float().mean().item())
        mean_max_prob = float(valid_p.max(dim=-1).values.mean().item())
        hyp_text = self.processor.batch_decode(pred_ids)[0]

        if return_details:
            return {
                "hyp": hyp_text,
                "picked": picked,
                "mean_probs": mean_probs,
                "mean_entropy": mean_entropy,
                "blank_ratio": blank_ratio,
                "mean_max_prob": mean_max_prob,
                "metrics_source": "ensemble_mean_probs",
                "inference_clip_id": clip_id,
            }
        return hyp_text, picked

    def get_mutable_state(self) -> dict[str, Any]:
        return {
            "bank_weights": [{k: v.clone() for k, v in bw.items()} for bw in self.bank_weights],
            "bank_opts": copy.deepcopy(self.bank_opts),
            "active_mask": list(self.active_mask),
            "update_counts": list(self.update_counts),
            "inactivity_counts": list(self.inactivity_counts),
            "resets_count": int(self.resets_count),
            "aug_rng_state": copy.deepcopy(self.train_aug_rng.bit_generator.state),
        }

    def set_mutable_state(self, state: dict[str, Any]) -> None:
        self.bank_weights = [{k: v.clone() for k, v in bw.items()} for bw in state["bank_weights"]]
        self.bank_opts = copy.deepcopy(state["bank_opts"])
        self.active_mask = list(state["active_mask"])
        self.update_counts = list(state["update_counts"])
        self.inactivity_counts = list(state["inactivity_counts"])
        self.resets_count = int(state["resets_count"])
        self.train_aug_rng.bit_generator.state = copy.deepcopy(state["aug_rng_state"])
