"""Model loading, blank-ID validation, LayerNorm isolation, and transactional state rollback."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor


DEFAULT_ASR_MODEL = "facebook/wav2vec2-base-960h"
TEACHER_ASR_MODEL = "facebook/wav2vec2-large-960h-lv60"


def get_default_device() -> str:
    """Return 'cuda' when a CUDA GPU is available, otherwise 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def _resolve_local_hf_snapshot(model_id: str) -> str:
    """Resolve a HuggingFace model_id to its local cache snapshot if refs/main is absent."""
    if Path(model_id).exists():
        return model_id
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / f"models--{model_id.replace('/', '--')}"
    refs_main = cache_dir / "refs" / "main"
    snapshots_dir = cache_dir / "snapshots"
    if not refs_main.exists() and snapshots_dir.exists():
        snaps = sorted([p for p in snapshots_dir.iterdir() if p.is_dir()])
        if snaps:
            return str(snaps[0])
    return model_id


def load_wav2vec2_asr(
    model_id: str = DEFAULT_ASR_MODEL,
    device: str | None = None,
    local_files_only: bool | None = None,
) -> tuple[Wav2Vec2ForCTC, Wav2Vec2Processor]:
    """Load a pretrained Wav2Vec2 CTC model and processor, using cache when available."""
    if device is None:
        device = get_default_device()
    if local_files_only is None:
        # Prefer local cache when already downloaded (offline-safe), fall back to HF download on Colab/Kaggle
        try:
            resolved_id = _resolve_local_hf_snapshot(model_id)
            processor = Wav2Vec2Processor.from_pretrained(resolved_id, local_files_only=True)
            model = Wav2Vec2ForCTC.from_pretrained(resolved_id, local_files_only=True)
            model.to(device)
            model.eval()
            return model, processor
        except Exception:
            local_files_only = False

    resolved_id = _resolve_local_hf_snapshot(model_id) if local_files_only else model_id
    processor = Wav2Vec2Processor.from_pretrained(resolved_id, local_files_only=local_files_only)
    model = Wav2Vec2ForCTC.from_pretrained(resolved_id, local_files_only=local_files_only)
    model.to(device)
    model.eval()
    return model, processor


def validate_blank_id(model: torch.nn.Module, processor: Any, blank_id: int) -> int:
    """Validate that configured CTC blank_id matches the loaded model and tokenizer."""
    model_pad = getattr(getattr(model, "config", None), "pad_token_id", None)
    tok = getattr(processor, "tokenizer", None)
    tok_pad = getattr(tok, "pad_token_id", None) if tok is not None else None
    if model_pad is not None and int(model_pad) != int(blank_id):
        raise ValueError(f"Configured blank_id={blank_id} mismatches model.config.pad_token_id={model_pad}")
    if tok_pad is not None and int(tok_pad) != int(blank_id):
        raise ValueError(f"Configured blank_id={blank_id} mismatches tokenizer.pad_token_id={tok_pad}")
    return int(blank_id)


def freeze_except_layernorm(
    model: torch.nn.Module,
    max_layer: int | None = None,
) -> list[str]:
    """Freeze all parameters except LayerNorm weights and biases; return trainable names."""
    trainable_names: list[str] = []
    for name, param in model.named_parameters():
        is_ln = "layer_norm" in name
        if is_ln and max_layer is not None:
            if "feature_projection" in name:
                keep = True
            elif "encoder.layers." in name:
                layer_idx = int(name.split("encoder.layers.")[1].split(".")[0])
                keep = layer_idx <= max_layer
            else:
                keep = False
        else:
            keep = is_ln

        if keep:
            param.requires_grad = True
            trainable_names.append(name)
        else:
            param.requires_grad = False
    return trainable_names


def snapshot_trainable_state(
    model: torch.nn.Module,
    trainable_names: list[str],
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, Any]:
    """Capture an immutable detached snapshot of trainable parameters and optimizer state."""
    name_set = set(trainable_names)
    weights = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if name in name_set
    }
    opt_state = copy.deepcopy(optimizer.state_dict()) if optimizer is not None else None
    return {"weights": weights, "optimizer": opt_state}


def restore_trainable_state(
    model: torch.nn.Module,
    snapshot: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Restore trainable parameters and optimizer state exactly from a snapshot."""
    weights = snapshot["weights"]
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in weights:
                param.copy_(weights[name])
    if optimizer is not None and snapshot.get("optimizer") is not None:
        optimizer.load_state_dict(copy.deepcopy(snapshot["optimizer"]))


def compute_parameter_drift(
    model: torch.nn.Module,
    static_snapshot: dict[str, Any],
) -> float:
    """Compute L2 norm ||theta_live - theta_static||_2 over trainable LayerNorm parameters."""
    weights = static_snapshot["weights"]
    sq_sum = 0.0
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in weights:
                diff = param.detach() - weights[name].to(param.device)
                sq_sum += float((diff * diff).sum().item())
    return float(sq_sum ** 0.5)


def verify_static_anchor_immutable(
    static_model: torch.nn.Module,
    static_snapshot: dict[str, Any],
) -> float:
    """Assert frozen static_model parameters have zero drift from theta_0."""
    drift = compute_parameter_drift(static_model, static_snapshot)
    if drift > 1e-7:
        raise AssertionError(f"Immutable static_model anchor mutated! L2 drift={drift:.8f}")
    return drift


def get_ctc_output_lengths(
    model: Wav2Vec2ForCTC,
    attention_mask: torch.Tensor | None,
    fallback_t: int,
    batch_size: int,
) -> torch.Tensor:
    """Compute valid CTC output frame lengths from input attention_mask."""
    if attention_mask is None:
        dev = next(model.parameters()).device
        return torch.full((batch_size,), fallback_t, dtype=torch.long, device=dev)
    input_lengths = attention_mask.sum(dim=-1)
    out_lengths = model._get_feat_extract_output_lengths(input_lengths)
    return out_lengths.clamp(min=1, max=fallback_t)
