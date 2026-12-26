"""Atomic transactional state capture and restoration across model, optimizer, scheduler, controller, bank/buffers, and RNGs."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class AtomicStateSnapshot:
    """Complete mutable execution snapshot for zero-leakage transactional rollback."""

    weights: dict[str, torch.Tensor]
    optimizer_state: dict[str, Any] | None
    scheduler_state: dict[str, Any] | None
    controller_state: dict[str, Any]
    adapter_state: dict[str, Any]
    rng_state: dict[str, Any]
    scaler_state: dict[str, Any] | None = None
    np_generator_state: dict[str, Any] | None = None


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy legacy/Generator, PyTorch CPU, and CUDA RNG states (fail closed on CUDA errors)."""
    cuda_states = None
    if torch.cuda.is_available():
        cuda_states = [s.clone() for s in torch.cuda.get_rng_state_all()]
        if not cuda_states:
            raise RuntimeError("CUDA is available but torch.cuda.get_rng_state_all() returned no device RNG states.")
    return {
        "python": copy.deepcopy(random.getstate()),
        "numpy": copy.deepcopy(np.random.get_state()),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": cuda_states,
    }


def restore_rng_state(rng_state: dict[str, Any]) -> None:
    """Restore Python, NumPy, PyTorch CPU, and CUDA RNG states atomically (fail closed on CUDA mismatch)."""
    if rng_state.get("python") is not None:
        random.setstate(copy.deepcopy(rng_state["python"]))
    if rng_state.get("numpy") is not None:
        np.random.set_state(copy.deepcopy(rng_state["numpy"]))
    if rng_state.get("torch_cpu") is not None:
        torch.set_rng_state(rng_state["torch_cpu"].clone())
    if torch.cuda.is_available():
        cuda_states = rng_state.get("torch_cuda")
        expected_devs = int(torch.cuda.device_count())
        if not cuda_states or len(cuda_states) != expected_devs:
            raise RuntimeError(
                f"CUDA RNG rollback failure: snapshot has {len(cuda_states) if cuda_states else 0} states, "
                f"expected {expected_devs} CUDA device(s)."
            )
        torch.cuda.set_rng_state_all([s.clone() for s in cuda_states])


def capture_atomic_state(
    model: torch.nn.Module | None,
    trainable_names: list[str] | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    controller_state: dict[str, Any] | None = None,
    adapter_obj: Any | None = None,
    scaler: Any | None = None,
    np_generator: np.random.Generator | None = None,
) -> AtomicStateSnapshot:
    """Capture all mutable tensors, optimizer/scheduler/scaler dicts, adapter buffers/banks, controller counters, and RNG states."""
    weights: dict[str, torch.Tensor] = {}
    if model is not None:
        name_set = set(trainable_names) if trainable_names is not None else {
            n for n, p in model.named_parameters() if p.requires_grad
        }
        weights = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if name in name_set
        }
    opt_state = copy.deepcopy(optimizer.state_dict()) if optimizer is not None else None
    sched_state = copy.deepcopy(scheduler.state_dict()) if scheduler is not None else None
    scaler_state = copy.deepcopy(scaler.state_dict()) if scaler is not None and hasattr(scaler, "state_dict") else None
    np_gen_state = copy.deepcopy(np_generator.bit_generator.state) if np_generator is not None else None
    ctrl_copy = copy.deepcopy(controller_state or {})
    adapter_copy = copy.deepcopy(adapter_obj.get_mutable_state()) if adapter_obj is not None and hasattr(adapter_obj, "get_mutable_state") else {}
    return AtomicStateSnapshot(
        weights=weights,
        optimizer_state=opt_state,
        scheduler_state=sched_state,
        scaler_state=scaler_state,
        controller_state=ctrl_copy,
        adapter_state=adapter_copy,
        rng_state=capture_rng_state(),
        np_generator_state=np_gen_state,
    )


def _hash_nested_obj(h: Any, obj: Any) -> None:
    import hashlib as _hl  # noqa: F401
    if obj is None or isinstance(obj, (bool, int, float, str)):
        h.update(repr(obj).encode("utf-8"))
    elif torch.is_tensor(obj):
        t = obj.detach().cpu().contiguous()
        h.update(str(t.dtype).encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(t.numpy().tobytes())
    elif isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    elif isinstance(obj, dict):
        for k in sorted(obj.keys(), key=lambda x: str(x)):
            _hash_nested_obj(h, k)
            _hash_nested_obj(h, obj[k])
    elif isinstance(obj, (list, tuple)):
        h.update(b"[")
        for item in obj:
            _hash_nested_obj(h, item)
        h.update(b"]")
    else:
        h.update(repr(obj).encode("utf-8"))


def compute_state_sha256(snapshot: AtomicStateSnapshot) -> str:
    """Compute a deterministic SHA-256 digest covering every restored tensor, optimizer, scheduler, scaler, bank, and RNG domain."""
    import hashlib

    h = hashlib.sha256()
    _hash_nested_obj(h, snapshot.weights)
    _hash_nested_obj(h, snapshot.optimizer_state)
    _hash_nested_obj(h, snapshot.scheduler_state)
    _hash_nested_obj(h, snapshot.scaler_state)
    _hash_nested_obj(h, snapshot.controller_state)
    _hash_nested_obj(h, snapshot.adapter_state)
    _hash_nested_obj(h, snapshot.rng_state)
    _hash_nested_obj(h, snapshot.np_generator_state)
    return h.hexdigest()


def restore_atomic_state(
    snapshot: AtomicStateSnapshot,
    model: torch.nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any | None = None,
    controller_target: dict[str, Any] | None = None,
    adapter_obj: Any | None = None,
    scaler: Any | None = None,
    np_generator: np.random.Generator | None = None,
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Atomically restore weights, optimizer, scheduler, AMP scaler, adapter bank/buffers, controller counters, and RNGs."""
    if model is not None and snapshot.weights:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in snapshot.weights:
                    param.copy_(snapshot.weights[name].to(param.device))
    if optimizer is not None and snapshot.optimizer_state is not None:
        optimizer.load_state_dict(copy.deepcopy(snapshot.optimizer_state))
    if scheduler is not None and snapshot.scheduler_state is not None:
        scheduler.load_state_dict(copy.deepcopy(snapshot.scheduler_state))
    if scaler is not None and snapshot.scaler_state is not None and hasattr(scaler, "load_state_dict"):
        scaler.load_state_dict(copy.deepcopy(snapshot.scaler_state))
    if np_generator is not None and snapshot.np_generator_state is not None:
        np_generator.bit_generator.state = copy.deepcopy(snapshot.np_generator_state)
    if controller_target is not None:
        controller_target.clear()
        controller_target.update(copy.deepcopy(snapshot.controller_state))
    if adapter_obj is not None and hasattr(adapter_obj, "set_mutable_state"):
        adapter_obj.set_mutable_state(copy.deepcopy(snapshot.adapter_state))
    if restore_rng:
        restore_rng_state(snapshot.rng_state)
    return copy.deepcopy(snapshot.controller_state)
