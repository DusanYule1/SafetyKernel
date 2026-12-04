"""Padding-aware streaming collection of Linear output statistics."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch import nn

from safety_kernel.modeling.loader import get_model_input_device

from .statistics import StreamingMoments


def masked_token_mean(activations: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean rank-3 activations across unpadded tokens for each batch row."""
    if not isinstance(activations, torch.Tensor) or activations.ndim != 3:
        raise ValueError("activations must be rank-3 [batch, sequence, coordinates]")
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.ndim != 2:
        raise ValueError("attention_mask must be rank-2")
    if attention_mask.shape != activations.shape[:2]:
        raise ValueError("attention_mask shape must match activation batch and sequence dimensions")
    reduction_dtype = torch.float64 if activations.dtype == torch.float64 else torch.float32
    reduced = activations.to(dtype=reduction_dtype)
    weights = attention_mask.to(device=activations.device, dtype=reduction_dtype)
    counts = weights.sum(dim=1)
    if torch.any(counts <= 0):
        raise ValueError("each batch row must contain at least one unmasked token")
    return (reduced * weights.unsqueeze(-1)).sum(dim=1) / counts.unsqueeze(-1)


def collect_activation_statistics(
    model: nn.Module,
    modules: Mapping[str, nn.Linear],
    prompt_batches: Iterable[Mapping[str, Any]],
    *,
    expected_widths: Mapping[str, int] | None = None,
) -> dict[str, StreamingMoments]:
    """Run prompt batches and stream target Linear output moments."""
    if not isinstance(modules, Mapping) or not modules:
        raise ValueError("modules must be a non-empty mapping")
    ordered = dict(sorted(modules.items()))
    for name, module in ordered.items():
        if not isinstance(name, str) or not name or not isinstance(module, nn.Linear):
            raise TypeError("modules must map non-empty names to torch.nn.Linear instances")
    widths = {name: module.out_features for name, module in ordered.items()}
    if expected_widths is not None:
        if set(expected_widths) != set(ordered):
            raise ValueError("expected widths must cover every target module exactly")
        for name, width in expected_widths.items():
            if isinstance(width, bool) or not isinstance(width, int) or width < 0:
                raise ValueError(f"expected width for {name} must be a nonnegative integer")
        widths = dict(expected_widths)
    moments = {name: StreamingMoments(width=width) for name, width in widths.items()}
    current_mask: torch.Tensor | None = None
    input_device: torch.device | None = None
    handles: list[Any] = []

    def make_hook(name: str):
        def hook(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> None:
            if not isinstance(output, torch.Tensor):
                raise TypeError(f"hook output for {name} must be a tensor")
            if output.ndim == 3:
                if current_mask is None:
                    raise ValueError(f"attention_mask is required for rank-3 output from {name}")
                values = masked_token_mean(output, current_mask)
            elif output.ndim == 2:
                values = output
            else:
                raise ValueError(f"hook output for {name} must be rank-2 or rank-3")
            if values.shape[1] != widths[name]:
                raise ValueError(
                    f"coordinate width mismatch for {name}: expected {widths[name]}, got {values.shape[1]}"
                )
            moments[name].update(values)

        return hook

    try:
        for name, module in ordered.items():
            handles.append(module.register_forward_hook(make_hook(name)))
        for batch in prompt_batches:
            if not isinstance(batch, Mapping):
                raise TypeError("prompt batches must contain mappings")
            if input_device is None:
                input_device = get_model_input_device(model)
            moved_batch = {
                key: value.to(input_device) if isinstance(value, torch.Tensor) else value
                for key, value in batch.items()
            }
            mask = moved_batch.get("attention_mask")
            if mask is not None and not isinstance(mask, torch.Tensor):
                raise TypeError("attention_mask must be a tensor")
            current_mask = mask
            try:
                with torch.inference_mode():
                    model(**moved_batch)
            finally:
                current_mask = None
    finally:
        for handle in handles:
            handle.remove()
    return moments
