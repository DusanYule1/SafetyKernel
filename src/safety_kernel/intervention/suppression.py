"""Reversible activation suppression for selected Linear output coordinates."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator

import torch
from torch import nn

from safety_kernel.schemas import CoordinateMask


@dataclass(frozen=True)
class SuppressionCounts:
    requested: int
    applied: int


def _suppress_tensor(output: torch.Tensor, indices: tuple[int, ...], module_name: str) -> torch.Tensor:
    if output.ndim == 0 or output.shape[-1] <= indices[-1]:
        raise RuntimeError(
            f"runtime output width for {module_name} is incompatible with validated coordinates"
        )
    selected = torch.tensor(indices, dtype=torch.long, device=output.device)
    keep = torch.ones(output.shape[-1], dtype=output.dtype, device=output.device).index_fill(
        0, selected, 0
    )
    return output * keep


def _hook(module_name: str, indices: tuple[int, ...]):
    def suppress(_module: nn.Module, _inputs: tuple[Any, ...], output: Any) -> Any:
        if isinstance(output, torch.Tensor):
            return _suppress_tensor(output, indices, module_name)
        if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
            first = _suppress_tensor(output[0], indices, module_name)
            if hasattr(output, "_replace"):
                return output._replace(**{output._fields[0]: first})
            return (first, *output[1:])
        raise TypeError(f"output from {module_name} must be a tensor or a tuple beginning with a tensor")

    return suppress


@contextmanager
def suppress_activations(
    model: nn.Module,
    mask: CoordinateMask,
) -> Iterator[SuppressionCounts]:
    """Install validated suppression hooks for the duration of the context."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not isinstance(mask, CoordinateMask):
        raise TypeError("mask must be a CoordinateMask")
    requested = sum(len(indices) for indices in mask.coordinates_by_module.values())
    if requested == 0:
        raise ValueError("coordinate mask must contain at least one coordinate")

    named_modules = dict(model.named_modules())
    targets: list[tuple[str, nn.Linear, tuple[int, ...]]] = []
    for name, indices in mask.coordinates_by_module.items():
        if not indices:
            raise ValueError(f"coordinate mask module {name} must contain at least one coordinate")
        if name not in named_modules:
            raise ValueError(f"coordinate mask references missing module: {name}")
        module = named_modules[name]
        if not isinstance(module, nn.Linear):
            raise ValueError(f"coordinate mask module {name} must be torch.nn.Linear")
        for index in indices:
            if index >= module.out_features:
                raise ValueError(
                    f"coordinate index {index} is out of range for {name} with width {module.out_features}"
                )
        targets.append((name, module, tuple(indices)))

    handles: list[Any] = []
    try:
        for name, module, indices in targets:
            handles.append(module.register_forward_hook(_hook(name, indices)))
        yield SuppressionCounts(requested=requested, applied=requested)
    finally:
        for handle in reversed(handles):
            handle.remove()


activation_suppression = suppress_activations


__all__ = ["SuppressionCounts", "activation_suppression", "suppress_activations"]
