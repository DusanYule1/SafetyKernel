"""Strict regex-based discovery of linear model modules."""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

from torch import nn


def resolve_linear_modules(
    model: nn.Module,
    patterns: Iterable[str],
    *,
    expected_layer_count: int | None = None,
) -> dict[str, nn.Linear]:
    """Resolve matching Linear modules in deterministic name order."""
    raw_patterns = list(patterns)
    if not raw_patterns or any(not isinstance(pattern, str) or not pattern for pattern in raw_patterns):
        raise ValueError("patterns must contain non-empty regular expressions")
    if len(set(raw_patterns)) != len(raw_patterns):
        raise ValueError("duplicate module patterns are not allowed")
    try:
        compiled = [re.compile(pattern) for pattern in raw_patterns]
    except re.error as error:
        raise ValueError(f"invalid module pattern: {error}") from error

    named_linears = sorted(
        ((name, module) for name, module in model.named_modules() if name and isinstance(module, nn.Linear)),
        key=lambda item: item[0],
    )
    matched_by_pattern: list[list[tuple[str, nn.Linear]]] = [
        [(name, module) for name, module in named_linears if pattern.search(name)]
        for pattern in compiled
    ]
    for pattern, matches in zip(raw_patterns, matched_by_pattern):
        if not matches:
            raise ValueError(f"module pattern {pattern!r} matched no Linear modules")
    resolved = dict(sorted({name: module for matches in matched_by_pattern for name, module in matches}.items()))
    if expected_layer_count is not None:
        if isinstance(expected_layer_count, bool) or not isinstance(expected_layer_count, int) or expected_layer_count < 0:
            raise ValueError("expected layer coverage must be a nonnegative integer")
        if len(resolved) != expected_layer_count:
            raise ValueError(
                f"module coverage mismatch: expected {expected_layer_count}, matched {len(resolved)}"
            )
    return resolved


def linear_output_dimension(module: nn.Linear) -> int:
    if not isinstance(module, nn.Linear):
        raise TypeError("module must be torch.nn.Linear")
    return module.out_features


def validate_coordinate_mask(mask: Any, modules: Mapping[str, nn.Linear]) -> None:
    """Validate every mask module and output-coordinate index."""
    coordinates = getattr(mask, "coordinates_by_module", None)
    if not isinstance(coordinates, Mapping):
        raise TypeError("mask must provide coordinates_by_module")
    for name, indices in coordinates.items():
        if name not in modules:
            raise ValueError(f"coordinate mask references missing module: {name}")
        width = linear_output_dimension(modules[name])
        for index in indices:
            if isinstance(index, bool) or not isinstance(index, int) or index < 0 or index >= width:
                raise ValueError(f"coordinate index {index!r} is out of range for {name} with width {width}")
