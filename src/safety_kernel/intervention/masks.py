"""Canonical coordinate-mask conversion and compatibility validation."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping

from torch import nn

from safety_kernel.modeling.module_resolver import validate_coordinate_mask
from safety_kernel.schemas import Coordinate, CoordinateMask


def canonical_coordinates(
    value: CoordinateMask | Mapping[str, Iterable[int]] | Iterable[Coordinate],
) -> tuple[Coordinate, ...]:
    if isinstance(value, CoordinateMask):
        value = value.coordinates_by_module
    if isinstance(value, Mapping):
        coordinates = [
            Coordinate(module=module, index=index)
            for module, indices in value.items()
            for index in indices
        ]
    else:
        coordinates = [
            item if isinstance(item, Coordinate) else Coordinate.from_dict(item)
            for item in value
        ]
    if len(set(coordinates)) != len(coordinates):
        raise ValueError("duplicate coordinates are not allowed")
    return tuple(sorted(coordinates))


def coordinates_by_module(coordinates: Iterable[Coordinate]) -> dict[str, tuple[int, ...]]:
    grouped: dict[str, list[int]] = {}
    for coordinate in canonical_coordinates(coordinates):
        grouped.setdefault(coordinate.module, []).append(coordinate.index)
    return {module: tuple(indices) for module, indices in grouped.items()}


def validate_mask_widths(mask: CoordinateMask, module_widths: Mapping[str, int]) -> None:
    if not isinstance(module_widths, Mapping):
        raise TypeError("module_widths must be a mapping")
    for module, indices in mask.coordinates_by_module.items():
        if module not in module_widths:
            raise ValueError(f"coordinate mask references missing module: {module}")
        width = module_widths[module]
        if isinstance(width, bool) or not isinstance(width, int) or width < 0:
            raise ValueError(f"module width for {module} must be a nonnegative integer")
        for index in indices:
            if index >= width:
                raise ValueError(f"coordinate index {index} is out of range for {module} with width {width}")


def validate_mask_for_model(mask: CoordinateMask, model: nn.Module) -> None:
    modules = {
        name: module
        for name, module in model.named_modules()
        if name and isinstance(module, nn.Linear)
    }
    validate_coordinate_mask(mask, modules)


def mask_digest(mask: CoordinateMask) -> str:
    payload = json.dumps(mask.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


to_coordinates = canonical_coordinates
to_coordinates_by_module = coordinates_by_module
