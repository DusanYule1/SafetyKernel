"""Deterministic module-matched random coordinate controls."""

from __future__ import annotations

from bisect import bisect_right
from builtins import range as _range
import random
from typing import Iterable, Mapping

from safety_kernel.schemas import CoordinateMask

from .masks import mask_digest, validate_mask_widths


def _coordinate_from_allowed_rank(rank: int, excluded: tuple[int, ...]) -> int:
    """Map a zero-based rank in the allowed set to its coordinate."""
    low = rank
    high = rank + len(excluded)
    target_count = rank + 1
    while low < high:
        middle = (low + high) // 2
        allowed_through_middle = middle + 1 - bisect_right(excluded, middle)
        if allowed_through_middle >= target_count:
            high = middle
        else:
            low = middle + 1
    return low


def _sample_ranks(generator: random.Random, population: int, count: int) -> tuple[int, ...]:
    """Floyd-sample ranks without constructing a candidate sequence or requiring ssize_t length."""
    selected: set[int] = set()
    for upper in _range(population - count, population):
        candidate = generator.randrange(upper + 1)
        selected.add(upper if candidate in selected else candidate)
    return tuple(selected)


def generate_random_controls(
    source_mask: CoordinateMask,
    module_widths: Mapping[str, int],
    *,
    seeds: Iterable[int],
    exclude_source: bool = True,
) -> list[CoordinateMask]:
    """Sample each module independently without replacement or global RNG state."""
    try:
        seed_values = tuple(sorted(seeds))
    except TypeError as error:
        raise ValueError("seeds must be nonnegative integers") from error
    if not seed_values:
        raise ValueError("seeds must be nonempty")
    if any(isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 for seed in seed_values):
        raise ValueError("seeds must be nonnegative integers")
    if len(set(seed_values)) != len(seed_values):
        raise ValueError("seeds must be unique")
    if not isinstance(exclude_source, bool):
        raise ValueError("exclude_source must be boolean")
    validate_mask_widths(source_mask, module_widths)

    exclusions: dict[str, tuple[int, ...]] = {}
    available_counts: dict[str, int] = {}
    for module in sorted(source_mask.coordinates_by_module):
        source_indices = source_mask.coordinates_by_module[module]
        excluded = tuple(source_indices) if exclude_source else ()
        available_count = module_widths[module] - len(excluded)
        if available_count < len(source_indices):
            raise ValueError(f"insufficient candidates in module {module}")
        exclusions[module] = excluded
        available_counts[module] = available_count

    source_sha256 = mask_digest(source_mask)
    controls: list[CoordinateMask] = []
    for seed in seed_values:
        generator = random.Random(seed)
        sampled: dict[str, tuple[int, ...]] = {}
        for module in sorted(source_mask.coordinates_by_module):
            count = len(source_mask.coordinates_by_module[module])
            ranks = _sample_ranks(generator, available_counts[module], count)
            sampled[module] = tuple(
                sorted(
                    _coordinate_from_allowed_rank(rank, exclusions[module])
                    for rank in ranks
                )
            )
        controls.append(
            CoordinateMask(
                schema_version=source_mask.schema_version,
                experiment_id=source_mask.experiment_id,
                config_sha256=source_mask.config_sha256,
                seed=seed,
                languages=source_mask.languages,
                selection_rule=(
                    "module_matched_random_without_replacement_excluding_source"
                    if exclude_source
                    else "module_matched_random_without_replacement"
                ),
                coordinates_by_module=sampled,
                model_id=source_mask.model_id,
                model_revision=source_mask.model_revision,
                source_digests={"source_mask": source_sha256},
            )
        )
    return controls


sample_random_controls = generate_random_controls
