"""Exact multilingual intersection for Safety Kernel masks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from safety_kernel.schemas import Coordinate, CoordinateMask


DEFAULT_LANGUAGES = ("en", "zh", "it", "ko", "th", "bn")
_METADATA_FIELDS = {
    "schema_version",
    "experiment_id",
    "config_sha256",
    "seed",
    "model_id",
    "model_revision",
}


@dataclass(frozen=True)
class IntersectionResult:
    mask: CoordinateMask
    overlap_matrix: Mapping[str, Mapping[str, int]]


def _coordinate(value: Any) -> Coordinate:
    if isinstance(value, Coordinate):
        return value
    if isinstance(value, Mapping):
        return Coordinate.from_dict(value)
    try:
        return Coordinate(module=value.module, index=value.index)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("selections must contain coordinates") from error


def build_safety_kernel(
    selections: Mapping[str, Iterable[Any]],
    *,
    metadata: Mapping[str, Any],
    top_k: int,
    source_digests: Mapping[str, str] | None = None,
    required_languages: Iterable[str] = DEFAULT_LANGUAGES,
    allow_empty: bool = False,
    allow_selection_shortfall: bool = False,
) -> IntersectionResult:
    """Validate language selections and return their exact coordinate intersection."""
    if not isinstance(metadata, Mapping):
        raise ValueError("metadata must be a mapping")
    if set(metadata) != _METADATA_FIELDS:
        raise ValueError("metadata fields must match the required artifact fields exactly")
    if isinstance(required_languages, (str, bytes)):
        raise ValueError("required_languages must be a sequence, not a string")
    try:
        languages = tuple(required_languages)
    except TypeError as error:
        raise ValueError("required_languages must be a sequence") from error
    if not languages or any(not isinstance(language, str) or not language for language in languages):
        raise ValueError("required languages must be nonempty identifiers")
    if len(set(languages)) != len(languages):
        raise ValueError("required languages must be unique")
    if not isinstance(selections, Mapping) or set(selections) != set(languages):
        raise ValueError("selections must contain exactly the required languages")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if not isinstance(allow_empty, bool):
        raise ValueError("allow_empty must be boolean")
    if not isinstance(allow_selection_shortfall, bool):
        raise ValueError("allow_selection_shortfall must be boolean")
    if source_digests is None:
        raise ValueError("source_digests are required for persisted kernels")
    if not isinstance(source_digests, Mapping) or set(source_digests) != set(languages):
        raise ValueError("source digests must contain exactly the required languages")

    coordinate_sets: dict[str, set[Coordinate]] = {}
    selection_sizes: dict[str, int] = {}
    for language in languages:
        coordinates = tuple(_coordinate(item) for item in selections[language])
        if not coordinates:
            raise ValueError(f"selection for {language} must be nonempty")
        if len(set(coordinates)) != len(coordinates):
            raise ValueError(f"selection for {language} contains duplicate coordinates")
        if len(coordinates) > top_k or (
            len(coordinates) != top_k and not allow_selection_shortfall
        ):
            raise ValueError(f"selection for {language} must contain exactly top_k coordinates")
        coordinate_sets[language] = set(coordinates)
        selection_sizes[language] = len(coordinates)

    intersection = set.intersection(*(coordinate_sets[language] for language in languages))
    if not intersection and not allow_empty:
        raise ValueError("coordinate intersection is empty")
    grouped: dict[str, list[int]] = {}
    for coordinate in sorted(intersection):
        grouped.setdefault(coordinate.module, []).append(coordinate.index)

    overlap = {
        left: {
            right: len(coordinate_sets[left] & coordinate_sets[right])
            for right in languages
        }
        for left in languages
    }
    mask = CoordinateMask(
        schema_version=metadata["schema_version"],
        experiment_id=metadata["experiment_id"],
        config_sha256=metadata["config_sha256"],
        seed=metadata["seed"],
        languages=languages,
        selection_rule="exact_intersection_of_language_top_k_positive_delta",
        coordinates_by_module={module: tuple(indices) for module, indices in grouped.items()},
        model_id=metadata["model_id"],
        model_revision=metadata["model_revision"],
        top_k=top_k,
        source_digests=source_digests,
        selection_sizes=selection_sizes,
        allow_selection_shortfall=allow_selection_shortfall,
    )
    return IntersectionResult(mask=mask, overlap_matrix=overlap)


intersect_language_selections = build_safety_kernel
