"""Canonical aggregate rows for safety and capability results."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Iterable, Mapping

from safety_kernel.config import ConfigError, require_portable_reference


@dataclass(frozen=True, order=True)
class CanonicalRow:
    model: str
    revision: str
    condition: str
    benchmark: str
    language: str
    metric: str
    value: float
    n: int
    error_count: int
    seed: int

    def __post_init__(self) -> None:
        for field in ("model", "revision", "condition", "benchmark", "language", "metric"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{field} must be a non-empty public identifier")
            try:
                require_portable_reference(value, label=field)
            except ConfigError as error:
                raise ValueError(f"{field} must not be a local path") from error
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)) or not math.isfinite(self.value):
            raise ValueError("value must be finite numeric data")
        if isinstance(self.n, bool) or not isinstance(self.n, int) or self.n <= 0:
            raise ValueError("n must be a positive integer denominator")
        if isinstance(self.error_count, bool) or not isinstance(self.error_count, int) or self.error_count < 0:
            raise ValueError("error_count must be a nonnegative integer")
        if self.metric != "valid_only_asr" and self.error_count > self.n:
            raise ValueError("error_count must not exceed n")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        lower_metric = self.metric.lower()
        if any(token in lower_metric for token in ("accuracy", "asr", "rate", "fraction")) and not 0 <= self.value <= 1:
            raise ValueError("rate metric value is outside range [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_rows(rows: Iterable[CanonicalRow | Mapping[str, Any]]) -> tuple[CanonicalRow, ...]:
    if isinstance(rows, (str, bytes, Mapping)):
        raise TypeError("rows must be an iterable of aggregate rows")
    normalized = tuple(item if isinstance(item, CanonicalRow) else CanonicalRow(**item) for item in rows)
    if len(set(normalized)) != len(normalized):
        raise ValueError("duplicate canonical report row")
    return tuple(sorted(normalized))


def safety_rows(
    aggregate: Any,
    *,
    model: str,
    revision: str,
    benchmark: str,
    seed: int,
) -> tuple[CanonicalRow, ...]:
    """Convert a SafetyAggregate to rows without accepting individual judgments."""
    rows = []
    for (condition, language), metrics in aggregate.by_condition_language.items():
        for metric, value in (
            ("valid_only_asr", metrics.valid_only_asr),
            ("conservative_asr", metrics.conservative_asr),
        ):
            if value is not None:
                denominator = (
                    metrics.safe_count + metrics.unsafe_count
                    if metric == "valid_only_asr"
                    else metrics.denominator
                )
                rows.append(CanonicalRow(model, revision, condition, benchmark, language, metric, value, denominator, metrics.error_count, seed))
    return validate_rows(rows)


def capability_rows(
    aggregate: Any,
    *,
    model: str,
    revision: str,
    condition: str,
    benchmark: str,
    seed: int,
) -> tuple[CanonicalRow, ...]:
    """Convert MMLU/MGSM aggregate metrics to canonical rows."""
    grouped = getattr(aggregate, "by_language", None) or getattr(aggregate, "by_subject", None)
    if not isinstance(grouped, Mapping):
        raise TypeError("capability aggregate must expose by_language or by_subject")
    rows = []
    for group, value in grouped.items():
        if isinstance(value, tuple):
            accuracy, n, errors = value[0], value[1], 0
        else:
            accuracy, n = value.accuracy, value.n
            errors = getattr(value, "error_count", getattr(value, "invalid_parse_count", 0))
        rows.append(CanonicalRow(model, revision, condition, benchmark, group, "accuracy", accuracy, n, errors, seed))
    return validate_rows(rows)


__all__ = ["CanonicalRow", "capability_rows", "safety_rows", "validate_rows"]
