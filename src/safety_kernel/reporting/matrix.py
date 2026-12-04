"""Paper matrix transformations, including random-control uncertainty."""

from __future__ import annotations

from dataclasses import dataclass
import statistics
from typing import Iterable

from .aggregate import CanonicalRow, validate_rows


@dataclass(frozen=True, order=True)
class RandomControlSummary:
    model: str
    revision: str
    benchmark: str
    language: str
    metric: str
    mean: float
    std: float
    minimum: float
    maximum: float
    seed_count: int
    n: int
    error_count: int

    def to_dict(self):
        return {
            "model": self.model, "revision": self.revision, "benchmark": self.benchmark,
            "language": self.language, "metric": self.metric, "mean": self.mean,
            "std": self.std, "min": self.minimum, "max": self.maximum,
            "seed_count": self.seed_count, "n": self.n, "error_count": self.error_count,
        }


def random_control_summary(rows: Iterable[CanonicalRow]) -> tuple[RandomControlSummary, ...]:
    groups: dict[tuple[str, str, str, str, str], list[CanonicalRow]] = {}
    for row in validate_rows(rows):
        if not row.condition.startswith("random"):
            continue
        key = (row.model, row.revision, row.benchmark, row.language, row.metric)
        groups.setdefault(key, []).append(row)
    summaries = []
    for key, values in sorted(groups.items()):
        seeds = [item.seed for item in values]
        if len(set(seeds)) != len(seeds):
            raise ValueError("random controls require unique seeds per matrix cell")
        measurements = [item.value for item in values]
        summaries.append(RandomControlSummary(
            *key,
            statistics.fmean(measurements),
            statistics.pstdev(measurements),
            min(measurements),
            max(measurements),
            len(values),
            sum(item.n for item in values),
            sum(item.error_count for item in values),
        ))
    return tuple(summaries)


build_matrix = validate_rows

__all__ = ["RandomControlSummary", "build_matrix", "random_control_summary"]
