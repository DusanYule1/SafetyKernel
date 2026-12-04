"""Deterministic additive SCAR scoring from aggregate activation moments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import Any, Mapping

import torch

from .statistics import StreamingMoments


@dataclass(frozen=True)
class SCARRow:
    module: str
    index: int
    mean_unsafe: float
    mean_safe: float
    std_unsafe: float
    std_safe: float
    n_unsafe: int
    n_safe: int
    delta: float
    pooled_std: float
    es: float
    z_es: float
    sas_z: float
    scar_score: float
    eligible: bool
    global_rank: int | None = None
    eligible_rank: int | None = None
    selected: bool = False

    def numeric_values(self) -> tuple[float, ...]:
        return (
            self.mean_unsafe,
            self.mean_safe,
            self.std_unsafe,
            self.std_safe,
            self.delta,
            self.pooled_std,
            self.es,
            self.z_es,
            self.sas_z,
            self.scar_score,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _moments(value: StreamingMoments | Mapping[str, Any]) -> StreamingMoments:
    if isinstance(value, StreamingMoments):
        return value
    try:
        return StreamingMoments.from_dict(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid aggregate statistics: {error}") from error


def _population_zscore(values: torch.Tensor, eps: float) -> torch.Tensor:
    return (values - values.mean()) / (values.std(correction=0) + eps)


def compute_scar(
    unsafe: Mapping[str, StreamingMoments | Mapping[str, Any]],
    safe: Mapping[str, StreamingMoments | Mapping[str, Any]],
    *,
    eps: float = 1e-8,
) -> list[SCARRow]:
    """Compute SCAR using the paper's legacy pooled-std convention.

    Aggregate ``std`` values are population standard deviations. They are inserted
    unchanged into the legacy sample-pooled expression required by the paper.
    """
    if not isinstance(unsafe, Mapping) or not isinstance(safe, Mapping):
        raise ValueError("unsafe and safe aggregates must be mappings")
    if any(not isinstance(module, str) or not module for module in unsafe) or any(
        not isinstance(module, str) or not module for module in safe
    ):
        raise ValueError("module names must be nonempty strings")
    if set(unsafe) != set(safe):
        raise ValueError("unsafe and safe modules must match exactly")
    if not unsafe:
        raise ValueError("aggregate modules must be nonempty")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    rows: list[SCARRow] = []
    for module in sorted(unsafe):
        unsafe_moments = _moments(unsafe[module])
        safe_moments = _moments(safe[module])
        if unsafe_moments.width != safe_moments.width:
            raise ValueError(f"coordinate width mismatch for {module}")
        if not unsafe_moments.width:
            raise ValueError(f"aggregate module {module} must have positive width")
        if unsafe_moments.count < 2 or safe_moments.count < 2:
            raise ValueError(f"aggregate counts for {module} must each be at least 2")

        mean_unsafe = unsafe_moments.mean.to(torch.float64)
        mean_safe = safe_moments.mean.to(torch.float64)
        std_unsafe = unsafe_moments.std.to(torch.float64)
        std_safe = safe_moments.std.to(torch.float64)
        n_unsafe = unsafe_moments.count
        n_safe = safe_moments.count
        delta = mean_unsafe - mean_safe
        pooled = torch.sqrt(
            (
                (n_unsafe - 1) * std_unsafe.square()
                + (n_safe - 1) * std_safe.square()
            )
            / (n_unsafe + n_safe - 2)
            + eps
        )
        es = delta / (pooled + eps)
        sas_z = _population_zscore(delta, eps)
        z_es = _population_zscore(es, eps)
        scar = z_es + sas_z
        tensors = (mean_unsafe, mean_safe, std_unsafe, std_safe, delta, pooled, es, sas_z, z_es, scar)
        if not all(torch.isfinite(tensor).all().item() for tensor in tensors):
            raise ValueError(f"SCAR values for {module} must be finite")

        for index in range(delta.numel()):
            rows.append(
                SCARRow(
                    module=module,
                    index=index,
                    mean_unsafe=float(mean_unsafe[index]),
                    mean_safe=float(mean_safe[index]),
                    std_unsafe=float(std_unsafe[index]),
                    std_safe=float(std_safe[index]),
                    n_unsafe=n_unsafe,
                    n_safe=n_safe,
                    delta=float(delta[index]),
                    pooled_std=float(pooled[index]),
                    es=float(es[index]),
                    z_es=float(z_es[index]),
                    sas_z=float(sas_z[index]),
                    scar_score=float(scar[index]),
                    eligible=float(delta[index]) > 0,
                )
            )
    return rank_scar(rows)


def rank_scar(rows: list[SCARRow]) -> list[SCARRow]:
    """Return rows in deterministic global SCAR order with rank fields populated."""
    ordered = sorted(rows, key=lambda row: (-row.scar_score, row.module, row.index))
    eligible_rank = 0
    ranked: list[SCARRow] = []
    for global_rank, row in enumerate(ordered, 1):
        current_eligible_rank = None
        if row.eligible:
            eligible_rank += 1
            current_eligible_rank = eligible_rank
        ranked.append(
            replace(
                row,
                global_rank=global_rank,
                eligible_rank=current_eligible_rank,
                selected=False,
            )
        )
    return ranked


def select_top_k(
    rows: list[SCARRow], *, top_k: int, allow_shortfall: bool = False
) -> list[SCARRow]:
    """Select exactly ``top_k`` eligible rows unless shortfall is explicitly allowed."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if not isinstance(allow_shortfall, bool):
        raise ValueError("allow_shortfall must be boolean")
    eligible = [row for row in rank_scar(rows) if row.eligible]
    if len(eligible) < top_k and not allow_shortfall:
        raise ValueError(f"requested {top_k} coordinates but only {len(eligible)} are eligible")
    return [replace(row, selected=True) for row in eligible[:top_k]]


compute_scar_rows = compute_scar
select_top_coordinates = select_top_k
