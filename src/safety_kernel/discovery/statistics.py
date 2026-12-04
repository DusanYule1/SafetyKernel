"""Serializable streaming coordinate moments without raw activations."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


class StreamingMoments:
    """Accumulate numerically stable population moments in float64 on CPU."""

    def __init__(self, width: int | None = None) -> None:
        if width is not None and (isinstance(width, bool) or not isinstance(width, int) or width < 0):
            raise ValueError("width must be a nonnegative integer")
        self._width = width
        self.count = 0
        self._mean = torch.zeros(width or 0, dtype=torch.float64)
        self._m2 = torch.zeros(width or 0, dtype=torch.float64)

    @property
    def width(self) -> int | None:
        return self._width

    @property
    def m2(self) -> torch.Tensor:
        return self._m2

    def update(self, values: torch.Tensor) -> None:
        if not isinstance(values, torch.Tensor) or values.ndim != 2:
            raise ValueError("values must be a rank-2 tensor [batch, coordinates]")
        cpu_values = values.detach().to(device="cpu", dtype=torch.float64)
        if not torch.isfinite(cpu_values).all():
            raise ValueError("all observations must be finite")
        width = values.shape[1]
        if self._width is None:
            self._width = width
            self._mean = torch.zeros(width, dtype=torch.float64)
            self._m2 = torch.zeros(width, dtype=torch.float64)
        elif width != self._width:
            raise ValueError(f"coordinate width mismatch: expected {self._width}, got {width}")
        batch_count = cpu_values.shape[0]
        if batch_count == 0:
            return
        batch_mean = cpu_values.mean(dim=0)
        batch_m2 = (cpu_values - batch_mean).square().sum(dim=0)
        self._merge_state(batch_count, batch_mean, batch_m2)

    def _merge_state(self, count: int, mean: torch.Tensor, m2: torch.Tensor) -> None:
        if count == 0:
            return
        if self.count == 0:
            self.count = count
            self._mean.copy_(mean)
            self._m2.copy_(m2)
            return
        total = self.count + count
        delta = mean - self._mean
        self._mean.add_(delta * (count / total))
        self._m2.add_(m2 + delta.square() * (self.count * count / total))
        self.count = total

    def merge(self, other: "StreamingMoments") -> None:
        if not isinstance(other, StreamingMoments):
            raise TypeError("other must be StreamingMoments")
        if self._width is None:
            self._width = other._width
            self._mean = other._mean.clone()
            self._m2 = other._m2.clone()
            self.count = other.count
            return
        if other._width is not None and other._width != self._width:
            raise ValueError(f"coordinate width mismatch: expected {self._width}, got {other._width}")
        self._merge_state(other.count, other._mean, other._m2)

    def _require_values(self) -> None:
        if self.count == 0:
            raise ValueError("moments contain no observations")

    @property
    def mean(self) -> torch.Tensor:
        self._require_values()
        return self._mean

    @property
    def variance(self) -> torch.Tensor:
        self._require_values()
        return self._m2 / self.count

    @property
    def std(self) -> torch.Tensor:
        return self.variance.sqrt()

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean": self._mean.tolist(),
            "m2": self._m2.tolist(),
        }

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "StreamingMoments":
        if not isinstance(values, Mapping) or set(values) != {"count", "mean", "m2"}:
            raise ValueError("aggregate statistics require count, mean, and m2")
        count = values["count"]
        means = values["mean"]
        m2_values = values["m2"]
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("count must be a nonnegative integer")
        try:
            mean_tensor = torch.tensor(means, dtype=torch.float64)
            m2_tensor = torch.tensor(m2_values, dtype=torch.float64)
        except (TypeError, ValueError) as error:
            raise ValueError("mean and m2 must be numeric sequences") from error
        if mean_tensor.ndim != 1 or m2_tensor.ndim != 1 or m2_tensor.shape != mean_tensor.shape:
            raise ValueError("mean and m2 must be matching rank-1 sequences")
        if not torch.isfinite(mean_tensor).all() or not torch.isfinite(m2_tensor).all():
            raise ValueError("aggregate statistics must be finite")
        if torch.any(m2_tensor < 0):
            raise ValueError("m2 must be nonnegative")
        if count == 0 and (torch.any(mean_tensor != 0) or torch.any(m2_tensor != 0)):
            raise ValueError("zero-count aggregate statistics must have zero mean and m2")
        if count == 1 and torch.any(m2_tensor != 0):
            raise ValueError("single-observation aggregate statistics must have zero m2")
        result = cls(width=mean_tensor.numel())
        result.count = count
        result._mean = mean_tensor
        result._m2 = m2_tensor
        return result
