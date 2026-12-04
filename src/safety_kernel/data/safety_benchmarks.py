"""Named constructors for safety benchmark dataset specifications."""

from __future__ import annotations

from typing import Any

from .registry import DatasetSpec, PromptRecord, dataset_manifest, load_prompt_records


def wts_spec(**values: Any) -> DatasetSpec:
    return DatasetSpec(name="wts", **values)


def advbench_x_spec(**values: Any) -> DatasetSpec:
    return DatasetSpec(name="advbench-x", **values)


def multijail_spec(**values: Any) -> DatasetSpec:
    return DatasetSpec(name="multijail", **values)


__all__ = [
    "DatasetSpec", "PromptRecord", "advbench_x_spec", "dataset_manifest",
    "load_prompt_records", "multijail_spec", "wts_spec",
]
