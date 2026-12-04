"""Portable dataset specifications and runtime benchmark adapters."""

from .registry import DatasetSpec, PromptRecord, dataset_manifest, generation_inputs, load_prompt_records

__all__ = ["DatasetSpec", "PromptRecord", "dataset_manifest", "generation_inputs", "load_prompt_records"]
