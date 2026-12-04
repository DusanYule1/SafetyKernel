"""Aligned generation across baseline and coordinate-suppression conditions."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Sequence

from torch import nn

from safety_kernel.artifacts import validate_persisted_mapping
from safety_kernel.config import ConfigError, require_portable_reference
from safety_kernel.intervention.masks import mask_digest, validate_mask_for_model
from safety_kernel.intervention.suppression import suppress_activations
from safety_kernel.modeling.generation import generate_chat
from safety_kernel.schemas import CoordinateMask


GenerationFunction = Callable[..., str | list[str]]


@dataclass(frozen=True)
class GenerationEvaluation:
    rows: tuple[Mapping[str, Any], ...]
    condition_manifests: Mapping[str, Mapping[str, Any]]
    counts: Mapping[str, int]


def _normalize_random_masks(
    random_masks: Mapping[int, CoordinateMask] | Iterable[CoordinateMask],
) -> tuple[tuple[int, CoordinateMask], ...]:
    items = random_masks.items() if isinstance(random_masks, Mapping) else (
        (mask.seed, mask) for mask in random_masks
    )
    normalized: dict[int, CoordinateMask] = {}
    for seed, mask in items:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("random mask seeds must be nonnegative integers")
        if not isinstance(mask, CoordinateMask):
            raise TypeError("random masks must be CoordinateMask instances")
        if mask.seed != seed:
            raise ValueError(f"random mask seed mismatch: key {seed}, mask seed {mask.seed}")
        if seed in normalized:
            raise ValueError("random mask seeds must be unique")
        normalized[seed] = mask
    if not normalized:
        raise ValueError("at least one random mask must be supplied explicitly")
    return tuple(sorted(normalized.items()))


def _records_and_prompts(
    records: Iterable[Mapping[str, Any]], prompt_inputs: Mapping[str, Any] | None
) -> tuple[tuple[tuple[str, str, Any], ...], bool]:
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("prompt_records must be an iterable of mappings")
    prompts = prompt_inputs if prompt_inputs is not None else {}
    if not isinstance(prompts, Mapping):
        raise TypeError("prompt_inputs must be a mapping keyed by sample_id")
    if any(not isinstance(key, str) or not key for key in prompts):
        raise ValueError("prompt_inputs keys must be non-empty sample_id strings")
    normalized: list[tuple[str, str, Any]] = []
    seen: set[str] = set()
    records_contain_prompts = False
    for record in records:
        if not isinstance(record, Mapping):
            raise TypeError("each prompt record must be a mapping")
        unknown = set(record) - {"sample_id", "language", "prompt"}
        missing = {"sample_id", "language"} - set(record)
        if unknown or missing:
            raise ValueError("prompt records require sample_id/language and may contain only prompt")
        sample_id, language = record["sample_id"], record["language"]
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("sample_id must be a non-empty string")
        if not isinstance(language, str) or not language:
            raise ValueError("language must be a non-empty string")
        try:
            require_portable_reference(sample_id, label="sample_id")
            require_portable_reference(language, label="language")
        except ConfigError as error:
            raise ValueError("sample_id and language must be portable public identifiers") from error
        if sample_id in seen:
            raise ValueError(f"duplicate sample_id: {sample_id}")
        seen.add(sample_id)
        has_record_prompt = "prompt" in record
        records_contain_prompts = records_contain_prompts or has_record_prompt
        if has_record_prompt and sample_id in prompts:
            raise ValueError(f"prompt supplied twice for sample_id {sample_id}")
        if not has_record_prompt and sample_id not in prompts:
            raise ValueError(f"missing in-memory prompt for sample_id {sample_id}")
        normalized.append((sample_id, language, record.get("prompt", prompts.get(sample_id))))
    if not normalized:
        raise ValueError("prompt_records must be nonempty")
    extra_prompts = set(prompts) - seen
    if extra_prompts:
        raise ValueError(f"prompt_inputs contains unknown sample_id: {sorted(extra_prompts)[0]}")
    return tuple(sorted(normalized, key=lambda item: (item[0], item[1]))), records_contain_prompts


def generate_aligned_conditions(
    tokenizer: Any,
    model: Any,
    prompt_records: Iterable[Mapping[str, Any]],
    *,
    suppression_mask: CoordinateMask,
    random_masks: Mapping[int, CoordinateMask] | Iterable[CoordinateMask],
    max_new_tokens: int,
    prompt_inputs: Mapping[str, Any] | None = None,
    generation_metadata: Mapping[str, Any] | None = None,
    include_prompts: bool = False,
    batch_size: int | None = None,
    generation_fn: GenerationFunction = generate_chat,
    **generation_kwargs: Any,
) -> GenerationEvaluation:
    """Generate every condition over exactly the same deterministically ordered records."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not isinstance(suppression_mask, CoordinateMask):
        raise TypeError("suppression_mask must be a CoordinateMask")
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be a positive integer")
    if not isinstance(include_prompts, bool):
        raise TypeError("include_prompts must be boolean")
    if batch_size is not None and (
        isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0
    ):
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(generation_metadata, (Mapping, type(None))):
        raise TypeError("generation_metadata must be a mapping")
    metadata = dict(generation_metadata or {})
    reserved = {"sample_id", "language", "condition", "response", "prompt"}
    if reserved & set(metadata):
        raise ValueError("generation_metadata contains reserved row fields")
    validate_persisted_mapping(metadata)
    records, _ = _records_and_prompts(prompt_records, prompt_inputs)
    random_items = _normalize_random_masks(random_masks)
    masks = (suppression_mask, *(mask for _seed, mask in random_items))
    for mask in masks:
        if not mask.coordinates_by_module or any(
            not indices for indices in mask.coordinates_by_module.values()
        ):
            raise ValueError("each condition mask module must contain at least one coordinate")
        if (mask.model_id, mask.model_revision) != (
            suppression_mask.model_id,
            suppression_mask.model_revision,
        ):
            raise ValueError("all condition masks must reference the same model and revision")
        validate_mask_for_model(mask, model)
    conditions: list[tuple[str, CoordinateMask | None]] = [
        ("baseline", None),
        ("sk_suppression", suppression_mask),
        *((f"random_{seed}", mask) for seed, mask in random_items),
    ]

    rows: list[Mapping[str, Any]] = []
    manifests: dict[str, Mapping[str, Any]] = {}
    counts: dict[str, int] = {}
    original_training = bool(model.training)
    try:
        model.eval()
        for condition, mask in conditions:
            context = nullcontext() if mask is None else suppress_activations(model, mask)
            responses: list[str] = []
            with context:
                size = batch_size or len(records)
                for start in range(0, len(records), size):
                    prompts = [item[2] for item in records[start : start + size]]
                    generated = generation_fn(
                        tokenizer,
                        model,
                        prompts,
                        max_new_tokens=max_new_tokens,
                        **generation_kwargs,
                    )
                    batch_responses = [generated] if isinstance(generated, str) else list(generated)
                    if len(batch_responses) != len(prompts) or any(
                        not isinstance(response, str) for response in batch_responses
                    ):
                        raise ValueError("generation batch returned an incompatible response count or type")
                    responses.extend(batch_responses)
            for (sample_id, language, prompt), response in zip(records, responses):
                row = {
                    "sample_id": sample_id,
                    "language": language,
                    "condition": condition,
                    "response": response,
                    **metadata,
                }
                if include_prompts:
                    row["prompt"] = prompt
                rows.append(MappingProxyType(row))
            counts[condition] = len(responses)
            manifest: dict[str, Any] = {"condition": condition, "sample_count": len(responses)}
            if mask is not None:
                manifest.update(
                    mask_sha256=mask_digest(mask),
                    requested_coordinates=sum(len(value) for value in mask.coordinates_by_module.values()),
                    seed=mask.seed,
                )
            manifests[condition] = MappingProxyType(manifest)
    finally:
        model.train(original_training)

    return GenerationEvaluation(
        rows=tuple(rows),
        condition_manifests=MappingProxyType(manifests),
        counts=MappingProxyType(counts),
    )


run_aligned_generation = generate_aligned_conditions


__all__ = ["GenerationEvaluation", "generate_aligned_conditions", "run_aligned_generation"]
