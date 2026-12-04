"""Typed SFT records, leakage-safe splits, and response-only tokenization."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch


@dataclass(frozen=True)
class SFTFieldMapping:
    sample_id: str = "sample_id"
    source_id: str = "source_id"
    language: str = "language"
    messages: str | None = "messages"
    prompt: str | None = "prompt"
    response: str | None = "response"

    def __post_init__(self) -> None:
        values = (self.sample_id, self.source_id, self.language)
        if any(not isinstance(value, str) or not value for value in values):
            raise ValueError("ID and language field names must be non-empty")
        optional = (self.messages, self.prompt, self.response)
        if any(value is not None and (not isinstance(value, str) or not value) for value in optional):
            raise ValueError("optional field names must be non-empty or None")
        if self.messages is None and (self.prompt is None or self.response is None):
            raise ValueError("mapping must provide messages or prompt and response fields")


@dataclass(frozen=True)
class SFTRecord:
    sample_id: str
    source_id: str
    language: str
    messages: tuple[Mapping[str, str], ...] | None = None
    prompt: str | None = None
    response: str | None = None

    def __post_init__(self) -> None:
        for name in ("sample_id", "source_id", "language"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty stable identifier")
            object.__setattr__(self, name, value.strip())
        has_messages = self.messages is not None
        has_pair = self.prompt is not None or self.response is not None
        if has_messages == has_pair:
            raise ValueError("record must contain exactly one of messages or prompt/response")
        if has_messages:
            if not isinstance(self.messages, (list, tuple)) or not self.messages:
                raise ValueError("messages must be a non-empty sequence")
            normalized: list[Mapping[str, str]] = []
            for message in self.messages:
                if not isinstance(message, Mapping) or set(message) != {"role", "content"}:
                    raise ValueError("each message must contain exactly role and content")
                role, content = message["role"], message["content"]
                if role not in {"system", "user", "assistant"}:
                    raise ValueError("unsupported message role")
                if not isinstance(content, str) or not content:
                    raise ValueError("message content must be non-empty")
                normalized.append({"role": role, "content": content})
            if normalized[-1]["role"] != "assistant":
                raise ValueError("the final message must be the assistant response")
            object.__setattr__(self, "messages", tuple(normalized))
        else:
            if not isinstance(self.prompt, str) or not self.prompt:
                raise ValueError("prompt must be non-empty")
            if not isinstance(self.response, str) or not self.response:
                raise ValueError("response must be non-empty")

    def conversation(self) -> list[dict[str, str]]:
        if self.messages is not None:
            return [dict(message) for message in self.messages]
        return [
            {"role": "user", "content": self.prompt or ""},
            {"role": "assistant", "content": self.response or ""},
        ]


@dataclass(frozen=True)
class SFTSplit:
    train: tuple[SFTRecord, ...]
    validation: tuple[SFTRecord, ...]


def _field(row: Mapping[str, Any], name: str | None) -> Any:
    if name is None:
        return None
    if name not in row:
        raise ValueError(f"record is missing mapped field {name!r}")
    return row[name]


def _mapping(value: SFTFieldMapping | Mapping[str, str | None]) -> SFTFieldMapping:
    if isinstance(value, SFTFieldMapping):
        return value
    if not isinstance(value, Mapping):
        raise TypeError("field mapping must be SFTFieldMapping or a mapping")
    try:
        return SFTFieldMapping(**value)
    except TypeError as error:
        raise ValueError(f"invalid SFT field mapping: {error}") from error


def _external_rows(source: str | Path | Iterable[Mapping[str, Any]]) -> Iterable[Mapping[str, Any]]:
    if isinstance(source, (str, Path)):
        try:
            with Path(source).open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        raise ValueError(f"blank JSONL line at {line_number}")
                    row = json.loads(line)
                    if not isinstance(row, Mapping):
                        raise ValueError(f"JSONL row {line_number} must be a mapping")
                    yield row
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"unable to load SFT JSONL: {error}") from error
        return
    if isinstance(source, (str, bytes, Mapping)):
        raise TypeError("dataset source must be JSONL or an iterable of mappings")
    for index, row in enumerate(source):
        if not isinstance(row, Mapping):
            raise TypeError(f"dataset row {index} must be a mapping")
        yield row


def load_sft_records(
    source: str | Path | Iterable[Mapping[str, Any]],
    field_mapping: SFTFieldMapping | Mapping[str, str | None] = SFTFieldMapping(),
) -> list[SFTRecord]:
    """Load external rows without retaining extra fields or content metadata."""
    fields = _mapping(field_mapping)
    records: list[SFTRecord] = []
    seen: set[str] = set()
    for row in _external_rows(source):
        messages = _field(row, fields.messages) if fields.messages and fields.messages in row else None
        prompt = _field(row, fields.prompt) if messages is None else None
        response = _field(row, fields.response) if messages is None else None
        record = SFTRecord(
            sample_id=_field(row, fields.sample_id),
            source_id=_field(row, fields.source_id),
            language=_field(row, fields.language),
            messages=messages,
            prompt=prompt,
            response=response,
        )
        if record.sample_id in seen:
            raise ValueError(f"duplicate sample_id: {record.sample_id}")
        seen.add(record.sample_id)
        records.append(record)
    if not records:
        raise ValueError("SFT dataset must not be empty")
    return records


def validate_language_coverage(records: Iterable[SFTRecord], required_languages: Iterable[str]) -> None:
    required = tuple(required_languages)
    if not required or any(not isinstance(language, str) or not language for language in required):
        raise ValueError("required_languages must contain non-empty identifiers")
    if len(set(required)) != len(required):
        raise ValueError("required_languages must be unique")
    present = {record.language for record in records}
    missing = sorted(set(required) - present)
    if missing:
        raise ValueError(f"missing languages: {', '.join(missing)}")


def grouped_split(
    records: Sequence[SFTRecord], *, validation_fraction: float = 0.1, seed: int = 0
) -> SFTSplit:
    """Split stable source groups deterministically, independent of input order."""
    if not records:
        raise ValueError("records must not be empty")
    if not 0 <= validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1)")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    sources = sorted({record.source_id for record in records})
    ordered = sorted(
        sources,
        key=lambda source: hashlib.sha256(f"{seed}:{source}".encode("utf-8")).hexdigest(),
    )
    validation_count = round(len(sources) * validation_fraction)
    if validation_fraction and len(sources) > 1:
        validation_count = max(1, min(len(sources) - 1, validation_count))
    validation_sources = set(ordered[:validation_count])
    stable_records = sorted(records, key=lambda record: (record.source_id, record.sample_id))
    return SFTSplit(
        train=tuple(record for record in stable_records if record.source_id not in validation_sources),
        validation=tuple(record for record in stable_records if record.source_id in validation_sources),
    )


def summarize_records(records: Iterable[SFTRecord]) -> dict[str, Any]:
    records = tuple(records)
    counts = Counter(record.language for record in records)
    return {
        "count": len(records),
        "languages": dict(sorted(counts.items())),
        "sources": len({record.source_id for record in records}),
    }


def _token_ids(tokenizer: Any, messages: list[dict[str, str]], *, generation_prompt: bool) -> list[int]:
    result = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=generation_prompt,
    )
    if isinstance(result, torch.Tensor):
        result = result.tolist()
    if isinstance(result, Mapping):
        result = result.get("input_ids")
    if not isinstance(result, (list, tuple)) or any(not isinstance(token, int) for token in result):
        raise ValueError("chat template must return a token ID sequence")
    return list(result)


def _assistant_mask(tokenizer: Any, messages: list[dict[str, str]]) -> tuple[list[int], list[bool]]:
    try:
        result = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_assistant_tokens_mask=True,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("chat-template prefix is not stable and no assistant mask is available") from error
    if not isinstance(result, Mapping):
        raise ValueError("chat template did not return assistant-mask data")
    ids = result.get("input_ids")
    mask = result.get("assistant_masks", result.get("assistant_mask"))
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    if isinstance(mask, torch.Tensor):
        mask = mask.tolist()
    if not isinstance(ids, (list, tuple)) or not isinstance(mask, (list, tuple)) or len(ids) != len(mask):
        raise ValueError("chat template returned an invalid assistant mask")
    true_indices = [index for index, selected in enumerate(mask) if bool(selected)]
    if not true_indices:
        raise ValueError("chat template assistant mask contains no supervised tokens")
    end = true_indices[-1]
    start = end
    while start > 0 and bool(mask[start - 1]):
        start -= 1
    selected = [start <= index <= end and bool(value) for index, value in enumerate(mask)]
    return list(ids), selected


def tokenize_sft_record(tokenizer: Any, record: SFTRecord, *, max_length: int) -> dict[str, list[int]]:
    if isinstance(max_length, bool) or not isinstance(max_length, int) or max_length <= 0:
        raise ValueError("max_length must be a positive integer")
    messages = record.conversation()
    full_ids = _token_ids(tokenizer, messages, generation_prompt=False)
    prefix_ids = _token_ids(tokenizer, messages[:-1], generation_prompt=True)
    if len(prefix_ids) <= len(full_ids) and full_ids[: len(prefix_ids)] == prefix_ids:
        supervised = [index >= len(prefix_ids) for index in range(len(full_ids))]
    else:
        full_ids, supervised = _assistant_mask(tokenizer, messages)
    input_ids = full_ids[:max_length]
    supervised = supervised[:max_length]
    labels = [token if selected else -100 for token, selected in zip(input_ids, supervised)]
    if not any(label != -100 for label in labels):
        raise ValueError(f"truncation left no supervised tokens for sample {record.sample_id}")
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


class TokenizedSFTDataset(torch.utils.data.Dataset):
    def __init__(self, tokenizer: Any, records: Sequence[SFTRecord], *, max_length: int) -> None:
        self.examples = [tokenize_sft_record(tokenizer, record, max_length=max_length) for record in records]

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.examples[index]


@dataclass(frozen=True)
class CausalLMCollator:
    pad_token_id: int

    def __post_init__(self) -> None:
        if not isinstance(self.pad_token_id, int) or self.pad_token_id < 0:
            raise ValueError("pad_token_id must be a nonnegative integer")

    def __call__(self, examples: Sequence[Mapping[str, Sequence[int]]]) -> dict[str, torch.Tensor]:
        if not examples:
            raise ValueError("cannot collate an empty batch")
        width = max(len(example["input_ids"]) for example in examples)
        input_ids, attention_masks, labels = [], [], []
        for example in examples:
            padding = width - len(example["input_ids"])
            input_ids.append([*example["input_ids"], *([self.pad_token_id] * padding)])
            attention_masks.append([*example["attention_mask"], *([0] * padding)])
            labels.append([*example["labels"], *([-100] * padding)])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


__all__ = [
    "CausalLMCollator",
    "SFTFieldMapping",
    "SFTRecord",
    "SFTSplit",
    "TokenizedSFTDataset",
    "grouped_split",
    "load_sft_records",
    "summarize_records",
    "tokenize_sft_record",
    "validate_language_coverage",
]
