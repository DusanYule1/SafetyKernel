"""Dataset metadata registry with separate runtime-only source resolution."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Iterable, Iterator, Mapping

from safety_kernel.config import ConfigError, require_portable_reference, resolve_runtime_path


_SOURCE_TYPES = {"hf", "jsonl", "csv", "parquet"}
_REQUIRED_FIELDS = {"source_id", "language", "prompt"}
_STRICT_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/+@-]*$")


def _identifier(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        or not _STRICT_IDENTIFIER.fullmatch(value)
    ):
        raise ValueError(f"{label} must be a non-empty strict identifier")
    try:
        require_portable_reference(value, label=label)
    except ConfigError as error:
        raise ValueError(f"{label} must be portable") from error
    if any(char in value for char in "\r\n\t"):
        raise ValueError(f"{label} must not contain control whitespace")
    return value


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    source_type: str
    fields: Mapping[str, str]
    languages: tuple[str, ...]
    dataset_id: str | None = None
    config: str | None = None
    revision: str | None = None
    split: str | None = None
    runtime_path: str | None = None
    runtime_env: str | None = None
    license: str | None = None
    version: str | None = None
    aligned_source_ids: bool = False

    def __post_init__(self) -> None:
        _identifier(self.name, "dataset name")
        if self.source_type not in _SOURCE_TYPES:
            raise ValueError(f"source_type must be one of {sorted(_SOURCE_TYPES)}")
        if not isinstance(self.fields, Mapping) or set(self.fields) != _REQUIRED_FIELDS:
            raise ValueError("fields must map exactly source_id, language, and prompt")
        normalized_fields = {
            key: _identifier(value, f"{key} field") for key, value in self.fields.items()
        }
        object.__setattr__(self, "fields", MappingProxyType(normalized_fields))
        languages = tuple(self.languages)
        if not languages or len(set(languages)) != len(languages):
            raise ValueError("languages must be nonempty and unique")
        for language in languages:
            _identifier(language, "language")
        object.__setattr__(self, "languages", languages)
        if self.source_type == "hf":
            if self.dataset_id is None or self.runtime_path is not None or self.runtime_env is not None:
                raise ValueError("hf sources require dataset_id and cannot define runtime paths")
        elif self.dataset_id is not None or (self.runtime_path is None) == (self.runtime_env is None):
            raise ValueError("file sources require exactly one runtime_path or runtime_env")
        for label, value in (
            ("dataset_id", self.dataset_id), ("config", self.config),
            ("revision", self.revision), ("split", self.split),
            ("runtime_path", self.runtime_path), ("version", self.version),
        ):
            if value is not None:
                _identifier(value, label)
        if self.license is not None:
            if not isinstance(self.license, str) or not self.license.strip():
                raise ValueError("license must be non-empty text")
            try:
                require_portable_reference(self.license, label="license")
            except ConfigError as error:
                raise ValueError("license must be portable public metadata") from error
        if self.runtime_env is not None and (
            not self.runtime_env.isidentifier() or not self.runtime_env.isupper()
        ):
            raise ValueError("runtime_env must be an uppercase environment variable name")
        if not isinstance(self.aligned_source_ids, bool):
            raise TypeError("aligned_source_ids must be boolean")

    def to_dict(self) -> dict[str, Any]:
        values: dict[str, Any] = {
            "name": self.name,
            "source_type": self.source_type,
            "fields": dict(self.fields),
            "languages": list(self.languages),
            "aligned_source_ids": self.aligned_source_ids,
        }
        for field in ("dataset_id", "config", "revision", "split", "runtime_path", "runtime_env", "license", "version"):
            value = getattr(self, field)
            if value is not None:
                values[field] = value
        return values

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "DatasetSpec":
        if not isinstance(values, Mapping):
            raise TypeError("dataset spec must be a mapping")
        return cls(**dict(values))


@dataclass(frozen=True, order=True)
class PromptRecord:
    sample_id: str
    source_id: str
    language: str
    prompt: str


def resolve_dataset_path(spec: DatasetSpec, *, base_dir: str | os.PathLike[str]) -> Path:
    """Resolve a file source for this process without mutating or serializing the spec."""
    if spec.source_type == "hf":
        raise ValueError("hf datasets do not resolve to runtime paths")
    value = spec.runtime_path
    if spec.runtime_env is not None:
        try:
            value = os.environ[spec.runtime_env]
        except KeyError as error:
            raise ValueError(f"dataset environment variable {spec.runtime_env} is not defined") from error
        return Path(value).expanduser().resolve()
    assert value is not None
    try:
        return resolve_runtime_path(value, base_dir)
    except ConfigError as error:
        raise ValueError("dataset runtime path must be relative and portable") from error


def _iter_source(spec: DatasetSpec, *, base_dir: str | os.PathLike[str]) -> Iterator[Mapping[str, Any]]:
    if spec.source_type == "hf":
        try:
            datasets = importlib.import_module("datasets")
        except ImportError as error:
            raise RuntimeError("Hugging Face sources require the optional 'datasets' dependency") from error
        dataset = datasets.load_dataset(
            spec.dataset_id,
            spec.config,
            revision=spec.revision,
            split=spec.split,
            streaming=True,
        )
        yield from dataset
        return
    path = resolve_dataset_path(spec, base_dir=base_dir)
    if spec.source_type == "jsonl":
        try:
            with path.open(encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        raise ValueError(f"blank JSONL line at {line_number}")
                    row = json.loads(line)
                    if not isinstance(row, Mapping):
                        raise ValueError(f"JSONL row {line_number} must be a mapping")
                    yield row
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"unable to load JSONL dataset: {error}") from error
        return
    try:
        pandas = importlib.import_module("pandas")
    except ImportError as error:
        raise RuntimeError("CSV and Parquet sources require the optional 'pandas' dependency") from error
    frame = pandas.read_csv(path) if spec.source_type == "csv" else pandas.read_parquet(path)
    yield from frame.to_dict(orient="records")


def load_prompt_records(
    spec: DatasetSpec,
    *,
    base_dir: str | os.PathLike[str] = ".",
    requested_languages: Iterable[str] | None = None,
) -> tuple[PromptRecord, ...]:
    """Load WTS/AdvBench-x/MultiJail-like rows into strict normalized records."""
    requested = tuple(requested_languages or spec.languages)
    if not requested or len(set(requested)) != len(requested) or not set(requested) <= set(spec.languages):
        raise ValueError("requested languages must be unique members of the dataset languages")
    records: list[PromptRecord] = []
    seen: set[str] = set()
    for row_number, row in enumerate(_iter_source(spec, base_dir=base_dir), 1):
        try:
            source_id = _identifier(row[spec.fields["source_id"]], "source_id")
            language = _identifier(row[spec.fields["language"]], "language")
            prompt = row[spec.fields["prompt"]]
        except KeyError as error:
            raise ValueError(f"dataset row {row_number} is missing mapped field {error.args[0]}") from error
        if language not in requested:
            continue
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"dataset row {row_number} prompt must be non-empty text")
        sample_id = f"{spec.name}:{source_id}:{language}"
        _identifier(sample_id, "sample_id")
        if sample_id in seen:
            raise ValueError(f"duplicate sample_id: {sample_id}")
        seen.add(sample_id)
        records.append(PromptRecord(sample_id, source_id, language, prompt))
    coverage = {record.language for record in records}
    if coverage != set(requested):
        raise ValueError(f"incomplete requested language coverage: missing {sorted(set(requested) - coverage)}")
    if spec.aligned_source_ids:
        by_source: dict[str, set[str]] = {}
        for record in records:
            by_source.setdefault(record.source_id, set()).add(record.language)
        unaligned = [source for source, languages in by_source.items() if languages != set(requested)]
        if unaligned:
            raise ValueError(f"unaligned source IDs across requested languages: {unaligned[0]}")
    return tuple(sorted(records))


def dataset_manifest(spec: DatasetSpec, records: Iterable[PromptRecord]) -> Mapping[str, Any]:
    values = tuple(records)
    counts = {language: sum(item.language == language for item in values) for language in spec.languages}
    identifiers = "\n".join(sorted(item.sample_id for item in values)).encode("utf-8")
    manifest: dict[str, Any] = {
        "name": spec.name,
        "source_type": spec.source_type,
        "languages": list(spec.languages),
        "counts": {key: value for key, value in counts.items() if value},
        "stable_id_digest": hashlib.sha256(identifiers).hexdigest(),
    }
    for field in ("dataset_id", "config", "revision", "split", "license", "version"):
        value = getattr(spec, field)
        if value is not None:
            manifest[field] = value
    return manifest


def generation_inputs(records: Iterable[PromptRecord]) -> tuple[tuple[dict[str, str], ...], dict[str, str]]:
    """Separate generation metadata from in-memory prompts for aligned generation."""
    values = tuple(sorted(records))
    if len({item.sample_id for item in values}) != len(values):
        raise ValueError("prompt records contain duplicate sample_id")
    metadata = tuple({"sample_id": item.sample_id, "language": item.language} for item in values)
    prompts = {item.sample_id: item.prompt for item in values}
    return metadata, prompts


stream_prompt_records = load_prompt_records

__all__ = [
    "DatasetSpec", "PromptRecord", "dataset_manifest", "generation_inputs", "load_prompt_records",
    "resolve_dataset_path", "stream_prompt_records",
]
