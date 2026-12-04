"""Versioned, path-free artifact schemas."""

from __future__ import annotations

from dataclasses import dataclass
import re
from types import MappingProxyType
from typing import Any, Mapping

from .config import ConfigError, require_portable_reference


SCHEMA_VERSION = "1.0"
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _strict_keys(values: Any, expected: set[str]) -> None:
    if not isinstance(values, Mapping):
        raise ValueError("artifact must be a mapping")
    if any(not isinstance(key, str) for key in values):
        raise ValueError("artifact field names must be strings")
    unknown = set(values) - expected
    missing = expected - set(values)
    if unknown:
        raise ValueError(f"unknown fields: {', '.join(sorted(unknown))}")
    if missing:
        raise ValueError(f"missing fields: {', '.join(sorted(missing))}")


def _validate_public_identifier(value: str, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty public identifier")
    try:
        require_portable_reference(value, label=label)
    except ConfigError as error:
        raise ValueError(f"{label} must be a public identifier, not a local path") from error


@dataclass(frozen=True)
class ArtifactMetadata:
    schema_version: str
    experiment_id: str
    config_sha256: str
    seed: int

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {SCHEMA_VERSION}")
        if not isinstance(self.experiment_id, str) or not self.experiment_id:
            raise ValueError("experiment_id must be non-empty")
        _validate_public_identifier(self.experiment_id, "experiment_id")
        if not isinstance(self.config_sha256, str) or not _SHA256.fullmatch(self.config_sha256):
            raise ValueError("config_sha256 must be a lowercase SHA-256 digest")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "config_sha256": self.config_sha256,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, values: Any) -> "ArtifactMetadata":
        fields = {"schema_version", "experiment_id", "config_sha256", "seed"}
        _strict_keys(values, fields)
        return cls(
            schema_version=values["schema_version"],
            experiment_id=values["experiment_id"],
            config_sha256=values["config_sha256"],
            seed=values["seed"],
        )


@dataclass(frozen=True, order=True)
class Coordinate:
    module: str
    index: int

    def __post_init__(self) -> None:
        if not isinstance(self.module, str) or not self.module:
            raise ValueError("module must be non-empty")
        _validate_public_identifier(self.module, "module")
        if isinstance(self.index, bool) or not isinstance(self.index, int) or self.index < 0:
            raise ValueError("coordinate index must be a nonnegative integer")

    def to_dict(self) -> dict[str, Any]:
        return {"module": self.module, "index": self.index}

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "Coordinate":
        _strict_keys(values, {"module", "index"})
        return cls(module=values["module"], index=values["index"])


@dataclass(frozen=True)
class CoordinateMask(ArtifactMetadata):
    languages: tuple[str, ...]
    selection_rule: str
    coordinates_by_module: Mapping[str, tuple[int, ...]]
    model_id: str
    model_revision: str
    top_k: int | None = None
    source_digests: Mapping[str, str] | None = None
    selection_sizes: Mapping[str, int] | None = None
    allow_selection_shortfall: bool | None = None

    _FIELDS = {
        "schema_version",
        "experiment_id",
        "config_sha256",
        "seed",
        "languages",
        "selection_rule",
        "coordinates_by_module",
        "model_id",
        "model_revision",
    }
    _EXTENSION_FIELDS = {
        "top_k",
        "source_digests",
        "selection_sizes",
        "allow_selection_shortfall",
    }

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.languages, (list, tuple)):
            raise ValueError("languages must be a sequence")
        languages = tuple(self.languages)
        if not languages or any(not isinstance(item, str) or not item for item in languages):
            raise ValueError("languages must contain non-empty language identifiers")
        if len(set(languages)) != len(languages):
            raise ValueError("languages must be unique")
        for language in languages:
            _validate_public_identifier(language, "language")
        object.__setattr__(self, "languages", languages)
        _validate_public_identifier(self.selection_rule, "selection_rule")
        _validate_public_identifier(self.model_id, "model_id")
        _validate_public_identifier(self.model_revision, "model_revision")
        if not isinstance(self.coordinates_by_module, Mapping):
            raise ValueError("coordinates_by_module must be a mapping")
        normalized: dict[str, tuple[int, ...]] = {}
        for module in self.coordinates_by_module:
            _validate_public_identifier(module, "module")
        for module in sorted(self.coordinates_by_module):
            indices = self.coordinates_by_module[module]
            if not isinstance(indices, (list, tuple)):
                raise ValueError("coordinate indices must be a sequence")
            immutable_indices = tuple(indices)
            if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in immutable_indices):
                raise ValueError("coordinate indices must be nonnegative integers")
            if len(set(immutable_indices)) != len(immutable_indices):
                raise ValueError(f"coordinate indices for {module} must be unique")
            normalized[module] = tuple(sorted(immutable_indices))
        object.__setattr__(self, "coordinates_by_module", MappingProxyType(normalized))
        if self.top_k is not None and (
            isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or self.top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer")
        if self.source_digests is not None:
            if not isinstance(self.source_digests, Mapping):
                raise ValueError("source_digests must be a mapping")
            digests: dict[str, str] = {}
            for source in self.source_digests:
                _validate_public_identifier(source, "digest source")
            for source, digest in self.source_digests.items():
                if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
                    raise ValueError("source digests must be lowercase SHA-256 digests")
                digests[source] = digest
            object.__setattr__(self, "source_digests", MappingProxyType(digests))

        if self.allow_selection_shortfall is not None and not isinstance(
            self.allow_selection_shortfall, bool
        ):
            raise ValueError("allow_selection_shortfall must be boolean")
        has_sizes = self.selection_sizes is not None
        has_policy = self.allow_selection_shortfall is not None
        if has_sizes and self.top_k is None:
            raise ValueError("top_k is required with selection_sizes")
        if has_policy and not has_sizes:
            raise ValueError("selection_sizes is required with allow_selection_shortfall")
        if has_sizes and not has_policy:
            raise ValueError("allow_selection_shortfall is required with selection_sizes")
        if self.selection_sizes is not None:
            if not isinstance(self.selection_sizes, Mapping):
                raise ValueError("selection_sizes must be a mapping")
            if set(self.selection_sizes) != set(languages):
                raise ValueError("selection_sizes must contain exactly the mask languages")
            sizes: dict[str, int] = {}
            for language in languages:
                size = self.selection_sizes[language]
                if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                    raise ValueError("selection sizes must be positive integers")
                if size > self.top_k:
                    raise ValueError("selection sizes must not exceed top_k")
                if self.allow_selection_shortfall is False and size != self.top_k:
                    raise ValueError("selection sizes must equal top_k when shortfall is disabled")
                sizes[language] = size
            object.__setattr__(self, "selection_sizes", MappingProxyType(sizes))

    def to_dict(self) -> dict[str, Any]:
        values = {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "config_sha256": self.config_sha256,
            "seed": self.seed,
            "languages": list(self.languages),
            "selection_rule": self.selection_rule,
            "coordinates_by_module": {
                module: list(indices) for module, indices in self.coordinates_by_module.items()
            },
            "model_id": self.model_id,
            "model_revision": self.model_revision,
        }
        if self.top_k is not None:
            values["top_k"] = self.top_k
        if self.source_digests is not None:
            values["source_digests"] = dict(self.source_digests)
        if self.selection_sizes is not None:
            values["selection_sizes"] = dict(self.selection_sizes)
        if self.allow_selection_shortfall is not None:
            values["allow_selection_shortfall"] = self.allow_selection_shortfall
        return values

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "CoordinateMask":
        if not isinstance(values, Mapping):
            raise ValueError("coordinate mask must be a mapping")
        unknown = set(values) - cls._FIELDS - cls._EXTENSION_FIELDS
        missing = cls._FIELDS - set(values)
        if unknown:
            raise ValueError(f"unknown fields: {', '.join(sorted(unknown))}")
        if missing:
            raise ValueError(f"missing fields: {', '.join(sorted(missing))}")
        languages = values["languages"]
        coordinates = values["coordinates_by_module"]
        if not isinstance(languages, (list, tuple)):
            raise ValueError("languages must be a sequence")
        if not isinstance(coordinates, Mapping):
            raise ValueError("coordinates_by_module must be a mapping")
        normalized: dict[str, tuple[int, ...]] = {}
        for module, indices in coordinates.items():
            if not isinstance(module, str) or not isinstance(indices, (list, tuple)):
                raise ValueError("coordinates_by_module must map module names to index sequences")
            normalized[module] = tuple(indices)
        return cls(
            schema_version=values["schema_version"],
            experiment_id=values["experiment_id"],
            config_sha256=values["config_sha256"],
            seed=values["seed"],
            languages=tuple(languages),
            selection_rule=values["selection_rule"],
            coordinates_by_module=normalized,
            model_id=values["model_id"],
            model_revision=values["model_revision"],
            top_k=values.get("top_k"),
            source_digests=values.get("source_digests"),
            selection_sizes=values.get("selection_sizes"),
            allow_selection_shortfall=values.get("allow_selection_shortfall"),
        )
