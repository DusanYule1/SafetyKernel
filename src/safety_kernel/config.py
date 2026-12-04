"""Portable configuration loading and runtime-only path resolution."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping

import yaml


class ConfigError(ValueError):
    """Raised when configuration cannot be safely loaded or persisted."""


_ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_WINDOWS_DRIVE = re.compile(r"^[A-Za-z]:")
_FILE_URI = re.compile(r"^file:(?://)?", re.IGNORECASE)


def is_portable_reference(value: str) -> bool:
    """Return whether a string is safe to include in persisted artifacts."""
    if value.startswith(("/", "\\", "~")):
        return False
    if _WINDOWS_DRIVE.match(value) or _FILE_URI.match(value):
        return False
    return ".." not in re.split(r"[\\/]", value)


def require_portable_reference(value: str, *, label: str = "value") -> None:
    if not is_portable_reference(value):
        raise ConfigError(f"{label} must be a portable public identifier or relative logical path")


def _expand_string(value: str, *, label: str) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        try:
            return os.environ[name]
        except KeyError as error:
            raise ConfigError(f"environment variable {name} is not defined") from error

    expanded = _ENV_REFERENCE.sub(replace, value)
    require_portable_reference(expanded, label=label)
    return expanded


def _expand_and_validate(value: Any) -> Any:
    if isinstance(value, dict):
        expanded_mapping: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ConfigError("configuration mapping keys must be strings")
            expanded_key = _expand_string(key, label="configuration key")
            if expanded_key in expanded_mapping:
                raise ConfigError(f"duplicate expanded configuration key: {expanded_key}")
            expanded_mapping[expanded_key] = _expand_and_validate(item)
        return expanded_mapping
    if isinstance(value, list):
        return [_expand_and_validate(item) for item in value]
    if not isinstance(value, str):
        return value
    return _expand_string(value, label="value")


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load a YAML mapping, expand braced environment references, and validate it."""
    try:
        loaded = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ConfigError(f"unable to load YAML configuration: {error}") from error
    if not isinstance(loaded, dict):
        raise ConfigError("configuration root must be a YAML mapping")
    return _expand_and_validate(loaded)


def canonical_config_digest(config: Mapping[str, Any]) -> str:
    """Return the canonical SHA-256 digest of a configuration mapping."""
    if not isinstance(config, Mapping):
        raise ConfigError("configuration must be a mapping")
    try:
        canonical = json.dumps(
            config,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ConfigError("configuration contains a non-canonical value") from error
    return hashlib.sha256(canonical).hexdigest()


def resolve_runtime_path(value: str, base_dir: str | os.PathLike[str]) -> Path:
    """Resolve a portable relative value for runtime use without changing the value."""
    require_portable_reference(value, label="runtime path")
    return (Path(base_dir) / value).resolve()
