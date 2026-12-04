"""Atomic, portable JSON artifact I/O."""

from __future__ import annotations

import json
import os
from pathlib import Path, PureWindowsPath
import tempfile
from typing import Any, Callable, Iterable, Mapping, TypeVar

from .config import is_portable_reference


T = TypeVar("T")
Validator = Callable[[Any], T]


def _reject_json_constant(constant: str) -> None:
    raise ValueError(f"non-canonical JSON constant: {constant}")


def _is_absolute_reference(value: str) -> bool:
    return (
        value.startswith(("/", "\\", "~"))
        or PureWindowsPath(value).is_absolute()
        or value.lower().startswith("file:")
    )


def validate_persisted_mapping(value: Any) -> None:
    """Reject host-local absolute references recursively inside persisted mappings."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("persisted mapping keys must be strings")
            if not is_portable_reference(key) and _is_absolute_reference(key):
                raise ValueError("persisted mapping contains an absolute path in a key")
            if isinstance(item, str) and _is_absolute_reference(item):
                raise ValueError(f"persisted mapping field {key!r} contains an absolute path")
            validate_persisted_mapping(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            validate_persisted_mapping(item)


def _plain_json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json_value(item) for item in value]
    return value


def _serialize_json(value: Any) -> str:
    validate_persisted_mapping(value)
    try:
        return json.dumps(
            _plain_json_value(value),
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"artifact is not canonical JSON: {error}") from error


def _atomic_write(path: str | os.PathLike[str], content: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        descriptor, temporary_name = tempfile.mkstemp(
            dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
        )
        temporary = Path(temporary_name)
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        temporary = None
        directory_descriptor = os.open(target.parent, os.O_RDONLY)
        try:
            os.fsync(directory_descriptor)
        finally:
            os.close(directory_descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path: str | os.PathLike[str], value: Any) -> None:
    _atomic_write(path, _serialize_json(value) + "\n")


def read_json(path: str | os.PathLike[str], *, validator: Validator[T] | None = None) -> Any | T:
    try:
        value = json.loads(
            Path(path).read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"unable to read JSON artifact: {error}") from error
    validate_persisted_mapping(value)
    return validator(value) if validator is not None else value


def write_jsonl(path: str | os.PathLike[str], rows: Iterable[Mapping[str, Any]]) -> None:
    if isinstance(rows, (str, bytes, Mapping)):
        raise TypeError("JSONL rows must be an iterable of mappings")
    serialized: list[str] = []
    for line_number, row in enumerate(rows, 1):
        if not isinstance(row, Mapping):
            raise TypeError(f"JSONL row {line_number} must be a mapping")
        serialized.append(_serialize_json(row))
    _atomic_write(path, "\n".join(serialized) + ("\n" if serialized else ""))


def read_jsonl(
    path: str | os.PathLike[str], *, validator: Validator[T] | None = None
) -> list[dict[str, Any] | T]:
    rows: list[dict[str, Any] | T] = []
    try:
        with Path(path).open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    raise ValueError(f"blank JSONL line at {line_number}")
                try:
                    row = json.loads(
                        line,
                        parse_constant=_reject_json_constant,
                    )
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid JSONL at line {line_number}: {error}") from error
                if not isinstance(row, dict):
                    raise ValueError(f"JSONL row {line_number} must be a mapping")
                validate_persisted_mapping(row)
                rows.append(validator(row) if validator is not None else row)
    except OSError as error:
        raise ValueError(f"unable to read JSONL artifact: {error}") from error
    return rows


__all__ = ["read_json", "read_jsonl", "validate_persisted_mapping", "write_json", "write_jsonl"]
