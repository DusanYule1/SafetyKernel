"""Privacy-safe deterministic JSON, CSV, and Markdown rendering."""

from __future__ import annotations

import csv
from io import StringIO
import json
from typing import Iterable

from .aggregate import CanonicalRow, validate_rows


_FIELDS = ("model", "revision", "condition", "benchmark", "language", "metric", "value", "n", "error_count", "seed")


def _dicts(rows: Iterable[CanonicalRow]):
    return [row.to_dict() for row in validate_rows(rows)]


def render_json(rows: Iterable[CanonicalRow]) -> str:
    return json.dumps(_dicts(rows), sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n"


def render_csv(rows: Iterable[CanonicalRow]) -> str:
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=_FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(_dicts(rows))
    return output.getvalue()


def render_markdown(rows: Iterable[CanonicalRow]) -> str:
    values = _dicts(rows)
    header = "| " + " | ".join(_FIELDS) + " |"
    separator = "| " + " | ".join("---" for _ in _FIELDS) + " |"
    body = ["| " + " | ".join(str(row[field]) for field in _FIELDS) + " |" for row in values]
    return "\n".join([header, separator, *body]) + "\n"


__all__ = ["render_csv", "render_json", "render_markdown"]
