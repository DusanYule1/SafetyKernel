"""Public, portable provenance helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .schemas import SCHEMA_VERSION, _SHA256, _validate_public_identifier


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Hash a file incrementally without loading it into memory."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_runtime_metadata(
    *,
    experiment_id: str,
    model_id: str,
    model_revision: str,
    dataset_id: str | None,
    dataset_revision: str | None,
    config_sha256: str,
    seed: int,
) -> dict[str, Any]:
    """Build serializable provenance containing public identifiers only."""
    _validate_public_identifier(experiment_id, "experiment_id")
    _validate_public_identifier(model_id, "model_id")
    _validate_public_identifier(model_revision, "model_revision")
    if (dataset_id is None) != (dataset_revision is None):
        raise ValueError("dataset_id and dataset_revision must be provided together")
    if dataset_id is not None:
        _validate_public_identifier(dataset_id, "dataset_id")
        _validate_public_identifier(dataset_revision, "dataset_revision")
    if not isinstance(config_sha256, str) or not _SHA256.fullmatch(config_sha256):
        raise ValueError("config_sha256 must be a lowercase SHA-256 digest")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    metadata: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": experiment_id,
        "model_id": model_id,
        "model_revision": model_revision,
    }
    if dataset_id is not None:
        metadata.update(dataset_id=dataset_id, dataset_revision=dataset_revision)
    metadata.update(config_sha256=config_sha256, seed=seed)
    return metadata
