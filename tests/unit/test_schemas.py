from pathlib import Path

import pytest

from safety_kernel.provenance import build_runtime_metadata, sha256_file
from safety_kernel.schemas import ArtifactMetadata, SCHEMA_VERSION, Coordinate, CoordinateMask
from safety_kernel.intervention.masks import mask_digest


def _mask_dict() -> dict[str, object]:
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": "synthetic-experiment",
        "config_sha256": "a" * 64,
        "seed": 17,
        "languages": ["en", "zh"],
        "selection_rule": "top_positive_delta",
        "coordinates_by_module": {"layer.0.mlp": [1, 4]},
        "model_id": "public-org/public-model",
        "model_revision": "revision-1",
    }


def test_coordinate_round_trip_and_validation() -> None:
    coordinate = Coordinate(module="layer.0.mlp", index=4)

    assert Coordinate.from_dict(coordinate.to_dict()) == coordinate
    with pytest.raises(ValueError, match="nonnegative"):
        Coordinate(module="layer.0.mlp", index=-1)


def test_coordinate_mask_round_trip() -> None:
    mask = CoordinateMask.from_dict(_mask_dict())

    assert mask.to_dict() == _mask_dict()
    assert CoordinateMask.from_dict(mask.to_dict()) == mask


def test_coordinate_mask_canonicalizes_modules_and_indices_for_serialization() -> None:
    left = _mask_dict()
    left["coordinates_by_module"] = {"z.layer": [4, 1], "a.layer": [3, 0]}
    right = _mask_dict()
    right["coordinates_by_module"] = {"a.layer": [0, 3], "z.layer": [1, 4]}

    left_mask = CoordinateMask.from_dict(left)
    right_mask = CoordinateMask.from_dict(right)

    assert left_mask.to_dict() == right_mask.to_dict()
    assert left_mask.to_dict()["coordinates_by_module"] == {
        "a.layer": [0, 3],
        "z.layer": [1, 4],
    }
    assert mask_digest(left_mask) == mask_digest(right_mask)


@pytest.mark.parametrize(
    "updates,match",
    [
        ({"selection_sizes": {"en": 3, "zh": 3}, "allow_selection_shortfall": False}, "top_k"),
        ({"top_k": 3, "allow_selection_shortfall": False}, "selection_sizes"),
        ({"top_k": 3, "selection_sizes": {"en": 3, "zh": 3}}, "allow_selection_shortfall"),
        ({"top_k": 3, "selection_sizes": {"en": 3}, "allow_selection_shortfall": False}, "mask languages"),
        ({"top_k": 3, "selection_sizes": {"en": 4, "zh": 3}, "allow_selection_shortfall": True}, "top_k"),
        ({"top_k": 3, "selection_sizes": {"en": 2, "zh": 3}, "allow_selection_shortfall": False}, "equal top_k"),
        ({"top_k": 3, "selection_sizes": {"en": 0, "zh": 3}, "allow_selection_shortfall": True}, "positive"),
    ],
)
def test_coordinate_mask_rejects_contradictory_selection_metadata(updates, match: str) -> None:
    values = {**_mask_dict(), **updates}

    with pytest.raises(ValueError, match=match):
        CoordinateMask.from_dict(values)


@pytest.mark.parametrize(
    "coordinates",
    [
        {"layer.0.mlp": [-1]},
        {"layer.0.mlp": [2, 2]},
    ],
)
def test_coordinate_mask_rejects_invalid_indices(coordinates: dict[str, list[int]]) -> None:
    values = _mask_dict()
    values["coordinates_by_module"] = coordinates

    with pytest.raises(ValueError):
        CoordinateMask.from_dict(values)


def test_coordinate_mask_rejects_local_model_path() -> None:
    values = _mask_dict()
    values["model_id"] = "C" + ":" + "/" + "private/model"

    with pytest.raises(ValueError, match="public identifier"):
        CoordinateMask.from_dict(values)


def test_coordinate_mask_rejects_nonportable_language_identifier() -> None:
    values = _mask_dict()
    values["languages"] = ["en", "/" + "private/language"]

    with pytest.raises(ValueError, match="public identifier"):
        CoordinateMask.from_dict(values)


def test_coordinate_mask_coordinates_cannot_be_mutated_after_validation() -> None:
    mask = CoordinateMask.from_dict(_mask_dict())

    with pytest.raises(TypeError):
        mask.coordinates_by_module["layer.0.mlp"] = (99,)

    assert mask.to_dict()["coordinates_by_module"] == {"layer.0.mlp": [1, 4]}


def test_coordinate_mask_rejects_unknown_or_invalid_common_metadata() -> None:
    values = _mask_dict()
    values["local_path"] = "artifacts/model"
    with pytest.raises(ValueError, match="unknown"):
        CoordinateMask.from_dict(values)

    values = _mask_dict()
    values["config_sha256"] = "not-a-digest"
    with pytest.raises(ValueError, match="SHA-256"):
        CoordinateMask.from_dict(values)


def test_sha256_file_streams_file_content(tmp_path: Path) -> None:
    artifact = tmp_path / "artifact.txt"
    artifact.write_bytes(b"abc")

    assert sha256_file(artifact) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


@pytest.mark.parametrize("chunk_size", [0, -1])
def test_sha256_file_requires_positive_chunk_size(tmp_path: Path, chunk_size: int) -> None:
    artifact = tmp_path / "artifact.txt"
    artifact.write_bytes(b"abc")

    with pytest.raises(ValueError, match="positive"):
        sha256_file(artifact, chunk_size=chunk_size)


def test_artifact_metadata_from_dict_round_trip() -> None:
    values = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": "synthetic-experiment",
        "config_sha256": "a" * 64,
        "seed": 17,
    }

    metadata = ArtifactMetadata.from_dict(values)

    assert metadata.to_dict() == values


@pytest.mark.parametrize("invalid", [None, [], "metadata"])
def test_artifact_metadata_from_dict_rejects_non_mapping(invalid: object) -> None:
    with pytest.raises(ValueError, match="mapping"):
        ArtifactMetadata.from_dict(invalid)


def test_artifact_metadata_from_dict_rejects_invalid_field_names_and_types() -> None:
    values: dict[object, object] = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": "synthetic-experiment",
        "config_sha256": "a" * 64,
        "seed": 17,
        1: "unexpected",
    }
    with pytest.raises(ValueError, match="field names"):
        ArtifactMetadata.from_dict(values)

    values.pop(1)
    values["seed"] = "17"
    with pytest.raises(ValueError, match="seed"):
        ArtifactMetadata.from_dict(values)


def test_runtime_metadata_contains_only_public_provenance() -> None:
    metadata = build_runtime_metadata(
        experiment_id="synthetic-experiment",
        model_id="public-org/public-model",
        model_revision="revision-1",
        dataset_id="public-org/public-data",
        dataset_revision="revision-2",
        config_sha256="b" * 64,
        seed=23,
    )

    assert metadata == {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": "synthetic-experiment",
        "model_id": "public-org/public-model",
        "model_revision": "revision-1",
        "dataset_id": "public-org/public-data",
        "dataset_revision": "revision-2",
        "config_sha256": "b" * 64,
        "seed": 23,
    }


def test_runtime_metadata_rejects_local_paths_and_machine_fields() -> None:
    with pytest.raises(ValueError, match="public identifier"):
        build_runtime_metadata(
            experiment_id="synthetic-experiment",
            model_id="/" + "home/example/model",
            model_revision="main",
            dataset_id=None,
            dataset_revision=None,
            config_sha256="b" * 64,
            seed=23,
        )


def test_runtime_metadata_validates_experiment_id() -> None:
    with pytest.raises(ValueError, match="experiment_id"):
        build_runtime_metadata(
            experiment_id="C" + ":" + "private-experiment",
            model_id="public-org/public-model",
            model_revision="main",
            dataset_id=None,
            dataset_revision=None,
            config_sha256="b" * 64,
            seed=23,
        )
