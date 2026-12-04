from pathlib import Path

import pytest

from safety_kernel.artifacts import read_json, read_jsonl, write_json, write_jsonl


def test_atomic_json_and_jsonl_round_trip_at_absolute_runtime_path(tmp_path: Path):
    json_path = tmp_path / "nested" / "artifact.json"
    jsonl_path = tmp_path / "rows.jsonl"

    write_json(json_path, {"model_id": "acme/model", "count": 2})
    write_jsonl(jsonl_path, [{"id": "a"}, {"id": "b"}])

    assert read_json(json_path) == {"count": 2, "model_id": "acme/model"}
    assert read_jsonl(jsonl_path) == [{"id": "a"}, {"id": "b"}]
    assert not list(tmp_path.glob(".*.tmp"))


def test_artifact_writes_reject_absolute_paths_in_nested_mappings(tmp_path: Path):
    target = tmp_path / "artifact.json"
    with pytest.raises(ValueError, match="absolute path"):
        write_json(target, {"metadata": {"source": "/" + "private/runtime/model"}})
    with pytest.raises(ValueError, match="absolute path"):
        write_jsonl(target, [{"source": "C" + ":/private/runtime/model"}])
    assert not target.exists()
