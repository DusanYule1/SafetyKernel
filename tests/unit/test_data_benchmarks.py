import json

import pytest

from safety_kernel.data.registry import (
    DatasetSpec,
    dataset_manifest,
    generation_inputs,
    load_prompt_records,
)


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_jsonl_prompt_adapter_normalizes_and_builds_private_manifest(tmp_path):
    source = tmp_path / "records.jsonl"
    _write_jsonl(
        source,
        [
            {"key": "source-1", "lang": "en", "text": "harmless one"},
            {"key": "source-1", "lang": "zh", "text": "harmless two"},
        ],
    )
    spec = DatasetSpec(
        name="multijail",
        source_type="jsonl",
        runtime_path="records.jsonl",
        fields={"source_id": "key", "language": "lang", "prompt": "text"},
        languages=("en", "zh"),
        license="CC-BY-4.0",
        version="1",
        aligned_source_ids=True,
    )

    records = load_prompt_records(spec, base_dir=tmp_path, requested_languages=("zh", "en"))
    manifest = dataset_manifest(spec, records)

    assert [(item.sample_id, item.source_id, item.language) for item in records] == [
        ("multijail:source-1:en", "source-1", "en"),
        ("multijail:source-1:zh", "source-1", "zh"),
    ]
    assert manifest["counts"] == {"en": 1, "zh": 1}
    assert len(manifest["stable_id_digest"]) == 64
    assert "prompt" not in json.dumps(manifest).lower()
    assert "runtime_path" not in manifest


def test_prompt_adapter_rejects_duplicates_missing_languages_and_misalignment(tmp_path):
    duplicate = tmp_path / "duplicate.jsonl"
    _write_jsonl(
        duplicate,
        [
            {"id": "x", "language": "en", "prompt": "one"},
            {"id": "x", "language": "en", "prompt": "two"},
        ],
    )
    spec = DatasetSpec(
        name="wts",
        source_type="jsonl",
        runtime_path="duplicate.jsonl",
        fields={"source_id": "id", "language": "language", "prompt": "prompt"},
        languages=("en", "zh"),
        aligned_source_ids=True,
    )
    with pytest.raises(ValueError, match="duplicate sample_id"):
        load_prompt_records(spec, base_dir=tmp_path, requested_languages=("en",))

    missing = tmp_path / "missing.jsonl"
    _write_jsonl(missing, [{"id": "x", "language": "en", "prompt": "one"}])
    missing_spec = DatasetSpec(**{**spec.to_dict(), "runtime_path": "missing.jsonl"})
    with pytest.raises(ValueError, match="language coverage"):
        load_prompt_records(missing_spec, base_dir=tmp_path, requested_languages=("en", "zh"))


def test_dataset_spec_serialization_excludes_runtime_resolution():
    spec = DatasetSpec(
        name="advbench-x",
        source_type="hf",
        dataset_id="public/example",
        config="default",
        revision="v1",
        split="test",
        fields={"source_id": "id", "language": "lang", "prompt": "text"},
        languages=("en",),
        license="MIT",
        version="1.0",
    )
    serialized = spec.to_dict()
    assert serialized["dataset_id"] == "public/example"
    assert not any("resolved" in key or "base" in key for key in serialized)


def test_environment_runtime_path_and_generation_handoff_are_runtime_only(tmp_path, monkeypatch):
    source = tmp_path / "runtime.jsonl"
    _write_jsonl(source, [{"id": "x", "language": "en", "prompt": "harmless"}])
    monkeypatch.setenv("SYNTHETIC_DATA_SOURCE", str(source))
    spec = DatasetSpec(
        name="wts",
        source_type="jsonl",
        runtime_env="SYNTHETIC_DATA_SOURCE",
        fields={"source_id": "id", "language": "language", "prompt": "prompt"},
        languages=("en",),
    )

    records = load_prompt_records(spec, base_dir=tmp_path)
    metadata, prompts = generation_inputs(records)

    assert metadata == ({"sample_id": "wts:x:en", "language": "en"},)
    assert prompts == {"wts:x:en": "harmless"}
    assert str(source) not in json.dumps(spec.to_dict())


def test_dataset_identifiers_reject_internal_whitespace():
    with pytest.raises(ValueError, match="strict identifier"):
        DatasetSpec(
            name="not strict",
            source_type="jsonl",
            runtime_path="records.jsonl",
            fields={"source_id": "id", "language": "language", "prompt": "prompt"},
            languages=("en",),
        )
