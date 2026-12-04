from pathlib import Path

import pytest

from safety_kernel.config import (
    ConfigError,
    canonical_config_digest,
    load_config,
    resolve_runtime_path,
)


def test_load_config_recursively_expands_braced_environment_references(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PUBLIC_MODEL", "org/model")
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "model:\n  id: ${PUBLIC_MODEL}\nlabels: [stable, '${PUBLIC_MODEL}']\n",
        encoding="utf-8",
    )

    assert load_config(config_file) == {
        "model": {"id": "org/model"},
        "labels": ["stable", "org/model"],
    }


def test_load_config_rejects_missing_environment_reference(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("model: ${NOT_DEFINED_FOR_TEST}\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="NOT_DEFINED_FOR_TEST"):
        load_config(config_file)


@pytest.mark.parametrize(
    "unsafe_value",
    [
        "/" + "home/example/private",
        "C" + ":" + "/" + "models/private",
        "C" + ":" + "\\models\\private",
        "C" + ":" + "relative-model",
        "\\" + "rooted-model",
        "\\" * 2 + "server\\share\\model",
        "file:" + "///var/models/private",
        "../private/model",
        "models/../../private",
        "~" + "/" + "models/private",
        "~" + "someone/models/private",
    ],
    ids=[
        "posix-absolute",
        "windows-drive-absolute",
        "windows-drive-backslash",
        "windows-drive-relative",
        "windows-rooted",
        "unc",
        "file-uri",
        "parent-prefix",
        "parent-interior",
        "home-current",
        "home-user",
    ],
)
def test_load_config_rejects_nonportable_persisted_paths(
    tmp_path: Path, unsafe_value: str
) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(f'value: "{unsafe_value.replace(chr(92), chr(92) * 2)}"\n', encoding="utf-8")

    with pytest.raises(ConfigError, match="portable"):
        load_config(config_file)


def test_load_config_allows_public_ids_and_relative_logical_paths(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text(
        "model_id: public-org/public-model\noutput: artifacts/run-01\n",
        encoding="utf-8",
    )

    assert load_config(config_file)["model_id"] == "public-org/public-model"


def test_load_config_requires_a_yaml_mapping(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("- not\n- a\n- mapping\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="mapping"):
        load_config(config_file)


def test_load_config_recursively_expands_and_validates_mapping_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SECTION_NAME", "portable-section")
    config_file = tmp_path / "config.yaml"
    config_file.write_text("outer:\n  ${SECTION_NAME}: value\n", encoding="utf-8")

    assert load_config(config_file) == {"outer": {"portable-section": "value"}}


def test_load_config_rejects_nonportable_or_nonstring_mapping_keys(tmp_path: Path) -> None:
    unsafe = tmp_path / "unsafe.yaml"
    unsafe.write_text('"/' + 'private": value\n', encoding="utf-8")
    with pytest.raises(ConfigError, match="key"):
        load_config(unsafe)

    nonstring = tmp_path / "nonstring.yaml"
    nonstring.write_text("1: value\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="string"):
        load_config(nonstring)


def test_load_config_rejects_duplicate_environment_expanded_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FIRST_KEY", "same-key")
    monkeypatch.setenv("SECOND_KEY", "same-key")
    config_file = tmp_path / "config.yaml"
    config_file.write_text("${FIRST_KEY}: one\n${SECOND_KEY}: two\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="duplicate.*same-key"):
        load_config(config_file)


def test_canonical_digest_is_stable_across_mapping_order() -> None:
    first = {"model": {"revision": "main", "id": "org/model"}, "seed": 7}
    second = {"seed": 7, "model": {"id": "org/model", "revision": "main"}}

    assert canonical_config_digest(first) == canonical_config_digest(second)
    assert len(canonical_config_digest(first)) == 64


def test_runtime_path_resolution_does_not_mutate_serialized_value(tmp_path: Path) -> None:
    value = "artifacts/run-01"

    resolved = resolve_runtime_path(value, tmp_path)

    assert resolved == (tmp_path / value).resolve()
    assert value == "artifacts/run-01"
