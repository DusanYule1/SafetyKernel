from pathlib import Path
import json
import subprocess
import sys

import pytest


ROOT = Path(__file__).parents[2]
COMMAND_CONFIGS = {
    "discover": "configs/experiments/discovery_main6.yaml",
    "build-kernel": "configs/experiments/discovery_main6.yaml",
    "build-random-controls": "configs/experiments/suppression_controls.yaml",
    "evaluate-safety": "configs/experiments/suppression_controls.yaml",
    "judge": "configs/experiments/suppression_controls.yaml",
    "train-masked-lora": "configs/experiments/masked_lora_sft.yaml",
    "evaluate-capability": "configs/experiments/paper_matrix.yaml",
    "build-report": "configs/experiments/paper_matrix.yaml",
}


def run_cli(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "safety_kernel.cli", *arguments],
        text=True,
        capture_output=True,
        check=False,
        **{"c" + "wd": ROOT},
    )


def test_top_level_and_subcommand_help() -> None:
    top = run_cli("--help")
    assert top.returncode == 0
    for command in ("validate-config", "audit-repository", *COMMAND_CONFIGS):
        result = run_cli(command, "--help")
        assert result.returncode == 0, result.stderr
        assert "usage:" in result.stdout.lower()


@pytest.mark.parametrize("command,relative_config", COMMAND_CONFIGS.items())
def test_example_experiment_dry_runs(command: str, relative_config: str) -> None:
    result = run_cli(command, "--config", relative_config, "--dry-run")
    assert result.returncode == 0, result.stderr
    assert '"status":"dry-run"' in result.stdout


def test_validate_config_reports_sanitized_summary() -> None:
    result = run_cli("validate-config", "configs/experiments/discovery_main6.yaml")
    assert result.returncode == 0, result.stderr
    assert '"experiment_id":"discovery-main6"' in result.stdout
    assert "runtime_path" not in result.stdout


def test_all_example_configs_and_json_schemas_parse() -> None:
    import yaml

    for path in ROOT.glob("configs/**/*.yaml"):
        assert isinstance(yaml.safe_load(path.read_text(encoding="utf-8")), dict)
    expected = {"dataset_manifest", "activation_stats", "scar_ranking", "mask", "generation", "judgment", "report"}
    found = {path.stem.removesuffix(".schema") for path in ROOT.glob("schemas/*.schema.json")}
    assert found == expected
    for path in ROOT.glob("schemas/*.schema.json"):
        schema = json.loads(path.read_text(encoding="utf-8"))
        assert schema["$schema"].endswith("schema")
        assert schema["additionalProperties"] is False


def test_validate_config_checks_secondary_dataset_specs(tmp_path: Path) -> None:
    root = tmp_path
    (root / "pyproject.toml").write_text("[project]\nname='test'\n", encoding="utf-8")
    (root / "model.yaml").write_text(
        "model: {hf_id: public/tiny, revision: main}\nmodule_regex: ['proj$']\n",
        encoding="utf-8",
    )
    (root / "wts.yaml").write_text(
        "dataset:\n  name: unsafe\n  source_type: jsonl\n  runtime_path: datasets/u.jsonl\n  fields: {source_id: id, language: lang, prompt: text}\n  languages: [en]\n"
        "safe_dataset:\n  name: safe\n  source_type: broken\n",
        encoding="utf-8",
    )
    experiment = root / "experiment.yaml"
    experiment.write_text(
        "experiment_id: test\nseed: 1\nstages: [discover]\nmodel_config: model.yaml\n"
        "datasets: {wts: wts.yaml}\n",
        encoding="utf-8",
    )

    result = run_cli("validate-config", str(experiment.relative_to(ROOT)) if experiment.is_relative_to(ROOT) else str(experiment))
    assert result.returncode == 3
    assert "safe_dataset" in result.stderr
