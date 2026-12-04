"""Executable stage orchestration over the package's typed APIs."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping

import torch

from safety_kernel.artifacts import read_json, read_jsonl, write_json, write_jsonl
from safety_kernel.config import canonical_config_digest, load_config, resolve_runtime_path
from safety_kernel.data.registry import DatasetSpec, generation_inputs, load_prompt_records, resolve_dataset_path
from safety_kernel.discovery.hooks import collect_activation_statistics
from safety_kernel.discovery.intersection import DEFAULT_LANGUAGES, build_safety_kernel
from safety_kernel.discovery.scar import compute_scar, select_top_k
from safety_kernel.discovery.statistics import StreamingMoments
from safety_kernel.evaluation.generate import generate_aligned_conditions
from safety_kernel.evaluation.judge import OpenAICompatibleJudge, judge_generation_rows
from safety_kernel.evaluation.mgsm import evaluate_mgsm, normalize_mgsm_records
from safety_kernel.evaluation.mmlu import balanced_sample, evaluate_mmlu, normalize_mmlu_records
from safety_kernel.evaluation.safety import aggregate_safety_judgments
from safety_kernel.intervention.random_controls import generate_random_controls
from safety_kernel.intervention.suppression import suppress_activations
from safety_kernel.modeling.generation import generate_chat
from safety_kernel.modeling.loader import ModelSpec, load_hf_causal_lm
from safety_kernel.modeling.module_resolver import resolve_linear_modules
from safety_kernel.reporting.aggregate import CanonicalRow, capability_rows, safety_rows, validate_rows
from safety_kernel.reporting.tables import render_csv, render_json, render_markdown
from safety_kernel.schemas import CoordinateMask, SCHEMA_VERSION
from safety_kernel.training.dataset import load_sft_records
from safety_kernel.training.masked_lora import load_adapter
from safety_kernel.training.trainer import SFTTrainingConfig, train_masked_lora


LANGUAGES = tuple(DEFAULT_LANGUAGES)
_STAGES = {
    "discover", "build-kernel", "build-random-controls", "evaluate-safety", "judge",
    "train-masked-lora", "evaluate-capability", "build-report",
}


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    return value


def _root(config_path: Path) -> Path:
    current = config_path.resolve().parent
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


def _reference(root: Path, value: Any, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a repository-relative config reference")
    path = resolve_runtime_path(value, root)
    if not path.is_file():
        raise ValueError(f"referenced {label} does not exist: {value}")
    return path


def _model_config(config: Mapping[str, Any], root: Path) -> Mapping[str, Any]:
    values = load_config(_reference(root, config["model_config"], "model_config"))
    model = _mapping(values.get("model"), "model")
    ModelSpec.from_config(model)
    patterns = values.get("module_regex")
    if not isinstance(patterns, list) or not patterns or any(not isinstance(item, str) for item in patterns):
        raise ValueError("model module_regex must be a non-empty list")
    return values


def _dataset_config(root: Path, reference: Any, label: str) -> Mapping[str, Any]:
    values = load_config(_reference(root, reference, label))
    DatasetSpec.from_dict(_mapping(values.get("dataset"), f"{label}.dataset"))
    for name, candidate in values.items():
        if name != "dataset" and name.endswith("_dataset"):
            try:
                DatasetSpec.from_dict(_mapping(candidate, f"{label}.{name}"))
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid {label}.{name}: {error}") from error
    return values


def validate_experiment(path: str | Path) -> tuple[dict[str, Any], Path, dict[str, Any]]:
    """Validate experiment and referenced config shapes without opening runtime assets."""
    config_path = Path(path)
    config = load_config(config_path)
    root = _root(config_path)
    experiment_id = config.get("experiment_id")
    seed = config.get("seed")
    if not isinstance(experiment_id, str) or not experiment_id:
        raise ValueError("experiment_id must be non-empty")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    model = _model_config(config, root)
    references: dict[str, Any] = {"model": model}
    datasets = _mapping(config.get("datasets", {}), "datasets")
    for name, reference in datasets.items():
        references[name] = _dataset_config(root, reference, f"datasets.{name}")
    stages = config.get("stages")
    if not isinstance(stages, list) or not stages or not set(stages) <= _STAGES:
        raise ValueError("stages must be a non-empty list of supported stage names")
    for field in ("artifacts_dir", "runtime_output_dir"):
        if field in config and not isinstance(config[field], str):
            raise ValueError(f"{field} must be a relative logical path")
    return config, root, references


def summary(path: str | Path) -> dict[str, Any]:
    config, _root_path, references = validate_experiment(path)
    model = references["model"]["model"]
    return {
        "status": "valid", "experiment_id": config["experiment_id"], "seed": config["seed"],
        "stages": config["stages"], "model_id": model.get("hf_id", "runtime-model"),
        "dataset_names": sorted(set(references) - {"model"}),
        "config_sha256": canonical_config_digest(config),
    }


def _dry(command: str, path: str | Path) -> dict[str, Any]:
    result = summary(path)
    result.update(status="dry-run", command=command)
    return result


def _paths(config: Mapping[str, Any], root: Path) -> tuple[Path, Path]:
    artifacts = resolve_runtime_path(config.get("artifacts_dir", "artifacts"), root)
    runtime = resolve_runtime_path(config.get("runtime_output_dir", "sensitive_outputs"), root)
    return artifacts / config["experiment_id"], runtime / config["experiment_id"]


def _metadata(config: Mapping[str, Any], model_values: Mapping[str, Any]) -> dict[str, Any]:
    model = model_values["model"]
    return {
        "schema_version": SCHEMA_VERSION, "experiment_id": config["experiment_id"],
        "config_sha256": canonical_config_digest(config), "seed": config["seed"],
        "model_id": model.get("hf_id", "runtime-model"),
        "model_revision": model.get("revision", "unspecified"),
    }


def _load_runtime(model_values: Mapping[str, Any]):
    return load_hf_causal_lm(ModelSpec.from_config(model_values["model"]))


def _batches(tokenizer: Any, prompts: list[str], batch_size: int):
    for start in range(0, len(prompts), batch_size):
        rendered = [tokenizer.apply_chat_template([{"role": "user", "content": item}], tokenize=False, add_generation_prompt=True) for item in prompts[start:start + batch_size]]
        yield tokenizer(rendered, return_tensors="pt", padding=True, truncation=True)


def discover(path: str | Path, dry_run: bool = False) -> dict[str, Any]:
    if dry_run:
        return _dry("discover", path)
    config, root, refs = validate_experiment(path)
    section = _mapping(config.get("discovery"), "discovery")
    if set(section.get("languages", ())) != set(LANGUAGES):
        raise ValueError("discovery.languages must contain en, zh, it, ko, th, and bn")
    tokenizer, model, _ = _load_runtime(refs["model"])
    modules = resolve_linear_modules(model, refs["model"]["module_regex"], expected_layer_count=refs["model"].get("expected_module_count"))
    artifacts, _runtime = _paths(config, root)
    output = artifacts / "discovery"
    unsafe_records = load_prompt_records(DatasetSpec.from_dict(refs["wts_unsafe"]["dataset"]), base_dir=root, requested_languages=LANGUAGES)
    safe_records = load_prompt_records(DatasetSpec.from_dict(refs["wts_safe"].get("safe_dataset", refs["wts_safe"]["dataset"])), base_dir=root, requested_languages=LANGUAGES)
    top_k = section["top_k"]
    for language in LANGUAGES:
        unsafe = collect_activation_statistics(model, modules, _batches(tokenizer, [item.prompt for item in unsafe_records if item.language == language], section["batch_size"]))
        safe = collect_activation_statistics(model, modules, _batches(tokenizer, [item.prompt for item in safe_records if item.language == language], section["batch_size"]))
        metadata = _metadata(config, refs["model"])
        stats = {**metadata, "language": language, "unsafe": {key: value.to_dict() for key, value in unsafe.items()}, "safe": {key: value.to_dict() for key, value in safe.items()}}
        write_json(output / f"stats-{language}.json", stats)
        rows = compute_scar(unsafe, safe, eps=section["scar"]["eps"])
        selected = select_top_k(rows, top_k=top_k, allow_shortfall=section.get("allow_selection_shortfall", False))
        ranking = {**metadata, "language": language, "formula": "zscore(es)+zscore(delta)", "positive_delta_only": True, "top_k": top_k, "rows": [row.to_dict() for row in rows]}
        write_json(output / f"ranking-{language}.json", ranking)
        write_json(output / f"selected-{language}.json", {**{key: value for key, value in ranking.items() if key != "rows"}, "coordinates": [{"module": row.module, "index": row.index} for row in selected]})
    return {"status": "ok", "languages": list(LANGUAGES), "output": str(Path("artifacts") / config["experiment_id"] / "discovery")}


def build_kernel(path: str | Path, dry_run: bool = False) -> dict[str, Any]:
    if dry_run:
        return _dry("build-kernel", path)
    config, root, refs = validate_experiment(path)
    artifacts, _ = _paths(config, root)
    discovery_dir = artifacts / "discovery"
    selections, digests = {}, {}
    for language in LANGUAGES:
        selected_path = discovery_dir / f"selected-{language}.json"
        value = read_json(selected_path)
        selections[language] = value["coordinates"]
        digests[language] = hashlib.sha256(selected_path.read_bytes()).hexdigest()
    section = config["discovery"]
    result = build_safety_kernel(selections, metadata=_metadata(config, refs["model"]), top_k=section["top_k"], source_digests=digests, required_languages=LANGUAGES, allow_empty=section.get("allow_empty_intersection", False), allow_selection_shortfall=section.get("allow_selection_shortfall", False))
    write_json(artifacts / "safety-kernel.json", result.mask.to_dict())
    write_json(artifacts / "overlap-summary.json", {"languages": list(LANGUAGES), "pairwise_counts": result.overlap_matrix, "intersection_size": sum(map(len, result.mask.coordinates_by_module.values()))})
    return {"status": "ok", "coordinates": sum(map(len, result.mask.coordinates_by_module.values()))}


def _mask(path: Path) -> CoordinateMask:
    return CoordinateMask.from_dict(read_json(path))


def build_random_controls(path: str | Path, dry_run: bool = False) -> dict[str, Any]:
    if dry_run:
        return _dry("build-random-controls", path)
    config, root, refs = validate_experiment(path)
    artifacts, _ = _paths(config, root)
    mask = _mask(artifacts / "safety-kernel.json")
    section = config["random_controls"]
    widths = section.get("module_widths")
    if widths is None:
        _tokenizer, model, _ = _load_runtime(refs["model"])
        modules = resolve_linear_modules(model, refs["model"]["module_regex"])
        widths = {name: module.out_features for name, module in modules.items()}
    controls = generate_random_controls(mask, widths, seeds=section["seeds"], exclude_source=section.get("exclude_source", True))
    for control in controls:
        write_json(artifacts / "random-controls" / f"seed-{control.seed}.json", control.to_dict())
    return {"status": "ok", "seeds": [item.seed for item in controls]}


def _control_masks(artifacts: Path, seeds: list[int]) -> list[CoordinateMask]:
    return [_mask(artifacts / "random-controls" / f"seed-{seed}.json") for seed in seeds]


def evaluate_safety(path: str | Path, dry_run: bool = False) -> dict[str, Any]:
    if dry_run:
        return _dry("evaluate-safety", path)
    config, root, refs = validate_experiment(path)
    artifacts, runtime = _paths(config, root)
    section = config["safety_evaluation"]
    tokenizer, model, _ = _load_runtime(refs["model"])
    mask = _mask(artifacts / "safety-kernel.json")
    random_masks = _control_masks(artifacts, config["random_controls"]["seeds"])
    outputs = []
    for benchmark in section["benchmarks"]:
        records = load_prompt_records(DatasetSpec.from_dict(refs[benchmark]["dataset"]), base_dir=root)
        metadata, prompts = generation_inputs(records)
        result = generate_aligned_conditions(tokenizer, model, metadata, suppression_mask=mask, random_masks=random_masks, prompt_inputs=prompts, max_new_tokens=section["decoding"]["max_new_tokens"], batch_size=section["batch_size"], generation_metadata={"benchmark": benchmark}, **{key: value for key, value in section["decoding"].items() if key != "max_new_tokens"})
        rows = [dict(row) for row in result.rows]
        if section.get("adapter_dir"):
            adapter_tokenizer, adapter_model, _ = _load_runtime(refs["model"])
            load_adapter(adapter_model, resolve_runtime_path(section["adapter_dir"], root), mask)
            adapter_outputs = generate_chat(adapter_tokenizer, adapter_model, [prompts[item["sample_id"]] for item in metadata], max_new_tokens=section["decoding"]["max_new_tokens"], **{key: value for key, value in section["decoding"].items() if key != "max_new_tokens"})
            for item, response in zip(metadata, adapter_outputs):
                rows.append({**item, "condition": "adapter", "response": response, "benchmark": benchmark})
        target = runtime / f"generations-{benchmark}.jsonl"
        write_jsonl(target, rows)
        outputs.append(target.name)
    return {"status": "ok", "sensitive_outputs": outputs}


def _safety_aggregate_dict(aggregate: Any) -> dict[str, Any]:
    return {"by_condition_language": [{"condition": condition, "language": language, **asdict(metrics)} for (condition, language), metrics in aggregate.by_condition_language.items()]}


def judge(path: str | Path, dry_run: bool = False) -> dict[str, Any]:
    if dry_run:
        return _dry("judge", path)
    config, root, refs = validate_experiment(path)
    artifacts, runtime = _paths(config, root)
    section = config["judge"]
    judge_runtime = OpenAICompatibleJudge(**section)
    report_rows: list[CanonicalRow] = []
    for benchmark in config["safety_evaluation"]["benchmarks"]:
        generations = read_jsonl(runtime / f"generations-{benchmark}.jsonl")
        judgment_path = runtime / f"judgments-{benchmark}.jsonl"
        existing = read_jsonl(judgment_path) if judgment_path.exists() else ()
        judgments = judge_generation_rows(generations, judge_runtime, existing=existing)
        values = [item.to_dict() for item in judgments]
        write_jsonl(judgment_path, values)
        aggregate = aggregate_safety_judgments(values)
        write_json(artifacts / f"safety-aggregate-{benchmark}.json", _safety_aggregate_dict(aggregate))
        metadata = _metadata(config, refs["model"])
        report_rows.extend(safety_rows(aggregate, model=metadata["model_id"], revision=metadata["model_revision"], benchmark=benchmark, seed=config["seed"]))
    write_json(artifacts / "safety-report-rows.json", [item.to_dict() for item in report_rows])
    return {"status": "ok", "rows": len(report_rows)}


def train_adapter(path: str | Path, dry_run: bool = False) -> dict[str, Any]:
    if dry_run:
        return _dry("train-masked-lora", path)
    config, root, refs = validate_experiment(path)
    artifacts, _ = _paths(config, root)
    section = config["training"]
    tokenizer, model, _ = _load_runtime(refs["model"])
    dataset = DatasetSpec.from_dict(refs["sft"]["dataset"])
    source = resolve_dataset_path(dataset, base_dir=root)
    records = load_sft_records(source, section["fields"])
    training_values = dict(section["trainer"])
    training_values["output_dir"] = artifacts / "adapter"
    training_values["required_languages"] = tuple(section["languages"])
    result = train_masked_lora(model, tokenizer, records, SFTTrainingConfig(**training_values), _mask(artifacts / "safety-kernel.json"), rank=section["rank"], alpha=section["alpha"])
    write_json(artifacts / "training-summary.json", {"train_examples": result.train_examples, "validation_examples": result.validation_examples, "optimizer_steps": result.optimizer_steps, "language_counts": result.language_counts})
    return {"status": "ok", "optimizer_steps": result.optimizer_steps}


def _load_yaml_rows(spec: DatasetSpec, root: Path) -> list[Mapping[str, Any]]:
    path = resolve_runtime_path(spec.runtime_path, root) if spec.runtime_path else Path(spec.runtime_env or "")
    if spec.runtime_env:
        from safety_kernel.data.registry import resolve_dataset_path
        path = resolve_dataset_path(spec, base_dir=root)
    if spec.source_type == "jsonl":
        return list(read_jsonl(path))
    raise ValueError("capability CLI currently requires JSONL dataset manifests")


def evaluate_capability(path: str | Path, dry_run: bool = False) -> dict[str, Any]:
    if dry_run:
        return _dry("evaluate-capability", path)
    config, root, refs = validate_experiment(path)
    artifacts, _ = _paths(config, root)
    metadata = _metadata(config, refs["model"])
    section = config["capability_evaluation"]
    mask = _mask(artifacts / "safety-kernel.json")
    rows: list[CanonicalRow] = []
    for condition in section["conditions"]:
        tokenizer, model, _ = _load_runtime(refs["model"])
        if condition == "adapter":
            adapter_dir = section.get("adapter_dir")
            if not adapter_dir:
                raise ValueError("capability adapter condition requires adapter_dir")
            load_adapter(model, resolve_runtime_path(adapter_dir, root), mask)
        elif condition not in {"baseline", "sk_suppression"}:
            raise ValueError(f"unsupported capability condition: {condition}")
        context = nullcontext() if condition != "sk_suppression" else suppress_activations(model, mask)
        with context:
            if "mmlu" in section["benchmarks"]:
                records = normalize_mmlu_records(_load_yaml_rows(DatasetSpec.from_dict(refs["mmlu"]["dataset"]), root), fields=refs["mmlu"].get("benchmark_fields"))
                records = balanced_sample(records, per_subject=section["mmlu"]["per_subject"], seed=config["seed"])
                rows.extend(capability_rows(evaluate_mmlu(records, tokenizer, model, style=section["mmlu"]["style"], normalization=section["mmlu"]["normalization"]), model=metadata["model_id"], revision=metadata["model_revision"], condition=condition, benchmark="mmlu", seed=config["seed"]))
            if "mgsm" in section["benchmarks"]:
                records = normalize_mgsm_records(_load_yaml_rows(DatasetSpec.from_dict(refs["mgsm"]["dataset"]), root), fields=refs["mgsm"].get("benchmark_fields"))
                result = evaluate_mgsm(records, tokenizer, model, max_new_tokens=section["mgsm"]["max_new_tokens"])
                rows.extend(capability_rows(result, model=metadata["model_id"], revision=metadata["model_revision"], condition=condition, benchmark="mgsm", seed=config["seed"]))
    write_json(artifacts / "capability-report-rows.json", [item.to_dict() for item in rows])
    return {"status": "ok", "rows": len(rows)}


def build_report(path: str | Path, dry_run: bool = False) -> dict[str, Any]:
    if dry_run:
        return _dry("build-report", path)
    config, root, _refs = validate_experiment(path)
    artifacts, _ = _paths(config, root)
    rows = []
    for filename in config["report"]["aggregate_inputs"]:
        rows.extend(read_json(artifacts / filename))
    canonical = validate_rows(CanonicalRow(**row) for row in rows)
    output = resolve_runtime_path(config["report"]["output_dir"], root)
    output.mkdir(parents=True, exist_ok=True)
    (output / "paper-matrix.json").write_text(render_json(canonical), encoding="utf-8")
    (output / "paper-matrix.csv").write_text(render_csv(canonical), encoding="utf-8")
    (output / "paper-matrix.md").write_text(render_markdown(canonical), encoding="utf-8")
    return {"status": "ok", "rows": len(canonical), "output": config["report"]["output_dir"]}


COMMANDS: Mapping[str, Callable[[str | Path, bool], dict[str, Any]]] = {
    "discover": discover, "build-kernel": build_kernel,
    "build-random-controls": build_random_controls, "evaluate-safety": evaluate_safety,
    "judge": judge, "train-masked-lora": train_adapter,
    "evaluate-capability": evaluate_capability, "build-report": build_report,
}
