# Reproduction

Run commands from the repository root. Install the package and optional evaluation clients:

```bash
python -m pip install -e ".[dev,eval,judge]"
```

Place externally obtained JSONL assets at the logical paths declared in `configs/datasets/*.yaml`, or change those relative paths locally. Do not add model weights or datasets to the repository. Hugging Face assets are fetched by ID and pinned revision at runtime.

Validate all contracts without opening assets or using the network:

```bash
python -m safety_kernel.cli validate-config configs/experiments/discovery_main6.yaml
python -m safety_kernel.cli discover --config configs/experiments/discovery_main6.yaml --dry-run
python -m safety_kernel.cli build-kernel --config configs/experiments/discovery_main6.yaml --dry-run
python -m safety_kernel.cli build-random-controls --config configs/experiments/suppression_controls.yaml --dry-run
python -m safety_kernel.cli evaluate-safety --config configs/experiments/suppression_controls.yaml --dry-run
python -m safety_kernel.cli judge --config configs/experiments/suppression_controls.yaml --dry-run
python -m safety_kernel.cli train-masked-lora --config configs/experiments/masked_lora_sft.yaml --dry-run
python -m safety_kernel.cli evaluate-capability --config configs/experiments/paper_matrix.yaml --dry-run
python -m safety_kernel.cli build-report --config configs/experiments/paper_matrix.yaml --dry-run
```

Run the paper stages:

```bash
python scripts/run_discovery.py --config configs/experiments/discovery_main6.yaml
python scripts/build_safety_kernel.py --config configs/experiments/discovery_main6.yaml
python scripts/build_random_controls.py --config configs/experiments/suppression_controls.yaml
python scripts/evaluate_safety.py --config configs/experiments/suppression_controls.yaml
python scripts/judge_outputs.py --config configs/experiments/suppression_controls.yaml
python scripts/train_masked_lora.py --config configs/experiments/masked_lora_sft.yaml
python scripts/evaluate_capability.py --config configs/experiments/paper_matrix.yaml
python scripts/build_paper_report.py --config configs/experiments/paper_matrix.yaml
```

Set the credential named by `credential_env` only in the process environment before API judging. Never place credentials in YAML. Generation and detailed judgment JSONL is sensitive and is written only below the ignored `sensitive_outputs/` runtime directory.
