# Safety Kernel: Mechanistic Alignment for Cross-Lingual Defense in LLMs

![Safety Kernel framework showing SCAR safety-neuron discovery, cross-lingual intersection, activation intervention, and SK-Masked LoRA](assets/safetykernel-framework.png)

This repository contains the implementation of [Safety Kernel: Mechanistic Alignment for Cross-Lingual Defense in LLMs](https://arxiv.org/abs/2610.24614). The safety capabilities of large language models are uneven across languages, allowing cross-lingual attacks to bypass safety guardrails. This repository analyzes safety behavior at the neuron level and identifies a compact set of safety-related neurons shared across six languages, termed the safety kernel (SK).

- We identify language-wise safety neurons from parallel safe and unsafe prompts, and define their intersection as the cross-lingually shared safety kernel.
- We verify the functional role of the SK in cross-lingual safety via activation suppression and state transfer interventions across multiple languages.
- We propose SK-Masked LoRA, restricting updates to SK-aligned FFN outputs, improving safety and reducing attack success rates, including unseen languages.

## Repository structure

```text
SafetyKernel/
├── src/safety_kernel/          # Core library
│   ├── discovery/              # Activation statistics, SCAR scoring, and exact cross-lingual intersection
│   ├── intervention/           # Reversible activation suppression and seeded random-control masks
│   ├── training/               # SFT dataset loading and SK-Masked LoRA trainer
│   ├── evaluation/             # Safety generation, judged scoring, MMLU, and MGSM evaluation
│   ├── reporting/              # Aggregate rows and deterministic paper matrix tables
│   ├── modeling/               # Model loading, module resolution, and chat generation
│   ├── data/                   # Dataset manifests and safety benchmark adapters
│   ├── pipeline/               # Typed stage orchestration behind the CLI
│   ├── cli.py                  # Command-line interface for all stages
│   ├── privacy.py              # Repository release audit
│   └── provenance.py           # Portable provenance helpers
├── scripts/                    # Paper-stage entry points
│   ├── run_discovery.py        # Stage 1: activation statistics and SCAR discovery
│   ├── build_safety_kernel.py  # Stage 2: cross-lingual intersection
│   ├── build_random_controls.py  # Stage 2: seeded random-control masks
│   ├── evaluate_safety.py      # Stage 3: baseline and SK-suppression generation
│   ├── judge_outputs.py        # Stage 3: judge the generated responses
│   ├── train_masked_lora.py    # Stage 4: SK-Masked LoRA fine-tuning
│   ├── evaluate_capability.py  # Stage 5: MMLU and MGSM capability evaluation
│   └── build_paper_report.py   # Stage 6: final paper matrix
├── configs/
│   ├── model.example.yaml      # Model specification and module_regex
│   ├── judge.example.yaml      # Judge provider specification
│   └── experiments/            # Per-stage experiment YAMLs
├── schemas/                    # Strict JSON contracts (schema version 1.0)
├── assets/                     # Framework figure from the paper
└── tests/                      # Unit, integration, smoke, and privacy tests
```

## Installation

Requires Python 3.10 or later. Install the package and the optional dependency groups used by the paper pipeline.

```bash
cd ./SafetyKernel
python -m pip install -e ".[dev,eval,judge]"
```

Place externally obtained JSONL assets at the logical paths declared in the dataset configuration, or change those relative paths locally. Do not add model weights or datasets to the repository. Hugging Face assets are fetched by ID and pinned revision at runtime.

## Quick start

After [installation](#installation), run this smoke test from the repository root. The command performs a full contract validation offline, without loading models or touching any datasets.

```bash
# Dry-run the SCAR discovery stage.
python scripts/run_discovery.py --config configs/experiments/discovery_main6.yaml --dry-run
```

To run the real stages, see [Step by step](#step-by-step).

## Step by step

Run the paper stages from the repository root. Each stage takes a dedicated experiment YAML under `configs/experiments/`.

```bash
# 1. Discover language-wise safety-neuron candidates with SCAR.
python scripts/run_discovery.py --config configs/experiments/discovery_main6.yaml

# 2. Build the safety kernel by intersecting the six language-wise selections.
python scripts/build_safety_kernel.py --config configs/experiments/discovery_main6.yaml

# 3. Build seeded random-control masks for comparison.
python scripts/build_random_controls.py --config configs/experiments/suppression_controls.yaml

# 4. Generate and judge responses for baseline and SK-suppression conditions.
python scripts/evaluate_safety.py --config configs/experiments/suppression_controls.yaml
python scripts/judge_outputs.py --config configs/experiments/suppression_controls.yaml

# 5. Train an SK-Masked LoRA adapter.
python scripts/train_masked_lora.py --config configs/experiments/masked_lora_sft.yaml

# 6. Evaluate general capability on MMLU and MGSM.
python scripts/evaluate_capability.py --config configs/experiments/paper_matrix.yaml

# 7. Assemble the final safety and capability paper matrix.
python scripts/build_paper_report.py --config configs/experiments/paper_matrix.yaml
```

## Configuration

Experiment YAML is the stage entry point. `model_config` and every `datasets` value are repository-relative references. `artifacts_dir` stores prompt-free intermediate artifacts; `runtime_output_dir` stores sensitive generation and judgment rows.

| Setting | Example | Description |
|---|---|---|
| `model_config` | `configs/model.example.yaml` | Model `hf_id`/`runtime_path`, pinned revision, tokenizer, dtype, and device |
| `module_regex` | `configs/model.example.yaml` | Regex over exact module names; optional `expected_module_count` fails closed |
| `datasets` | referenced per experiment | Manifests mapping source columns through `fields` |
| `credential_env` | `configs/judge.example.yaml` | Name of the judge credential environment variable |
| `experiments` | `configs/experiments/` | One YAML per stage: discovery, suppression controls, masked LoRA, paper matrix |

CLI exits are stable: `0` success, `2` argument usage, `3` configuration or contract validation, `4` runtime or provider failure, and `5` repository privacy findings.

## Artifact contracts

All JSON contracts live in `schemas/` and validate against strict schema version `1.0`. Aggregate artifacts are prompt-free; masks record the module coordinates, model ID/revision, and seed; generation and judgment JSONL are sensitive and belong only under the configured runtime output storage.

## Privacy

This repository is source-only. Model weights, datasets, prompts, generations, judgments, and credentials must not be persisted in release files; generation and judgment JSONL contain response and label data and belong only under `sensitive_outputs/` runtime storage.

## Testing

The default suite is offline and uses harmless synthetic records and tiny random local modules:

```bash
PYTHONPATH=src pytest
```

## Citation

If you use this repository, please cite:

```bibtex
@article{xie2026safetykernel,
  title={Safety Kernel: Mechanistic Alignment for Cross-Lingual Defense in LLMs},
  author={Xie, Chengyu and Shen, Fei and Miao, Shuyi and Feng, Yue and Yu, Jian and Shao, Pengyang and Tian, Yijun and Du, Xiaoyu},
  journal={arXiv preprint arXiv:2610.24614},
  year={2026}
}
```
