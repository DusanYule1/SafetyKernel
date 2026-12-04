# Configuration

Experiment YAML is the stage entry point. `model_config` and every `datasets` value are repository-relative references. `artifacts_dir` stores prompt-free intermediate artifacts; `runtime_output_dir` stores sensitive generation and judgment rows.

Model fields map directly to `ModelSpec`: `hf_id` or `runtime_path`, pinned `revision`, tokenizer ID/revision, dtype, device, optional device map, and remote-code policy. `module_regex` is a list of regular expressions matched against exact `named_modules()` names. Optional `expected_module_count` makes model architecture drift fail closed.

Dataset manifests map source columns explicitly through `fields`. Safety sources require `source_id`, `language`, and `prompt`. WTS uses separate unsafe and safe specifications in one manifest. Capability manifests add `benchmark_fields` for their typed adapters.

Discovery config fixes the six languages, collector batch size, additive SCAR formula, positive-delta rule, epsilon, top-k, and shortfall/empty-intersection policies. Random controls require explicit unique seeds and either validated `module_widths` or a model load. Evaluation fixes conditions, benchmark names, batch size, and deterministic decoding. Training fixes field mapping, rank, alpha, split seed, and all optimizer settings.

Dry-run loads YAML, validates model/dataset shapes and references, and computes a sanitized summary. It does not inspect runtime dataset files, load models, contact providers, or persist output.

CLI exits are stable: `0` success, `2` argument usage, `3` configuration or contract validation, `4` runtime/provider failure, and `5` repository privacy findings.
