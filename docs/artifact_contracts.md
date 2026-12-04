# Artifact Contracts

JSON contracts live in `schemas/`. Canonical JSON writes reject non-finite values and host-local references.

- Activation statistics contain streaming counts, means, and M2 values by module and condition. They contain no raw activations or prompts.
- SCAR rankings contain coordinate-level aggregate statistics, ranks, eligibility, and selection. The persisted formula is `zscore(es)+zscore(delta)` and only positive delta is eligible.
- Selected ranking files contain module/index pairs only.
- Masks identify exact model module output coordinates, model ID/revision, source digests, language coverage, and seed.
- Generation JSONL contains responses and optionally prompts. It is sensitive and belongs only under `sensitive_outputs/`.
- Judgment JSONL contains per-sample labels and provider execution metadata. It is sensitive even when no rationale is stored.
- Reports contain aggregate cells only: public model/revision, condition, benchmark, group, metric, denominator, error count, and seed.

Schema version `1.0` is strict. Unknown fields, missing languages, mismatched modules, out-of-range coordinates, duplicate IDs, and malformed labels fail explicitly.
