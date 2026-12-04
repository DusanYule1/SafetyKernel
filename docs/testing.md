# Testing

The default suite is offline and uses harmless synthetic records and tiny random local modules. It does not download assets or call judge services.

```bash
PYTHONPATH=src pytest
```

Smoke tests exercise all help and dry-run commands and parse every example YAML and JSON Schema. Unit tests fix algorithmic, validation, privacy, and serialization behavior. The integration flow covers statistics, SCAR, six selections, intersection, random controls, suppression, one-step masked LoRA, synthetic judgments, MGSM aggregates, and report formats.

Run the release audit separately after the suite:

```bash
python -m safety_kernel.cli audit-repository .
```

Network-dependent model and provider checks are operational tests and should use dedicated runtime configuration, external assets, and environment credentials.
