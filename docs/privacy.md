# Privacy

This repository is source-only. Do not persist model weights, datasets, prompts, generations, detailed judgments, credentials, machine identifiers, or resolved runtime paths in release files.

The ignored directories `datasets/`, `models/`, `cache/`, `artifacts/`, `checkpoints/`, `sensitive_outputs/`, and `reports/` are runtime storage. Ignoring does not make content safe to share. Generation and judgment JSONL are especially sensitive and must remain under configured runtime output storage.

Credentials are read from the environment variable named by `credential_env`. Configuration stores only that variable name, never its value. Use short-lived credentials and provider-side access controls.

Before release, run:

```bash
python -m safety_kernel.cli audit-repository .
```

The audit rejects credential-like material, local path leakage, machine metadata, symlinks, model weights, data dumps outside explicitly synthetic fixtures, and imports from private research workspaces.
