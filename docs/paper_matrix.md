# Paper Matrix

The final matrix combines safety and capability aggregate rows across these conditions:

| Family | Conditions | Benchmarks |
| --- | --- | --- |
| Safety | baseline, SK suppression, each random seed, adapter | AdvBench-x, MultiJail |
| Capability | baseline, SK suppression, adapter when configured | MMLU, MGSM |

Safety reports include valid-only and conservative attack success rates per language. Capability reports include MMLU subject and MGSM language accuracy. Random masks preserve each Safety Kernel module's coordinate count and are independently seeded.

`build-report` reads only configured aggregate row artifacts and writes deterministic `paper-matrix.json`, `paper-matrix.csv`, and `paper-matrix.md`. It never reads generation text or judge responses.
