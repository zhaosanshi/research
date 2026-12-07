# Data Contents

This folder contains result JSON files, evaluation instance JSONL files, and human adjudication records used by the paper.

The JSON files include aggregate results and, where needed, model outputs for auditing parser compliance, content preservation, source free steering, cross format transfer, held out layer selection, geometric alignment, format failure prediction, tool-call schema replication, and rank ablation.

The `instances/` folder contains:

- `entities_all_60.jsonl`: all entities with category, description, keys, and train/eval split.
- `eval_instances_96.jsonl`: one record per held out evaluation pair with baseline, DAS, and random outputs.
- `cp_field_judgments.jsonl`: one record per field-level content-preservation judgment.
- `roundtrip_outputs.jsonl`: round-trip extraction records with strict and loose recovery labels.

The human adjudication folder includes:

- `positive_audit_96.csv`
- `roundtrip_failures_19.csv`
- `README.md`

Local paths in result metadata have been replaced with placeholder tokens. The files do not include model weights, API credentials, private data, or git history.
