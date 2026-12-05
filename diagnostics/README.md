# Frozen diagnostic records

The unchanged `reproduce.py` reads `protocol.json` and `data/` plus the required `code/data` reference tables, and re-aggregates the fixed diagnostic records. It writes a new summary to the supplied `--output` path or `work/diagnostics/` by default. It does not train source models or measure new hardware timing.

The full source-training diagnostic stages are separate modules under `code/full_retraining/`. See the root reproduction guide for current entry points. Original scientific values and protocol definitions in this directory are unchanged.
