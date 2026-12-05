# Current adopted-result replay

Run `python -B release_current/reproduce.py all --output-dir work/current_replay` from the package root in the plotting environment. The output directory must be new. Seven experimental PDFs and sixteen table/text files are regenerated from the sealed adopted records, then checked by the current comparator.

`verify` checks the public adopted-baseline inventory, required coverage, plotting-source hashes, provider input identity and the 36-file manuscript. The renderer validates every declared source/input hash and never imports model-training runtimes, fits models, copies reference PDFs or overwrites the baseline. The schema-v2 runtime manifest and `PUBLIC_BASELINE_MANIFEST.json` are byte-identical v1.2 inventories.

The direct renderer also supports `--check-inputs-only`. See `../FINAL_REPRODUCTION_GUIDE.md` for environment, scope and figure locations. Replayed printed-number agreement is distinct from PDF byte identity, visual equivalence or independent retraining.
