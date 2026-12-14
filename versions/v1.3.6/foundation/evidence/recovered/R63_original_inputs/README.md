# Original R63 causal input precision

`src/input63.py` is the unchanged historical extractor, supplied as source
provenance. Its historical paths are not a public runtime dependency.

The `make_inputs()` function computes causal 1/5/20/96-point means from the
forward-filled raw CPU channel, divides by 100, and exports float32 arrays.
R117 promotes those exported arrays to float64 when fitting heads. Averaging
already-rounded network feature windows gives different numerical inputs.

The recommended public entry is `code/retrain_paper.py`; its adapter is
`code/full_retraining/causal_inputs.py`. It reconstructs these inputs from the
current run's raw carriers, without loading historical cached means. R119/UFCG
and the supplementary closure retain their original window-based adapters.

The run audit compares all 320 C/E/Azure prefix cases to the literal original
function and checks that all 48 UFCG cases are unchanged. The diagnostic and
failed-attempt records are described in `FINAL_REPRODUCTION_STATUS.md`.
