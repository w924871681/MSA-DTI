# Recompute the Group A validation scores on CUDA

This directory can be copied to a new location. It contains the 132 previously trained Bitbrains C1 source states (66 architecture configurations × two horizons), 80 development prefixes up to and including their selection points, the source-fitted normalization, historical case seeds, architecture definitions, feature construction, and an adaptation runner. The (H=1) and (H=4) initializations of the selected A22 are `inputs/checkpoints/H1/A22.pt` and `inputs/checkpoints/H4/A22.pt`. Keep both files with their horizon identifiers.

## Environment

The recorded checks used Windows, CPython 3.13.5, NumPy 2.1.3, PyTorch 2.13.0+cu126 and an NVIDIA GeForce RTX 3060 Laptop GPU. Use a CUDA-compatible driver. Install the dependencies in a dedicated Python environment if needed.

```powershell
python -m pip install -r requirements.txt
```

## Run

Run the following from this directory. `-I` isolates the interpreter from caller-supplied Python paths and `-B` suppresses Python bytecode caches. The chosen output path must not already exist. Use the slugs in `inputs/tasks.json` and zero-based architecture indices 0–65.

```powershell
python -I -B replay_gpu.py --case vm1033_H1_K10 vm1033_H4_K20 --arch 22 --output local_A22_check.json
python -I -B replay_gpu.py --all --output local_all_5280.json
```

The first command performs 100 full-support SGD updates across two tasks. The second performs 264,000 updates across 5,280 task–architecture pairs and takes substantially longer. For both commands the runner loads the original horizon-specific source state afresh for each task. It performs 50 full-support SGD steps with learning rate 0.01, mean squared error and gradient clipping at 1. It then scores all valid observed validation windows without further parameter updates. MSE is averaged first over the horizon and then over windows. For the full run each VM has the same four task settings; the manuscript-level ranking weights those settings and then the VMs equally.

The source states, prefixes, normalization and task manifest are checked against `inputs/sha256.json`. After scoring, the runner opens the separate `expected/replay.csv` to compare the reported MSE and adapted-tensor fingerprint for each row with the historical record. A mismatch produces a receipt and a nonzero exit status. `verification_gpu.json` is the actual two-task check carried out for this delivery. Historical predictions for all 5,280 pairs are audited separately in the parent delivery. New GPU training was limited to these two winning-architecture checks.

The raw prefix for each case is a little-endian stream of timestamps (int64) and ten original VM metrics (float64). It ends at the original selection time. Reading A does not require the full raw trace, later evaluation segments or another project directory. The archived source states are inputs to Group A. This runner reproduces their target adaptation, not the upstream training that produced them. The Bitbrains traces originated from the [Grid Workloads Archive](https://atlarge-research.com/gwa-t-12/).

## Audit trail

`src/` contains original files copied from the MSA-DTI reproduction project. The training loop in `replay_gpu.py` matches `src/msa_dti/diagnostics.py::adapt` in its development screening mode. The reference-only PT-A57 comparison from the old screening experiment is excluded. Only C1_A0 through C1_A65 are used here. Source and destination file digests for copied modules and numerical inputs are documented in the bundle manifests.

An existing local copy of the historic project can recreate the packaged inputs, original Python modules, and post-run expected checks. Choose a fresh directory.

```powershell
python -I -B prepare_inputs.py --historical-project PATH_TO_MSA_DTI_PROJECT --dest PATH_TO_NEW_DIRECTORY
```

This command is optional. The normal GPU replay uses only the files already bundled here.
