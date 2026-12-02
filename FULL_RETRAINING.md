# From-scratch training and evaluation

This entry rebuilds the current paper's source models, screening, responses,
calibration, baselines, target adaptation, diagnostics, and result tables.
It uses the fixed task definitions and frozen evaluation inputs supplied with
the package. It does not initialize training from the supplied final model
weights or use archived predictions as newly computed results.

The execution status and observed discrepancies belong in
`FINAL_REPRODUCTION_STATUS.md`; the existence of this script is not itself a
claim that a run passed. Historical research variants absent from the current
article are not part of the paper pipeline.

## Tested training environment

Linux x86_64, Python 3.12.3, NVIDIA V100S, PyTorch 2.5.1+cu121.
Use a new virtual environment. The numerical dependencies are pinned in
`code/requirements-retraining.txt`. The CUDA BLAS runtime is a separate,
essential pin: **12.4.5.8**. PyTorch's default cuBLAS 12.1.3.1 produced different
weights for some MLPs despite identical PyTorch versions and seeds.

```sh
python3.12 -m venv .venv-retraining
.venv-retraining/bin/python -m pip install torch==2.5.1+cu121 --index-url https://download.pytorch.org/whl/cu121
.venv-retraining/bin/python -m pip install -r code/requirements-retraining.txt
.venv-retraining/bin/python -m pip install --no-deps --target .runtime-cublas124 nvidia-cublas-cu12==12.4.5.8
```

On a minimal Linux image without `ensurepip`, create the environment with
`python3.12 -m venv --without-pip .venv-retraining`, download
`https://bootstrap.pypa.io/get-pip.py`, and run it with
`.venv-retraining/bin/python get-pip.py` before the installation commands above.
Record the downloaded bootstrap file's SHA-256 along with the environment.

The tested official Linux wheel SHA-256 is
`2fc8da60df463fdefa81e323eef2e36489e1c94335b5358bcb38360adf75ac9b`.
The entry verifies both shared-library hashes and preloads them for every
child process. Installing the wheel without preloading it is insufficient.
All numerical checks must report the actual loaded runtime, not only
`pip freeze`. Other hardware/software combinations can differ numerically;
compare outputs rather than assuming bitwise equality.

Backend and RNG progression follow each original method. In particular, the
decoded T-NAS/H-Meta-NAS target models use the original R06 adaptation body:
construct the model with the task seed, then run 50 SGD updates with the
deterministic default cuDNN backend, without another seed reset. Substituting
the main method's native-GRU adapter changes dropout trajectories. The original
numerical sources and their hashes are supplied under
`evidence/recovered/NAS_original_training/` and documented in
`code/full_retraining/nas_target_contract_provenance.json`.

The original LEAD runner reused earlier target states where present and used
that same R06 adaptation body for cache misses. The execution provenance for
those 24 newly fitted states (19 target cases) is recorded in
`code/protocol/lead_target_execution.json`. The new pipeline trains these states
anew from its own source models; it never loads their archived target weights.
The remaining filtered LEAD states use the freshly regenerated U50 responses.
This preserves the recorded historical execution instead of silently replacing
its two backend/RNG paths with one. Native, unfiltered baseline reporting retains
its original separate evaluation path.

The main R63/R117 causal-load inputs also retain their original precision:
compute the four means from carried raw CPU values, divide by 100, export
float32, then promote to float64 for head fitting. Computing means from
already-rounded network windows is different. The adapter rebuilds these
values from the current run's carriers; it does not load historical mean
caches. See `evidence/recovered/R63_original_inputs/` and
`code/full_retraining/causal_input_contract_provenance.json`. UFCG/R119 and
the supplementary closure keep their own original window-based adapter.
The R118 timing adapter uses the same original R63 precision contract, as
shown by its unchanged original source in `evidence/recovered/R118_original_timing/`.
Timing verifies that its final fitted state equals this run's main fitted state.

Historical-center sensitivity retains the original lexicographic file-name
order before the seeded subset draws, as well as the original seed 20261124.
Using the same seed on the task-schedule order selects different center subsets.
The unchanged original script is provided under
`evidence/recovered/sensitivity_original/` for this ordering check.

## Required inputs

Obtain `fastStorage.zip` from the Grid Workloads Archive (GWA-T-12), with SHA-256
`11313f528a0cbcbe57e63162f8ae5a41a9c7e7c1a79872e294ff3c5bbaa2e671`.
The package provides the frozen Azure and UFCG input carriers, role boundaries,
normalization constants, task schedules and seeds. Provider terms and citations
still apply. The process does not require any original private work directory.

Representative-window indices and sample weights are also fixed experimental
inputs, recorded in `code/protocol/representative_inputs.json` with the original
artifact hashes. The entry reconstructs their window data from the input
prefixes and verifies the published input hashes; source-model predictions,
response features, fitted calibration values and final predictions are computed
anew. It does not copy those quantities from reference results. This follows
the original portable entry's `frozen_cutoff_spec` mode. Running MiniBatchKMeans
again under a different numerical stack can change these frozen sampling inputs;
even the original recorded package versions did not reproduce every assignment
across Windows and Linux in the diagnostic check. Re-clustering is therefore
not counted as a newly reproduced step of this fixed-input training run.

The separate reduced-validation-window diagnostic retains its original live
clustering procedure on the last 50/100/300 windows, with scikit-learn 1.6.1 as
recorded for that diagnostic's original Linux run. Its full-window endpoint uses
the fixed representative inputs described above. These are distinct protocols.

Fetch and verify the provider download with:

```sh
.venv-retraining/bin/python -B code/download_bitbrains.py --output inputs/fastStorage.zip
```

The script uses the archive linked from the [provider's dataset page](https://atlarge-research.com/gwa-t-12/)
and never replaces an existing input. It verifies byte ranges, retries truncated
connections and checks the complete SHA-256 before committing the file. If it
stops after repeated connection failures, rerun with `--resume-from` pointing to
the printed `.partial` path; that partial is copied rather than modified.
Keep the provider's requested
acknowledgement and the CCGrid 2015 dataset citation.

## Recommended command

Run from a clean extraction of the package, with no existing generated `work/`
outputs. Four GPUs improve throughput; one GPU is also accepted. Source and
baseline stages retain their four deterministic shards, run sequentially when
necessary. Responses use two independent workers per GPU by default to overlap
CPU work; `--response-workers-per-gpu 1` reduces memory pressure. Task seeds and
computations are independent of worker assignment.

```sh
.venv-retraining/bin/python -B code/retrain_paper.py \
  --bitbrains /absolute/path/fastStorage.zip \
  --cublas-dir "$PWD/.runtime-cublas124/nvidia/cublas/lib" \
  --gpus 0,1,2,3
```

Use `--list-stages` to inspect the ordered stages. Add `--resume` only when
resuming the same input/configuration/environment. Source files, package
manifest, input hash and runtime configuration are recorded in
`work/full_retraining/run_context.json`; changed contexts are rejected on resume.
Completed stages have receipts. Operational failures stop the pipeline.
Source-worker locks are released by
the operating system if a process exits. Do not mix newly trained source
models with the frozen response caches used by the replay entry.

Strict numerical differences do not prevent the remaining figures and audit
from being generated. Only exit code 2 accompanied by a fresh, consistent
report from `compare_published`, `review_publication` or `audit_complete` is
treated as a completed check requiring review. Missing/stale/malformed reports,
contradictory statuses, incomplete coverage and other process failures remain
fatal. No comparison tolerance is relaxed.

The command exits **0** when every stage/check passes, **2** when all stages
finish but numerical or publication-review differences remain, and **1** for
an operational stage failure. Argument/setup errors also remain nonzero;
read the report, not the exit code alone. `work/full_retraining/workflow_summary.json`
separately records execution completion, strict numerical comparison and
publication review. An exit-2 completed run is not a claim of exact numerical
reproduction or unchanged scientific conclusions. `--stage` writes a separate
`selected_stage_summary.json` and never claims a complete workflow. A resumed
run remains explicitly marked as resumed; it is not clean-run acceptance.

The standard-library orchestration regression checks can be run independently:

```sh
.venv-retraining/bin/python -B code/tests/test_retraining_workflow.py
```

New files are written under `work/training/original/results/` and
`work/full_retraining/`. The latter contains per-stage command logs and exit
codes, selected-model seals, fitted weights, predictions, metrics, diagnostic
results and `publication_data/`. Target model choices are sealed before
future labels are read. C/D historical outcomes retain their documented
development/calibration roles.

Keep the complete extracted package, both generated `work/` trees, the external
Bitbrains archive, and the actual runtime inventory. Preserve failed-attempt
logs as well as successful outputs. A few final PDFs or selected checkpoints
are not a complete execution record. For temporary VM storage, return files
to durable storage throughout the run; after all writers stop, reconcile a
complete SHA-256 inventory and verify the archive before deleting any copy.
`complete_run_audit.json` verifies experiment coverage but does not by itself
prove that a separate backup or upload is complete.

The accompanying fresh-run evidence ZIPs are separate from the clean runnable
package and its historical reference results. Download every part listed in
`MSA-DTI_FRESH_RUN_EVIDENCE_INDEX.json` into the same directory, then verify the
archive hashes and every archived file with the standard-library-only command:

```sh
python3.12 -B code/verify_fresh_run_evidence.py --index /downloads/MSA-DTI_FRESH_RUN_EVIDENCE_INDEX.json
```

After verification, extract all parts into the same new evidence directory.
They are independent ZIPs, not byte-split chunks. Their manifests have unique
names. Do not extract their completed `work/` trees over a clean training run.

After producing new predictions and summaries, `compare_published` compares
them with the archived reference results (relative tolerance 1e-6, absolute
tolerance 1e-11). It verifies the expected current-paper task coverage and
stops on differences. Reference outcomes are used for post-computation checks,
never as training targets or replacements for new outputs. Timing values are
reported as new hardware measurements and are not forced to match old times.

If this comparison exits with differences, keep its report and inspect the
specific records. Do not change the tolerance or copy reference weights into
the new results. To inspect figures and coverage after a failed comparison,
the same entry supports explicit individual stages with `--resume --stage
figures`, then `--resume --stage review_publication`, and finally `--resume
--stage audit_complete` (retain the input/runtime/GPU arguments shown above).
This does not turn the comparison into a pass. The coverage audit records
`COVERAGE_COMPLETE_NUMERICAL_DIFFERENCES_REMAIN` and exits nonzero when strict
numerical differences remain. The separate display review checks printed
numbers, method order and interval signs; it cannot substitute for full-precision
equality or independent scientific validation.

## Scope

- 66 architectures at each of two horizons: 132 source models, 50 epochs and
  2,000 updates per model using the original center/sample order.
- A-stage comparator selection and B-stage evidence counts; a disagreement
  with A55 or the 19-model bank stops the downstream historical protocol.
- Newly computed real adaptation and kernel responses for C, D, Bitbrains E,
  Azure and UFCG; nested leave-one-center-out calibration is fitted anew.
- PT-FT C-group architecture selection, H-Meta-NAS, T-NAS, Reuse-Aware, PAVE,
  full-NTK LEAD, validation baselines, the proposed selector/adaptation and
  target-only controls.
- All main task/budget settings, routing controls, history-size/single-limit
  sensitivity, validation-window, matched-learning-rate, full-prefix and
  recent-support diagnostics.
- R118-style deployment cost measurements on the current machine. Wall-clock
  timings are hardware measurements, not deterministic scientific constants.

The old `code/reproduce.py` entry remains a frozen-artifact replay/verification
path. `code/train.py paper` trains source models only. Neither substitutes for
the complete `code/retrain_paper.py` pipeline.

## Statistical fidelity

Aggregation, normalization denominators and task weights retain the original
definitions. Main paired intervals use 4,000 center bootstrap draws with seed
20261123. The archived routing-control sensitivity table uses its original
10,000 multinomial, platform-stratified draws with seed 62011. These protocols
are kept distinct rather than replacing one with the other. No metric is
adjusted to match a published value.
