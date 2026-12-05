# Fixed-input source training and evaluation

This entry rebuilds source models, screening, responses, calibration, comparison methods, target adaptation, diagnostics and result tables from the package's fixed experimental inputs. Supplied final weights and predictions are not substituted for newly computed outputs. The scientific reference is the author-adopted baseline indexed by `PUBLIC_BASELINE_MANIFEST.json`.

This preparation did not run this route. Use the final current-baseline comparator to assess a new completed invocation, and preserve its complete receipts and outputs.

## Tested training environment

Linux x86_64, Python 3.12.3, NVIDIA V100S, PyTorch 2.5.1+cu121.
Use a new virtual environment. The numerical dependencies are pinned in
`code/requirements-retraining.txt`. The CUDA BLAS runtime is a separate,
essential pin: **12.4.5.8**. Pin and preload the runtime explicitly; matching
PyTorch versions and seeds alone does not establish identical numerical execution.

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
These method-specific backend/RNG paths are part of the fixed protocol. Native,
unfiltered baseline reporting retains its separate evaluation path.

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
the original portable entry's `frozen_cutoff_spec` mode. Re-clustering is outside this fixed-input training scope; the supplied
representative indices and weights remain unchanged.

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
run_code=0
.venv-retraining/bin/python -B code/retrain_paper.py \
  --bitbrains "$PWD/inputs/fastStorage.zip" \
  --cublas-dir "$PWD/.runtime-cublas124/nvidia/cublas/lib" \
  --gpus 0,1,2,3 || run_code=$?
case "$run_code" in
  0|2) ;;
  *) exit "$run_code" ;;
esac
.venv-retraining/bin/python -B release_current/compare_current.py \
  --mode run --candidate-dir "$PWD/work/full_retraining" \
  --output "$PWD/work/current_run_comparison.json"
```

Use `--list-stages` to inspect the ordered stages. Add `--resume` only when
resuming the same input/configuration/environment. Source files, package
manifest, input hash and runtime configuration are recorded in
`work/full_retraining/run_context.json`; changed contexts are rejected on resume.
Completed stages have receipts. Operational failures stop the pipeline.
Source-worker locks are released by
the operating system if a process exits. Do not mix newly trained source
models with the frozen response caches used by the replay entry.

The driver writes `work/full_retraining/workflow_summary.json` and per-stage
receipts. The Bash guard above accepts only the driver's documented completed-run
codes before invoking the current-baseline comparator; it does not declare either
code a numerical success. Missing, stale or contradictory receipts, incomplete
coverage and operational failures must be treated as errors. The comparator
validates completion, invocation identity and fixed-input bindings before comparing
against the adopted baseline. Preserve the actual process return values and reports.

`--stage` is a selected-stage operation, not a full-workflow receipt. `--resume`
continues the same sealed context and is not an independently started clean run.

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

The current comparator applies
`abs(candidate-reference) <= 1e-11 + 1e-6*abs(reference)` after validating the
run receipts. Non-finite scientific values and invalid missing values fail; only
declared infeasible or auxiliary-schema omissions are permitted. Its return codes
are 0 for agreement in the declared scope, 2 for numerical differences requiring
review, and 1 for failed prerequisites or an exception. These semantics apply to
the newly requested comparison, not to packaging approval.

An independently completed new invocation and a check of the adopted source
invocation have different meanings. Same-source consistency is not independent
reproduction. Keep every generated report unchanged; adoption is not a substitute
for checking the output of a new invocation.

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

`release_current/reproduce.py all --output-dir work/current_replay` is the
recommended replay of adopted current results and does not retrain. Its output
directory must not exist. `code/train.py paper` trains source models only; it is
not the full pipeline. Use the root README and FINAL_REPRODUCTION_GUIDE.md for the
current publication scope.

## Statistical fidelity

Aggregation, normalization denominators and task weights retain the original
definitions. Main paired intervals use 4,000 center bootstrap draws with seed
20261123. The direct-margin gate comparison keeps the original R44 procedure:
10,000 paired-center draws with seed 4319, resetting the RNG at each call. Its
current result remains 1.07% [0.35%, 3.35%]. The archived routing-control sensitivity
table uses its original 10,000 multinomial, platform-stratified draws with seed
62011. These three protocols are distinct. UFCG's reported 7.50% is the mean of
per-deployment relative MSE increases, not the ratio of pooled means. These metric,
normalization, CI and threshold definitions remain fixed.
The source invocation identity, code identities and required input hash are recorded in the public adopted-baseline manifest. A new invocation must retain its own complete execution receipts.

The adopted publication records live in `results/current/`. Replay supplies
these inputs through `release_current/render_current.py` without modifying them.
The schema-v2 runtime inventory is identical to `PUBLIC_BASELINE_MANIFEST.json`;
both identify the v1.2 publication, required coverage and unchanged scientific records.
