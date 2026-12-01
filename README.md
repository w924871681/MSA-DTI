# MSA-DTI final reproduction package

This package accompanies *Response-Guided Model Selection and Structure-Preserving Adaptation for Few-Shot Digital Twin Instantiation*. It uses the author-confirmed manuscript with the final Figure 6, 8 and 9 updates and the minimal CAS front-matter repair. Scientific definitions, thresholds and frozen experimental records are unchanged.

Repository: https://github.com/w924871681/MSA-DTI

**Recommended download:** [MSA-DTI_final_reproduction.zip](https://github.com/w924871681/MSA-DTI/releases/download/v1.1/MSA-DTI_final_reproduction.zip), on the existing [v1.1 release page](https://github.com/w924871681/MSA-DTI/releases/tag/v1.1). The release version remains **v1.1**; its contents are refreshed for the final reproduction package and recorded fresh-training verification. No v1.2 or parallel final-release tag is introduced. A copy of the previous v1.1 assets and tag/commit metadata was saved before replacement. The full repository tree and release ZIP carry the same source/input content.

For the generated run outputs, also download [MSA-DTI_FRESH_RUN_EVIDENCE_INDEX.json](https://github.com/w924871681/MSA-DTI/releases/download/v1.1/MSA-DTI_FRESH_RUN_EVIDENCE_INDEX.json) and every evidence ZIP part it lists. These are independently verifiable output archives, separate from the clean runnable package. Read `FINAL_REPRODUCTION_STATUS.md` for computational coverage, strict numerical differences, publication-display checks and steps not rerun. File integrity is not a claim of numerical equivalence.

## Contents

| Path | Contents |
|---|---|
| `manuscript/latex/` | Main and supplementary LaTeX, compiled PDFs, final figures and tables; one authoritative manuscript |
| `paper_figures/` | Experimental figure builders, frozen plotting inputs, fonts/licenses and final reference PDFs |
| `src/plot_fig6_readability.py` | Final Figure 6 typography adapter with numerical-artist equality assertion |
| `code/` | Full current-paper training/evaluation entry, separate frozen replay entry, selection/adaptation code, tests and reference checkpoints |
| `FULL_RETRAINING.md` | Pinned GPU runtime, provider download, fixed input roles, complete training command and preservation requirements |
| `diagnostics/` | Frozen diagnostic inputs and deterministic checks |
| `evidence/` | Original recovered method sources, raw prediction panels, seals, checksums and prior audit logs, including unsuccessful attempts |
| `audit/` | This release's checks, actual execution records, immutable-input list and compilation evidence |
| `environment/` | Core and figure environment specifications |
| `SHA256SUMS` | Every shipped file except this manifest itself; generated outputs under `work/` are excluded |

## Environment

For fresh training and evaluation, follow [FULL_RETRAINING.md](FULL_RETRAINING.md), including the isolated Linux Python 3.12.3 / PyTorch 2.5.1+cu121 environment and the separately verified cuBLAS 12.4.5.8 runtime. The current verification uses four shared V100S GPUs; no exclusive-GPU timing equivalence is implied. The run's final status, discrepancies and evidence must be read in `FINAL_REPRODUCTION_STATUS.md`.

The following environment and commands describe the earlier frozen-artifact release checks; they are a separate execution scope:

Python 3.12 is recommended for the core environment. The actual release checks use Linux CPU with PyTorch 2.5.1+cu121 (CUDA disabled for these checks). A separate plotting environment uses Matplotlib 3.10.8, NumPy 2.3.5, pandas 2.2.3 and PyMuPDF 1.26.6. Local final plotting used Python 3.13.5. Details and exact commands are in `FINAL_REPRODUCTION_STATUS.md` and `audit/`.

```sh
python -m venv .venv-core
# Activate .venv-core using your shell, then:
python -m pip install -r environment/requirements-core.txt
python -m venv .venv-figures
# Install using the second environment's python:
/path/to/figure-python -m pip install -r environment/requirements-figures.txt
```

Use your installed PyTorch CPU/CUDA wheel appropriate for the machine. These environment files describe the tested versions; a completely new offline-machine installation was not tested. The plotting environment was installed afresh on the VM; its existing core numerical/PyTorch libraries were reused. On systems lacking ensurepip, an existing pip can install into a venv created with `--without-pip` using `python -m pip --python /path/to/venv/python install ...`; the exact successful setup is logged in `audit/public_run/environment_repair.log`. No private project directories are required by the recommended entry points.

## Recommended public entry points

Run from the extracted package root. Outputs go to `work/`, never to frozen inputs.

### Fresh training and evaluation

After installing the pinned environment and runtime described in `FULL_RETRAINING.md`:

```sh
.venv-retraining/bin/python -B code/download_bitbrains.py --output inputs/fastStorage.zip
.venv-retraining/bin/python -B code/retrain_paper.py \
  --bitbrains "$PWD/inputs/fastStorage.zip" \
  --cublas-dir "$PWD/.runtime-cublas124/nvidia/cublas/lib" \
  --gpus 0,1,2,3
```

This entry recomputes source and current-paper baseline training, screening, responses, nested calibration, target decisions/adaptation, future predictions, diagnostics and summaries. It retains the original task schedules, normalization, representative indices/weights, Azure/UFCG carriers, seeds and statistical definitions as fixed inputs. It does not initialize training with the supplied final weights or substitute archived predictions for new results. Re-clustering and provider-level Azure/UFCG ingestion are outside this fixed-input run. Numerical differences stop the published-result comparison and are retained for review.

Use `--list-stages` to inspect the plan. `--resume` is for the same inputs, code and numerical environment, never for mixing results across changed settings. Preserve both generated `work/` trees and the runtime/command records; see `FULL_RETRAINING.md` for the complete preservation requirements.

### Frozen replay and bounded live checks

```sh
python code/verification/verify_release.py
python code/reproduce.py all --strict-verification --verification-device cpu --figure-python /path/to/figure-python --verification-json work/verification_tiers.json
python code/validate_public.py --figure-python /path/to/figure-python --azure-tasks 1
```

`reproduce.py all` checks frozen results, recomputes 720 cached-response selection decisions, executes three live SPA fixtures, verifies diagnostic summaries, replays all A55 screening panels, rebuilds Figures 5-10 and table data, and checks the final manuscript mapping. `validate_public.py` additionally runs boundary/access/reference tests, checks 38 checkpoints and 120 Azure splits, and executes an explicitly bounded Azure target-instantiation example. The live fixtures and target example start from frozen source weights and cached RGMS responses; neither is source retraining.

For a quick numerical run without rendering, use `python code/reproduce.py verify --strict-verification --verification-device cpu`. Without strict mode, missing PyTorch can yield an explicit partial status. The recommended strict command does not silently accept that skip.

### A55 screening helper

```sh
python code/screening.py --output work/screening
python code/tests/test_screening_reference.py
```

The public helper resolves the comparator from the sealed `A_fresh/outputs/stage_a_reference.json`, verifies its hash against the original run signature, and verifies both source-checkpoint hashes. This matches the historical execution engine and resolves A55. The archived B protocol contains a stale static A22 entry; its bytes are preserved for provenance and **are not used to choose the public comparator**. A missing/tampered A-stage seal is an error, not a fallback. The aggregation, threshold of 2, all 80 panels/3,728 rows, and 19-member retained bank are unchanged. Generated JSON must equal both frozen bank JSONs field for field. The archived `evidence/.../B_engine/selection/screen.py` is historical evidence with the known faulty static entry, not a recommended command.

### Figure generation

```sh
/path/to/figure-python paper_figures/render_figures.py work/figures
/path/to/figure-python paper_figures/verify_figures.py work/figures
```

The unified builder renders Figures 5-10 and then applies the Figure 6 typography adapter. Figure 8 uses the author-confirmed target rendering (its 3D surface is a 600-dpi raster layer; other elements are vector); do not describe all supplied PDFs as pure vector. Figure 9 labels are ordered Standard FT, Backbone state selection, Output calibration, Full adaptation. Frozen internal keys such as `EarlyAdapt` and `early_state_selection_normalized_risk` are preserved as schema identifiers and mapped to the final display terminology.

The full training pipeline separately generates experimental figures from its newly computed `work/full_retraining/publication_data/`, under `work/full_retraining/figures/`. It does not overwrite the archived paper values or reference artwork. A generated figure is not evidence that the numerical comparison passed; consult the corresponding comparison and coverage receipts.

Original editable drawing tools for Figures 1-4 and S1 are not part of this recovered release. Their final PDFs are supplied as fixed artwork; no unlocated drawio source is claimed. Figure S2 and the archived latency evidence are supplied. `paper_figures/verify_inputs.py` independently checks derived plot inputs against the frozen records. Numerical equivalence does not require byte-identical PDF metadata across platforms.

### LaTeX

```sh
cd manuscript/latex
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape main.tex
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape supplementary.tex
pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape supplementary.tex
```

Repeat if the log requests another cross-reference pass. The shipped PDFs were built with MiKTeX/pdfLaTeX. The minimal CAS keyword-overlay and first-page note patches remain local to the manuscript; author names, affiliations and email content are unchanged.

## Rerun versus replay

See `FINAL_REPRODUCTION_STATUS.md` for actual completed stages, numerical comparisons, failures and limits. Recomputing summaries from archived predictions or selections is **replay**, not full retraining. The earlier release audit and R14/R28/R34 evidence remain historical records; their statuses must not be presented as results of the new training run. The presence of a complete training entry alone does not establish a successful completed run.

The `code/native` tree includes historical helpers; names alone do not establish equivalence to current-paper baselines. `code/full_retraining/` ports the recovered authoritative implementations and records their provenance. Historical evidence may contain original machine paths as provenance; those are not dependencies of the recommended public commands. Some optional historical audits require larger original archives and report missing inputs explicitly. Historical research variants absent from the current paper are not part of the new pipeline.

## External inputs and optional source training

The full Bitbrains fastStorage archive must be obtained from the [Grid Workloads Archive](https://atlarge-research.com/gwa-t-12/); expected SHA-256: `11313f528a0cbcbe57e63162f8ae5a41a9c7e7c1a79872e294ff3c5bbaa2e671`. Derived Azure series and physical prefix/tail files, frozen UFCG records and recovered seals are included. Provider citations and the original Azure/UFCG dataset locations are in the article bibliography. Preserve provider terms and attribution.

```sh
python code/train.py paper --bitbrains /path/to/fastStorage.zip
python code/train.py check-source --weights-dir code/data/checkpoints
python code/run_targets.py --dataset azure --weights-dir code/data/checkpoints --source-mode frozen --tasks 1 --device cpu --output-dir work/azure_example
```

`train.py paper` is the source recipe (66 architectures x two horizons, 50 epochs), not an end-to-end regeneration command. Do not use legacy `train.py all` as a substitute for reproducing the paper. Retrained source weights cannot be mixed with frozen RGMS response caches: the public target runner explicitly refuses `--source-mode retrained`. Azure physical prefix/tail separation is required by default. `--allow-azure-logical-fallback` is compatibility-only and gives logical, not physical, separation.

The full large R14/R28/R34 historical caches are not all embedded in this package. Their hashes and member indexes are retained under `evidence/evidence_indexes/`; selected executable fixtures and evidence are bundled. Local historical paths in those indexes are provenance, not public download links. This historical limit is separate from the fresh-run evidence assets, which retain the complete current generated work trees and their emitted checkpoints, predictions, configurations, logs and audit receipts. No claim is made that every historical training cache or every unrecorded internal optimizer state is supplied.

## License

Code follows the included MIT `LICENSE`. Original data provider terms and font licenses continue to apply. The existing v1.1 release is updated in place at the author’s request. Other historical releases are retained; prior v1.1 materials are backed up locally.
