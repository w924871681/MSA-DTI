# MSA-DTI final reproduction package

This package accompanies *Response-Guided Model Selection and Structure-Preserving Adaptation for Few-Shot Digital Twin Instantiation*. It uses the author-confirmed manuscript with the final Figure 6, 8 and 9 updates and the minimal CAS front-matter repair. Scientific definitions, thresholds and frozen experimental records are unchanged.

Repository: https://github.com/w924871681/MSA-DTI

**Recommended download:** [MSA-DTI_final_reproduction.zip](https://github.com/w924871681/MSA-DTI/releases/download/v1.1/MSA-DTI_final_reproduction.zip), on the existing [v1.1 release page](https://github.com/w924871681/MSA-DTI/releases/tag/v1.1). The release version remains **v1.1**; its contents are refreshed for the final reproduction package on 2026-12-01. No v1.2 or parallel final-release tag is introduced. A copy of the previous v1.1 assets and tag/commit metadata was saved before replacement. The full repository tree and release ZIP carry the same source/input content.

## Contents

| Path | Contents |
|---|---|
| `manuscript/latex/` | Main and supplementary LaTeX, compiled PDFs, final figures and tables; one authoritative manuscript |
| `paper_figures/` | Experimental figure builders, frozen plotting inputs, fonts/licenses and final reference PDFs |
| `src/plot_fig6_readability.py` | Final Figure 6 typography adapter with numerical-artist equality assertion |
| `code/` | Public reproduction entry, selection/adaptation code, source-training recipe, tests and checkpoints |
| `diagnostics/` | Frozen diagnostic inputs and deterministic checks |
| `evidence/` | Original recovered method sources, raw prediction panels, seals, checksums and prior audit logs, including unsuccessful attempts |
| `audit/` | This release's checks, actual execution records, immutable-input list and compilation evidence |
| `environment/` | Core and figure environment specifications |
| `SHA256SUMS` | Every shipped file except this manifest itself; generated outputs under `work/` are excluded |

## Environment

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

See `FINAL_REPRODUCTION_STATUS.md` for this release's actual results. Recomputing summaries from archived predictions or selections is **replay**, not full retraining. Source model training, full response-cache regeneration, every nested calibration search and full baseline retraining were not rerun for this release. The original R14/R28/R34 scripts and representative caches, final scoring inputs and previous evidence are included with explicit coverage limits.

The full raw-data-to-paper pipeline remains NOT RUN. The `code/native` tree includes historical helpers; names alone do not establish equivalence to the paper's five adapted baselines. Their authoritative recovered implementations and evidence coverage are documented in `evidence/BASELINE_COVERAGE_MATRIX.csv` and `evidence/FINAL_EVIDENCE_REPORT_ZH.md`. Historical evidence may contain original machine paths as provenance; those are not dependencies of the recommended public commands. Some optional historical audits require larger original archives and report missing inputs explicitly.

## External inputs and optional source training

The full Bitbrains fastStorage archive must be obtained from the [Grid Workloads Archive](https://atlarge-research.com/gwa-t-12/); expected SHA-256: `11313f528a0cbcbe57e63162f8ae5a41a9c7e7c1a79872e294ff3c5bbaa2e671`. Derived Azure series and physical prefix/tail files, frozen UFCG records and recovered seals are included. Provider citations and the original Azure/UFCG dataset locations are in the article bibliography. Preserve provider terms and attribution.

```sh
python code/train.py paper --bitbrains /path/to/fastStorage.zip
python code/train.py check-source --weights-dir code/data/checkpoints
python code/run_targets.py --dataset azure --weights-dir code/data/checkpoints --source-mode frozen --tasks 1 --device cpu --output-dir work/azure_example
```

`train.py paper` is the source recipe (66 architectures x two horizons, 50 epochs), not an end-to-end regeneration command. Do not use legacy `train.py all` as a substitute for reproducing the paper. Retrained source weights cannot be mixed with frozen RGMS response caches: the public target runner explicitly refuses `--source-mode retrained`. Azure physical prefix/tail separation is required by default. `--allow-azure-logical-fallback` is compatibility-only and gives logical, not physical, separation.

The full large R14/R28/R34 historical caches are not all embedded in this package. Their hashes and member indexes are retained under `evidence/evidence_indexes/`; selected executable fixtures and evidence are bundled. Local historical paths in those indexes are provenance, not public download links. No claim is made that every raw training cache is publicly downloadable.

## License

Code follows the included MIT `LICENSE`. Original data provider terms and font licenses continue to apply. The existing v1.1 release is updated in place at the author’s request. Other historical releases are retained; prior v1.1 materials are backed up locally.
