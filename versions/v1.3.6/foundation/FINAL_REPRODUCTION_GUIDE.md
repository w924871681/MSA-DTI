# MSA-DTI v1.2 reproduction guide

## Article and package

MSA-DTI studies selection and adaptation of prediction models under deployment resource constraints. This package supplies the current article, supplementary material, adopted result records, fixed experimental inputs and the code used to generate and check results.

The sole current manuscript is `manuscript/latex/`: all 36 supplied files, including `main.pdf`, `supplementary.pdf`, LaTeX sources, bibliography and final figures. The source archive SHA-256 is `d9cd29cce4235d1d0c613aa5e92679fa1f95263ba5ba53578c36714b47fe334c`.

| Directory | Contents |
|---|---|
| `code/` | Preprocessing, source training, selection, adaptation, comparison methods, evaluation and verification |
| `code/data/`, `code/protocol/`, `code/native/` | Fixed carriers, model/algorithm fixtures, task roles, seeds, sampling schedule and normalization definitions |
| `evidence/recovered/` | Protocol-resolved UFCG carriers, A55 screening inputs/predictions/checkpoints and small method-contract references |
| `results/current/` | Sealed adopted records, predictions/statistics, experimental figures and tables |
| `release_current/` | Recommended current-baseline integrity and experimental-figure replay entries |
| `paper_figures/`, `src/`, `code/plotting/` | Experimental plotting code, fonts and required reference inputs |
| `artwork_source/fig1_to_fig4/` | Current method-diagram Python, SVG and Draw.io sources |
| `diagnostics/` | Diagnostic implementation, protocols and frozen per-task data |
| `environment/` | Dependency specifications for core and plotting environments |
| `audit/FROZEN_INPUTS.json`, `SHA256SUMS` | Scoped frozen-input identities and all-file checksums |

## Environment

Use separate training and plotting environments. Fixed-input training is specified for Linux x86_64 / Python 3.12.3 / PyTorch 2.5.1+cu121, with the explicit cuBLAS runtime documented in `FULL_RETRAINING.md`. Follow that guide before launching source training. Environment files are retained unchanged.

For current-result replay, the recorded renderer versions are NumPy 2.2.6, pandas 3.0.3, Matplotlib 3.10.9 and PyMuPDF 1.26.7. A separate environment avoids changing the training stack:

```sh
python3.12 -m venv .venv-figures
.venv-figures/bin/python -m pip install numpy==2.2.6 pandas==3.0.3 matplotlib==3.10.9 PyMuPDF==1.26.7
```

The preserved `paper_figures/requirements.txt` and `environment/requirements-figures.txt` describe the compatibility renderer's own pins. PDF encoding and font geometry may vary between renderers. Use the current entry below for the adopted data, and check the returned report rather than assuming numerical or byte equality.

## Data acquisition and terms

The external source-training input is GWA-T-12 `fastStorage.zip`, SHA-256 `11313f528a0cbcbe57e63162f8ae5a41a9c7e7c1a79872e294ff3c5bbaa2e671`. Fetch it with the provided downloader after preparing the environment:

```sh
python -B code/download_bitbrains.py --output inputs/fastStorage.zip
```

The downloader validates the provider archive and refuses to replace a valid existing input. Follow the source dataset's terms, acknowledgement and CCGrid 2015 citation. Azure and UFCG frozen input carriers are included; their source-provider terms and citations continue to apply. `LICENSE` applies to this repository's licensed material, not automatically to third-party datasets or vendored software.

Fixed representative indices, sample weights, split/role boundaries, seeds and normalization constants are part of the experimental inputs. Source training reconstructs their data from these definitions. Re-clustering or new provider-level data collection is not part of this fixed-input route.

## Full experimental workflow

Follow `FULL_RETRAINING.md` from a clean extraction, with the external Bitbrains input and pinned runtime installed. The primary entry is `code/retrain_paper.py`. It runs source training, screening, response generation, calibration, baseline methods, adaptation, evaluation, diagnostics, cost measurements, aggregation and plotting. New outputs go to `work/training/` and `work/full_retraining/`; keep both complete trees and their command/environment receipts.

After the complete workflow, use `release_current/compare_current.py --mode run` as documented in the guide to compare the new invocation with the adopted baseline. Resuming an existing invocation and checking its own records are not independent runs. Release preparation verifies file identities and regenerates figures/tables from saved results; it does not execute source training or model evaluation and does not certify a new independent run.

## Experimental figures and tables

From the extracted package root, with the plotting environment active:

```sh
python -B release_current/reproduce.py verify
python -B release_current/reproduce.py all --output-dir work/current_replay
```

The output directory must be new. This entry reconstructs Figure 5–10 and supplementary experimental Figure S3, plus 16 table/text inputs, from adopted records without fitting models or copying reference PDFs. Outputs remain separate from the frozen inputs. Inspect the comparison report in `work/current_replay/audit/current_replay_comparison.json`. Replay is not source training.

`paper_figures/render_figures.py`, `paper_figures/verify_figures.py` and `code/reproduce.py` are preserved compatibility tools, with their required fixtures. Their own reference inputs and checks are separate from the current manuscript route; they are not the recommended current-paper acceptance command. In particular, the old article-mapping checker has a fixed page-count contract. Do not replace the current paper to satisfy it.

## Figure 1–4 method diagrams

Final Figure 1–4 PDFs are in `manuscript/latex/figures/`. Their two Python generators, four SVGs and four Draw.io sources are in `artwork_source/fig1_to_fig4/`. These describe the method rather than measured experimental outputs. The current frozen PDFs are authoritative. Source presence, source hashes and syntax/XML integrity were checked during package preparation; no new method-diagram export or byte-identical regeneration is claimed.

The supplementary bank artwork remains supplied in the manuscript. Its source is not silently replaced by another figure generator.

## Diagnostics and integrity

`diagnostics/reproduce.py` re-aggregates the included diagnostic records, and `code/screening.py` verifies the sealed A55 screening inputs and prediction panels. These entries use fixed data; new result files should be directed to an isolated output path. `code/verification/verify_results.py` additionally contains live adaptation checks; those are not a file-integrity-only operation.

```sh
python -B code/verification/verify_release.py
python -B release_current/reproduce.py verify
```

The first command checks the frozen input inventory and all package checksums. The second validates the schema-v2 adopted baseline: 94 result/publication records, required coverage, plotting-source hashes, the provider input identity and all 36 manuscript files. `PUBLIC_BASELINE_MANIFEST.json` and `results/current/BASELINE_MANIFEST.json` are identical v1.2 inventories. These checks validate the supplied records, not the outcome of a new training invocation. A manifest mismatch, missing member or changed scientific file is an error.

This package contains one current manuscript. Files that remain duplicated at fixed locations are required by existing readers or immutable seals. No scientific file, result, threshold or manuscript content has been rewritten to reduce package size.
