# MSA-DTI

Code and public reproduction materials for **Response-Guided Model Selection and Structure-Preserving Adaptation for Few-Shot Digital Twin Instantiation**.

**Current recommended release: [v1.2](https://github.com/w924871681/MSA-DTI/releases/tag/v1.2).** Use the release package or the [v1.2 source tree](https://github.com/w924871681/MSA-DTI/tree/v1.2) for the current manuscript and adopted experimental baseline. The commands below are run inside that extracted package, not an older checkout.

## Downloads

- [Complete public reproduction package](https://github.com/w924871681/MSA-DTI/releases/download/v1.2/MSA-DTI_Final_Reproduction_v1.2_CLEAN_PUBLIC.zip)
- [Exact 36-file LaTeX project](https://github.com/w924871681/MSA-DTI/releases/download/v1.2/MSA-DTI_LaTeX_v1.2_PENDING_teacher_review_20261205.zip)
- [Main article PDF](https://github.com/w924871681/MSA-DTI/releases/download/v1.2/MSA-DTI_main_v1.2.pdf)
- [Supplementary PDF](https://github.com/w924871681/MSA-DTI/releases/download/v1.2/MSA-DTI_supplementary_v1.2.pdf)
- [SHA-256 checksums](https://github.com/w924871681/MSA-DTI/releases/download/v1.2/MSA-DTI_v1.2_FINAL_DELIVERABLES_SHA256.txt)

## Reproduce the current results

Start with the [reproduction guide](https://github.com/w924871681/MSA-DTI/blob/v1.2/FINAL_REPRODUCTION_GUIDE.md) for environments, data acquisition, provider terms, directory layout and entry points.

From the extracted `MSA-DTI_final_reproduction` directory, with the plotting environment installed:

```sh
python -B code/verification/verify_release.py
python -B release_current/reproduce.py verify
python -B release_current/reproduce.py all --output-dir work/current_replay
```

The output directory must be new. The current replay regenerates seven experimental PDFs and sixteen table/text inputs from the adopted records. Release acceptance passed all 26 replay comparisons. Replay is distinct from independent training; this release preparation performed file verification and result replay, without new training or recalibration. Printed-number agreement does not imply PDF byte identity.

For the full fixed-input training, model selection, adaptation, evaluation and diagnostic workflow, follow [FULL_RETRAINING.md](https://github.com/w924871681/MSA-DTI/blob/v1.2/FULL_RETRAINING.md), including the pinned training runtime and required external Bitbrains archive. Preserve each new run's complete outputs and receipts and assess it with the supplied current-baseline comparator.

## Package contents

- `manuscript/latex/`: current article, supplement, sources and final figures; 36 files.
- `code/`, `environment/`: preprocessing, training, selection, adaptation, evaluation, verification and dependency specifications.
- `code/data/`, `evidence/recovered/`: required fixed input carriers and reference assets.
- `results/current/`: adopted scientific records and publication assets, identified by `PUBLIC_BASELINE_MANIFEST.json`.
- `release_current/`, `paper_figures/`, `src/`: current replay and experimental plotting sources.
- `artwork_source/fig1_to_fig4/`: Figure 1–4 Python, SVG and Draw.io sources; frozen final PDFs are in the manuscript.
- `diagnostics/`: diagnostic implementation and fixed records.
- `audit/FROZEN_INPUTS.json`, `SHA256SUMS`: input identities and package file checksums.

The [repository license](https://github.com/w924871681/MSA-DTI/blob/v1.2/LICENSE) does not replace third-party dataset or software terms. See the reproduction guide for data acquisition and acknowledgements. The LaTeX archive retains its author-supplied filename and exact bytes.

[v1.1](https://github.com/w924871681/MSA-DTI/releases/tag/v1.1) remains available unchanged.
