# MSA-DTI v1.4.0

Response-Guided Model Selection and Structure-Preserving Adaptation for Few-Shot Digital Twin Instantiation

[Article, 16 pages](manuscript/latex/main.pdf) · [Supplement, 12 pages](manuscript/latex/supplementary.pdf) · [LaTeX](manuscript/latex/) · [Release](https://github.com/w924871681/MSA-DTI/releases/tag/v1.4.0)

MSA-DTI selects models from a fixed bank under limits on inference operations and trainable parameters. It adapts a selected model within its original architecture. CPU utilization forecasting on Bitbrains, Azure and UFCG tests the framework.

## Downloads

The final v1.4.0 manuscript files below supersede the original PDFs and source archive attached to the immutable GitHub release. The release notes link to a fixed commit for these downloads. The model code, experimental records and verification scripts are unchanged.

- [main.pdf](https://raw.githubusercontent.com/w924871681/MSA-DTI/main/manuscript/latex/main.pdf)
- [supplementary.pdf](https://raw.githubusercontent.com/w924871681/MSA-DTI/main/manuscript/latex/supplementary.pdf)
- [MSA-DTI_v1.4.0_CN_submission_LaTeX.zip](https://raw.githubusercontent.com/w924871681/MSA-DTI/main/manuscript/MSA-DTI_v1.4.0_CN_submission_LaTeX.zip)
- [MSA-DTI_Reproduction_v1.4.0.zip](https://raw.githubusercontent.com/w924871681/MSA-DTI/main/manuscript/MSA-DTI_Reproduction_v1.4.0.zip)
- [MSA-DTI_S5_paired_replay_v1.4.0.zip](https://raw.githubusercontent.com/w924871681/MSA-DTI/main/manuscript/MSA-DTI_S5_paired_replay_v1.4.0.zip)
- [MSA-DTI_v1.4.0_SHA256SUMS.txt](https://raw.githubusercontent.com/w924871681/MSA-DTI/main/manuscript/MSA-DTI_v1.4.0_SHA256SUMS.txt)

The submission ZIP contains only LaTeX sources, template files, tables and figures. The reproduction ZIP contains both PDFs, code, source files, the adopted records, verification scripts and the paired replay. The S5 ZIP contains the same paired replay in a smaller download. Verify downloads with the SHA-256 manifest.

## Reproduction

Extract the reproduction ZIP into a short path or use [versions/v1.4.0](versions/v1.4.0/). Run these commands there, with assertions enabled. Use Python 3.13.5 for the article replay. The last command requires pdfLaTeX.

~~~sh
python -B audit.py check
python -m pip install -r requirements-replay.txt
python -B audit.py replay
python -B audit.py papers
~~~

The replay rebuilds statistics from recorded decisions, errors and times. Regenerated figures and tables are used only for the local build. The archived PDFs use the approved artwork. For the Section S5 comparison run the following command in the same directory or from the extracted S5 ZIP. The separate replay environment uses Python 3.12 with NumPy 2.2.6.

~~~sh
python -B paired_replay/replay.py
~~~

The [reproduction guide](versions/v1.4.0/README.md) covers the CPU environment and method checks. The [readout protocol](versions/v1.4.0/MENU.md) describes the 2,537 configurations per output, three test fixtures and [504 paired fits](versions/v1.4.0/verification/compact/comparison.json). The [experiment index](versions/v1.4.0/EXPERIMENTS.md) links tables and figures to their records. See [verification scope](versions/v1.4.0/VERIFICATION.md) for the separate CPU evaluation. Fresh Bitbrains evaluation requires the [provider archive](DATA_AVAILABILITY.md).

The current implementation and inputs are under [versions/v1.4.0](versions/v1.4.0/). Other research directories and earlier releases preserve historical work.

## Supplementary tables in v1.4.0

| Table | Subject |
|---|---|
| Table S1 | Task windows and decision times |
| Table S2 | Retained source checkpoints and screening wins |
| Table S3 | One-step historical calibration settings |
| Table S4 | Bitbrains E across three budgets |
| Table S5 | Azure across three budgets |
| Table S6 | Selection and adaptation on Bitbrains E and Azure |
| Table S7 | Azure ablation |
| Table S8 | Historical pool size |
| Table S9 | Individual deployment limits |
| Table S10 | Routing fidelity and channel selection controls |
| Table S11 | Selection and adaptation on UFCG |

Section S5 compares the two selection paths. Its paired replay covers 720 deployments. The reduced enumeration check in Section S3 covers 504 distinct fits across 864 deployments. Section S7 describes the original measurements reported in Table 3 of the article.
