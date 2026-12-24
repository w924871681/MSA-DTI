# MSA-DTI v1.4.2

Response-Guided Selection and Structure-Preserving Adaptation for Few-Shot Digital Twin Instantiation

[Article, 19 pages](manuscript/latex/main.pdf) · [Supplement, 12 pages](manuscript/latex/supplementary.pdf) · [LaTeX](manuscript/latex/) · [Latest Release (v1.4.2)](https://github.com/w924871681/MSA-DTI/releases/tag/v1.4.2) · [Immutable v1.4.1 Base](https://github.com/w924871681/MSA-DTI/releases/tag/v1.4.1)

MSA-DTI selects pre-trained models from a fixed bank under hard limits on inference operations and trainable parameters, then adapts the selected model within its original architecture through multi-scale output calibration and optional single-channel routing. Across Bitbrains, Azure, and UFCG OpenStack, **1,224 deployments** (864 single-metric CPU + 360 multi-metric CPU/NetRx/NetTx) and **576 paired single-thread CPU timing runs** (288 single-metric + 288 multi-metric) evaluate the framework.

## Downloads (v1.4.2 Latest + Immutable v1.4.1 Base)

- [MSA-DTI_main_v1.4.2.pdf](https://github.com/w924871681/MSA-DTI/releases/download/v1.4.2/MSA-DTI_main_v1.4.2.pdf) (finalized 19-page article)
- [MSA-DTI_supplementary_v1.4.2.pdf](https://github.com/w924871681/MSA-DTI/releases/download/v1.4.2/MSA-DTI_supplementary_v1.4.2.pdf) (finalized 12-page supplement, Sections S1–S9, Tables S1–S13)
- [MSA-DTI_v1.4.2_CN_submission_LaTeX.zip](https://github.com/w924871681/MSA-DTI/releases/download/v1.4.2/MSA-DTI_v1.4.2_CN_submission_LaTeX.zip) (36-file complete LaTeX sources, tables, and vector figures)
- [MSA-DTI_S8_multimetric_v1.4.2.zip](https://github.com/w924871681/MSA-DTI/releases/download/v1.4.2/MSA-DTI_S8_multimetric_v1.4.2.zip) (4.17 MB lean multi-metric package: portable scripts, 40 checkpoints for $H \in \{3, 12\}$, raw 360-deployment & 288-timing JSON records, and one-command verifier)
- [MSA-DTI_S5_paired_replay_v1.4.1.zip](https://github.com/w924871681/MSA-DTI/releases/download/v1.4.2/MSA-DTI_S5_paired_replay_v1.4.1.zip) (13 KB Section S5 paired replay)
- [MSA-DTI_v1.4.2_SHA256SUMS.txt](https://github.com/w924871681/MSA-DTI/releases/download/v1.4.2/MSA-DTI_v1.4.2_SHA256SUMS.txt) (SHA-256 verification manifest)
- [MSA-DTI_Reproduction_v1.4.1.zip](https://github.com/w924871681/MSA-DTI/releases/download/v1.4.1/MSA-DTI_Reproduction_v1.4.1.zip) (100.9 MB single-metric CPU reproduction archive, preserved unchanged in the immutable `v1.4.1` release)

Because GitHub Immutable Releases is enabled on this repository, `v1.4.1` remains permanently locked as the single-metric archival snapshot (`864` CPU deployments), while `v1.4.2` adds the finalized 19-page/12-page manuscript, complete LaTeX sources, and the lean multi-metric companion package (`Section 5.6` & `Section S8`, `360` multi-metric deployments + `288` paired timing runs). Verify every download against `MSA-DTI_v1.4.2_SHA256SUMS.txt`.

## Reproduction

### 1. Multi-Metric Extension (Section 5.6, Table 6, Figure 10, Section S8, Tables S11–S12)

Extract `MSA-DTI_S8_multimetric_v1.4.2.zip` or use [versions/v1.4.2/multimetric_s8](versions/v1.4.2/multimetric_s8/). Requires only Python 3.12+ and NumPy (plus Matplotlib to regenerate Figure 10):

~~~sh
python -m pip install -r requirements.txt
python -B verify_multimetric.py
python -B scripts/gen_supp_multimetric_tables.py
python -B scripts/plot_fig_multimetric.py
~~~

`verify_multimetric.py` checks all 54 file hashes (including all 40 multi-metric checkpoints for $H \in \{3, 12\}$), recomputes all 360 Bitbrains E deployments and 288 paired single-thread CPU timing runs from raw JSON records (4,000 paired whole-VM bootstrap draws, `seed = 20261123`), and asserts exact agreement with Table 6, Table S11, Table S12, and Figure 10. See [versions/v1.4.2/multimetric_s8/README.md](versions/v1.4.2/multimetric_s8/README.md) for live GPU retraining and CPU re-evaluation instructions.

### 2. Single-Metric CPU Benchmark & Section S5 Paired Replay (864 Deployments)

Extract `MSA-DTI_Reproduction_v1.4.1.zip` into a short path or use [versions/v1.4.1](versions/v1.4.1/). Run these commands there, with assertions enabled. Use Python 3.13.5 for the article replay (the last command requires pdfLaTeX):

~~~sh
python -B audit.py check
python -m pip install -r requirements-replay.txt
python -B audit.py replay
python -B audit.py papers
~~~

For the Section S5 comparison (720 deployments), run the following command in the same directory or from the extracted S5 ZIP (Python 3.12 with NumPy 2.2.6):

~~~sh
python -B paired_replay/replay.py
~~~

The [reproduction guide](versions/v1.4.1/README.md) covers the CPU environment and method checks. The [readout protocol](versions/v1.4.1/MENU.md) describes the 2,537 configurations per output, three test fixtures, and [504 paired fits](versions/v1.4.1/verification/compact/comparison.json). The [experiment index](versions/v1.4.1/EXPERIMENTS.md) links tables and figures to their records. See [verification scope](versions/v1.4.1/VERIFICATION.md) for the separate CPU evaluation. Fresh Bitbrains evaluation requires the [provider archive](DATA_AVAILABILITY.md).

## Supplementary tables in v1.4.2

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
| Table S11 | Multi-metric Bitbrains E across three budgets ($H \in \{3, 12\}$) |
| Table S12 | Single-thread CPU instantiation time for multi-metric forecasting (288 pairs) |
| Table S13 | Selection and adaptation on UFCG |

Section S5 compares the two selection paths on 720 deployments. The reduced enumeration check in Section S3 covers 504 distinct fits across 864 CPU deployments. Section S7 describes the single-metric timing measurements in Table 3, and Section S8 documents the multi-metric extension (`Table 6`, `Figure 10`, `Tables S11–S12`).
