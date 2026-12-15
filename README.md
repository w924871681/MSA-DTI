# MSA-DTI v1.3.9

Response-Guided Model Selection and Structure-Preserving Adaptation for Few-Shot Digital Twin Instantiation

[Article](manuscript/latex/main.pdf) · [Supplement](manuscript/latex/supplementary.pdf) · [LaTeX sources](manuscript/latex/) · [Release](https://github.com/w924871681/MSA-DTI/releases/tag/v1.3.9)

## Downloads

- [MSA-DTI_LaTeX_and_PDF_v1.3.9.zip](https://github.com/w924871681/MSA-DTI/releases/download/v1.3.9/MSA-DTI_LaTeX_and_PDF_v1.3.9.zip)
- [MSA-DTI_main_v1.3.9.pdf](https://github.com/w924871681/MSA-DTI/releases/download/v1.3.9/MSA-DTI_main_v1.3.9.pdf)
- [MSA-DTI_Reproduction_v1.3.9.zip](https://github.com/w924871681/MSA-DTI/releases/download/v1.3.9/MSA-DTI_Reproduction_v1.3.9.zip)
- [MSA-DTI_S5_paired_replay_v1.3.9.zip](https://github.com/w924871681/MSA-DTI/releases/download/v1.3.9/MSA-DTI_S5_paired_replay_v1.3.9.zip)
- [MSA-DTI_supplementary_v1.3.9.pdf](https://github.com/w924871681/MSA-DTI/releases/download/v1.3.9/MSA-DTI_supplementary_v1.3.9.pdf)
- [MSA-DTI_v1.3.9_SHA256SUMS.txt](https://github.com/w924871681/MSA-DTI/releases/download/v1.3.9/MSA-DTI_v1.3.9_SHA256SUMS.txt)

The reproduction ZIP contains both papers, the LaTeX sources, the adopted study records, model code, verification scripts and the paired comparison in Section S5. The smaller LaTeX ZIP includes the editable [Figure 2](manuscript/Figure2/fig2.svg). The standalone S5 ZIP contains the same three files as `paired_replay/` in the reproduction package.

## Verify and replay

Check the files you downloaded against the SHA-256 manifest. Use `Get-FileHash -Algorithm SHA256` on Windows or `sha256sum` on Linux. Extract the reproduction ZIP to a short path or use [versions/v1.3.9](versions/v1.3.9/). Run all commands below from that directory. Use Python 3.13.5 for the article replay and pdfLaTeX for the last step.

```sh
python -B audit.py check
python -m pip install -r requirements-replay.txt
python -B audit.py replay
python -B audit.py papers
```

The replay uses frozen decisions, errors and measured times. It regenerates tables and figures in local build directories. The papers in `build/papers/` use those regenerated inputs. The supplied PDFs use the approved figure files.

For the paired comparison, use a separate Python 3.12 environment with NumPy 2.2.6. This step recomputes risks and paired confidence intervals for 720 deployments.

```sh
python -m pip install numpy==2.2.6
python -B paired_replay/replay.py
```

Follow the [reproduction guide](versions/v1.3.9/README.md) for the CPU method checks, target fitting and optional Linux CUDA retraining. The [experiment index](versions/v1.3.9/EXPERIMENTS.md) maps the paper to its inputs. The [verification report](versions/v1.3.9/VERIFICATION.md) records observed CPU differences. Fresh evaluation of Bitbrains requires the [provider archive](DATA_AVAILABILITY.md).

## Earlier releases

Older version directories, root-level research files and audit logs preserve published evidence. The current workflow is self-contained in `versions/v1.3.9/`. Use the [release history](https://github.com/w924871681/MSA-DTI/releases) for earlier snapshots.
