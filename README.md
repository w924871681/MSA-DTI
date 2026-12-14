# MSA-DTI

Response-Guided Model Selection and Structure-Preserving Adaptation for Few-Shot Digital Twin Instantiation

## Current manuscript

[Final manuscript v1.3.8](https://github.com/w924871681/MSA-DTI/releases/tag/v1.3.8) includes the paired confidence intervals in Section S5 and links to both study archives.

[Main PDF](manuscript/latex/main.pdf) · [Supplementary PDF](manuscript/latex/supplementary.pdf) · [Download LaTeX and both PDFs](manuscript/MSA-DTI_LaTeX_and_PDF.zip) · [LaTeX sources](manuscript/latex/)

[Figure 2](manuscript/Figure2/fig2.svg) shows the selection rules for different output dimensions. To regenerate it, run `python manuscript/Figure2/method_figures.py build` from the repository root with NumPy and Matplotlib installed.

[Replay the paired comparison in Section S5](manuscript/paired_replay/). The script computes the four mean normalized risks from recorded decisions and outcomes for 720 deployments. The paired records and replay script were first published in [v1.3.7](https://github.com/w924871681/MSA-DTI/releases/tag/v1.3.7) and are included unchanged in v1.3.8.

## Archived release v1.3.6

[Release page](https://github.com/w924871681/MSA-DTI/releases/tag/v1.3.6) · [Reproduction guide](versions/v1.3.6/README.md)


- [MSA-DTI_LaTeX_v1.3.6.zip](https://github.com/w924871681/MSA-DTI/releases/download/v1.3.6/MSA-DTI_LaTeX_v1.3.6.zip)
- [MSA-DTI_main_v1.3.6.pdf](https://github.com/w924871681/MSA-DTI/releases/download/v1.3.6/MSA-DTI_main_v1.3.6.pdf)
- [MSA-DTI_Reproduction_v1.3.6.zip](https://github.com/w924871681/MSA-DTI/releases/download/v1.3.6/MSA-DTI_Reproduction_v1.3.6.zip)
- [MSA-DTI_supplementary_v1.3.6.pdf](https://github.com/w924871681/MSA-DTI/releases/download/v1.3.6/MSA-DTI_supplementary_v1.3.6.pdf)
- [MSA-DTI_v1.3.6_SHA256SUMS.txt](https://github.com/w924871681/MSA-DTI/releases/download/v1.3.6/MSA-DTI_v1.3.6_SHA256SUMS.txt)

## Reproducing the archived study

Download the reproduction ZIP or start in [versions/v1.3.6](versions/v1.3.6/README.md). This single directory includes the historical training inputs and the v1.3.6 implementation. Follow the [experiment index](versions/v1.3.6/EXPERIMENTS.md) to locate every figure, table and verification entry point. The [independent CPU comparison](versions/v1.3.6/VERIFICATION.md) reports the differences from the frozen study. The Linux CUDA training plan has a separate execution path.

The earlier code and reports at the repository root document the [original study](https://github.com/w924871681/MSA-DTI/releases/tag/v1.2). For the archived experiments, use the versioned directory above. Provider instructions are in [Data availability](DATA_AVAILABILITY.md).
