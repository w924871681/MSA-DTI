# MSA-DTI v1.4.3

Response-Guided Selection and Structure-Preserving Adaptation for Few-Shot Digital Twin Instantiation

**[Current release: v1.4.3](https://github.com/w924871681/MSA-DTI/releases/tag/v1.4.3)**. This archival update retains the scientific content and experiments of v1.4.2; only the manuscript's data-availability references and the distribution structure have been updated.

## Download

- [Article (19 pages)](https://github.com/w924871681/MSA-DTI/releases/download/v1.4.3/MSA-DTI_main_v1.4.3.pdf)
- [Supplementary material (12 pages)](https://github.com/w924871681/MSA-DTI/releases/download/v1.4.3/MSA-DTI_supplementary_v1.4.3.pdf)
- [LaTeX source](https://github.com/w924871681/MSA-DTI/releases/download/v1.4.3/MSA-DTI_v1.4.3_CN_submission_LaTeX.zip)
- **[Unified reproduction archive](https://github.com/w924871681/MSA-DTI/releases/download/v1.4.3/MSA-DTI_Reproduction_v1.4.3.zip)**, including all single-metric and multi-metric records, code, checkpoints, and the S5 paired replay
- [SHA-256 checksums](https://github.com/w924871681/MSA-DTI/releases/download/v1.4.3/MSA-DTI_v1.4.3_SHA256SUMS.txt)

No separate earlier release download is needed. The repository's other historical files and immutable releases preserve the original research snapshots; the current paper and primary reproduction instructions are the release assets above.

## Reproduction

Extract the unified ZIP to a short local directory. Start with its README in `reproduction/`.

- `single_metric/`: frozen 864 CPU deployments across Bitbrains, Azure and UFCG, 288 paired timing runs, and the original foundation, checkpoints, code and verification materials. S5 paired replay is included here once.
- `multimetric_s8/`: 360 Bitbrains E CPU/NetRx/NetTx deployments, 288 paired timing runs, and 40 source checkpoints.

Quick recorded-data checks (Python, NumPy required for replays):

```sh
cd reproduction/single_metric
python -B audit.py check
python -B paired_replay/replay.py
cd ../multimetric_s8
python -B verify_multimetric.py
```

Follow the layer README files for recorded statistics, live evaluation and source retraining. Historical manuscripts in the single-metric verification tree are retained as frozen provenance, not the current article. For live multi-metric evaluation, set MSADTI_REPRO_ROOT to the extracted single_metric directory.

The Bitbrains raw trace is obtained separately from its [original provider](https://atlarge-research.com/gwa-t-12/). Original data-provider terms apply. The release includes the frozen public inputs and checkpoints used for the archived checks; it does not imply that full GPU retraining has been rerun on a new machine.
