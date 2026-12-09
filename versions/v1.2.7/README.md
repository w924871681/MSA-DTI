# MSA-DTI v1.2.7

This folder accompanies the v1.2.7 manuscript of *Response-Guided Model Selection and Structure-Preserving Adaptation for Few-Shot Digital Twin Instantiation*. The manuscript and the experimental baseline have separate version identifiers.

## Read the paper

`manuscript/` contains the 34 files supplied by the authors, including the final figure PDFs. `main.pdf` (20 pages) and `supplementary.pdf` (10 pages) were built from those sources with pdfLaTeX. To rebuild, run pdfLaTeX three times for each of `main.tex` and `supplementary.tex` from the manuscript directory. The [author archive](https://github.com/w924871681/MSA-DTI/releases/download/v1.2.7/MSA-DTI_LaTeX_v1.2.7_V5_final.zip) has SHA-256 `a20771ae3fcd4ecfc65fbea6f8859bac2b6eff9198632ee758e2d89e7cd58243`.

## Reconstruct Figure 8

With Python, NumPy and Matplotlib installed, run the following from this directory. The output path must be new.

```sh
python -B fig8/reproduce.py work/fig8
```

The script produces a two-panel PDF and three CSV files with individual architecture costs, budget counts and selection counts. Panel (a) counts every H=1 model satisfying **both** inclusive limits in each rectangle between model costs. Models with identical cost coordinates overlap in the plot and are counted separately. Panel (b) uses the recorded `stage=E`, `scope=full`, `arm=Match` decisions on the same 120 Bitbrains E tasks per budget, pooling all three budgets to rank the six most frequently selected architectures. Other contains all remaining selections.

| Budget | Parameter limit | Operation limit | Feasible models | A32 selections | Other selections |
|---|---:|---:|---:|---:|---:|
| Tight | 30,000 | 1,500,000 | 10 | 43/120 | 22/120 |
| Medium | 100,000 | 5,000,000 | 17 | 30/120 | 45/120 |
| Loose | 500,000 | 20,000,000 | 19 | 22/120 | 57/120 |

The three files in `fig8/inputs/` are byte-identical copies of these records from the [v1.2 tag](https://github.com/w924871681/MSA-DTI/tree/v1.2): `results/current/data/budget_resource_profiles.json`, `results/current/data/selection_decisions.csv.gz` and `results/current/metadata/architecture_keys.json`. The redrawing script was written for this release. The original typeset figure is `manuscript/figures/fig8_budget_feasibility.pdf`. Numeric counts and displayed percentages can be compared directly. Font and layout can differ.

## Experimental evidence

The scientific records referenced by the paper are distributed in [v1.2](https://github.com/w924871681/MSA-DTI/releases/tag/v1.2), baseline ID `MSA-DTI_current_20261203_ba2411e4`. The complete v1.2.7 download includes that earlier archive byte for byte plus this manuscript and plotting update. Follow the baseline's own guide for the training environment, external Bitbrains input, licensing, and replay commands. Its plotting workflow renders the earlier weighted Figure 8(a) and the v1.2 table formatting. Use the command above for the v1.2.7 Figure 8. Figures 1 and 2 are distributed as the final PDFs supplied with the manuscript. The editable diagram sources shipped with v1.2 correspond to that version.

`SHA256SUMS` covers the files in this directory except itself. The release also supplies a checksum list for the four downloadable ZIP/PDF assets.
