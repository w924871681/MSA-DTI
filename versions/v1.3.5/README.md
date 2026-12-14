# MSA-DTI v1.3.5

Response-Guided Model Selection and Structure-Preserving Adaptation for Few-Shot Digital Twin Instantiation

[Release and download checksums](https://github.com/w924871681/MSA-DTI/releases/tag/v1.3.5) · [Article](main.pdf) · [Supplement](supplementary.pdf) · [LaTeX](manuscript/)

## Rebuild from the recorded deployments

Run from the extracted reproduction package or the repository's versions/v1.3.5 directory. The recorded-data workflow was tested with Python 3.13.5 and the following packages.

```sh
python -m pip install numpy==2.1.3 pandas==2.2.3 matplotlib==3.10.0 scipy==1.15.3
python -B reproduce.py
```

The script verifies task keys, shortlisted candidates, selection digests, resource limits and timing pairs. It reconstructs the deployment tables in build/publication_data, renders Figures 5–10 in build/figures, writes the updated LaTeX tables in build/tables and creates build/timing.csv. Use the manuscript directory for the unchanged figures, tables and class files. Figure 8(a) counts all architectures satisfying both limits at each point. The budget counts and selection frequencies are saved in build/figures/fig8_counts.json. Font availability can affect PDF rendering.

## Method illustrations

Run the following commands from the package root to export the vector PDFs and editable SVGs under `method_figures/`. The first script generates Figures 2 and 4. The second generates Figure 3. The manuscript directory contains the published PDFs.

```sh
python -B paper_figures/method_figures.py
python -B paper_figures/build_fig3.py
```

## Records and selection

The paired input records in records/ cover 720 Bitbrains E and Azure deployments and 144 UFCG deployments. The one-step study uses the frozen response records. The four-step procedure ranks compressed responses, then evaluates the three shortlisted candidates under each budget. It matches the Full-Val architecture on all 360 four-step development deployments and 72 four-step UFCG deployments. The replay uses the matching task, budget, architecture and adaptation endpoint from the paired evaluation records after verifying the selection. The rebuilt files under build/publication_data are the article data.

The independent CPU implementation check in decision_check.csv compares optimized and reference decisions on a common execution stream. The one-step check and the original study use different random streams. The replay preserves the original one-step outcomes. The 24 UFCG four-step inputs lead to 72 decisions. The fit files bind each distinct task and selected architecture to the sealed selection digest. Several budgets can share the same fit.

Table 3 uses 96 Bitbrains tasks under three budgets. The paired run times Full-Val and MSA-DTI on each task. A second run times Zero-step-Val under the same configuration. Each method performs a single final SPA fit. The validation fine-tuning trajectory and the SPA trajectory use different learning rates. Timings include selection and SPA after input preparation. The 4,000 paired bootstrap replicates resample centers with seed 20261123.

## Optional CPU runs

Use Linux with CPU PyTorch 2.5.1 and NumPy 2.2.6 for the measurement scripts. The example runs one worker. The measurement host used 16 one-thread workers with PIN_EVEN_CPUS=1 on 32 logical CPUs. Times depend on the machine and load. The first command uses the included UFCG inputs. The last three require the provider's fastStorage.zip from the [Bitbrains archive instructions](https://github.com/w924871681/MSA-DTI/blob/v1.2/FINAL_REPRODUCTION_GUIDE.md).

```sh
python -B src/batch.py external 1
python -B src/prepare_timing.py /path/to/fastStorage.zip
python -B src/batch.py timing 1
python -B src/batch.py complete 1
```

New measurements go to rerun/. The complete step uses the sealed selections in records/external for the UFCG fits and measures Zero-step-Val for the timing tasks. Prefix digests are checked before selection. The original provider terms apply. See the [fixed-input workflow](https://github.com/w924871681/MSA-DTI/blob/v1.2/FULL_RETRAINING.md) for source training and the [baseline archive](https://github.com/w924871681/MSA-DTI/releases/tag/v1.2) for the original evaluation records.

## Compile the papers

Run pdfLaTeX three times on each source inside manuscript/. Bibliographies are embedded.

```sh
cd manuscript
for paper in main supplementary; do
  for pass in 1 2 3; do pdflatex -halt-on-error "$paper.tex"; done
done
```

SHA256SUMS covers the distributed files. Run `sha256sum -c SHA256SUMS` at the package root before rebuilding.

