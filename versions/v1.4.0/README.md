# MSA-DTI v1.4.0

Response-Guided Model Selection and Structure-Preserving Adaptation for Few-Shot Digital Twin Instantiation

[Article](main.pdf) · [Supplement](supplementary.pdf) · [Experiment index](EXPERIMENTS.md) · [Verification scope](VERIFICATION.md) · [Release](https://github.com/w924871681/MSA-DTI/releases/tag/v1.4.0)

Start here after extracting the reproduction ZIP. This directory contains the current algorithms, the manuscript and a complete copy of the public v1.2 research files under `foundation/`. Commands below run from this directory. The old article and instructions inside `foundation/` document historical work. No second release download is needed. Keep the original folder structure and use a short extraction path on Windows.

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

## Which implementation runs?

The selector is unchanged. The default adaptation in msa_dti_v13/adaptation.py skips two types of repeated rows on the fixed grid. It scores 953 configurations for the original backbone and 792 for each routed variant. The 22 initial readouts are selected separately. See [the comparison protocol](MENU.md).

## Contents and paired comparison

The 16-page article and 12-page supplement are PDF files at the archive root. Their sources are in `manuscript/`. `Figure2/` contains the editable overview. `records/`, `inputs/`, `runtime/` and `foundation/` hold the study inputs, checkpoints and records. `msa_dti_v13/` contains the core methods. `verify/` contains the checks and `verification/` preserves the independent CPU comparison. The versioned foundation is a frozen dependency with its own checksums.

For Section S5, use Python 3.12 with NumPy 2.2.6 in a separate environment or use the environment from step 2. Run from the extraction root.

```sh
python -m pip install numpy==2.2.6
python -B paired_replay/replay.py
```

The script checks all 720 paired decisions in `paired_replay/policy_events.csv` and recomputes the normalized risks and paired intervals. The comparison uses independently recalculated outcomes. The article tables retain the adopted study records.

## 1. Rebuild the published statistics and illustrations

Use Python 3.13.5 in a clean virtual environment. The first command uses only the standard library. Keep Python assertions enabled for every command.

```sh
python -B audit.py check
python -m pip install -r requirements-replay.txt
python -B audit.py replay
python -B audit.py papers
```

The last step requires pdfLaTeX. It compiles both papers three times under `build/papers/` with the regenerated figures and tables. Figure 1 and Figure S1 are distributed illustrations. The printed Figure S2 has the historical filename `figS3.pdf`. Rendering can vary with fonts and graphics libraries.

The replay starts with the archived task scores, decisions and measurements. It runs `reproduce.py`, the additional table checks, the latency plot and the method illustrations. The 11 updated table sources use journal templates. An additional audit recalculates or checks 80 rows including baseline rows. Filtered PAVE and LEAD use archived aggregates. The S10(a) check compares the historical rows. Its hidden-state experiment belongs to the training workflow.

Use `build/publication_data/` for the article data. The input tables under `records/` preserve the original study before the four-step update. For four-step tasks the script checks the selected architecture against Full-Val and then uses that architecture's recorded evaluation for each adaptation method. The two lineage CSVs in `build/audit/` show both choices and errors. The updated architecture differs from the old input on 86 development and 11 UFCG rows. One-step outcomes remain frozen. The separate CPU decision stream differs on 30 of the 360 development one-step choices.

## 2. Check the method implementations

Use a separate environment with Python 3.12 and CPU PyTorch. Keep the same extracted directory.

```sh
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-cpu.txt
python -B audit.py methods
python -B verify/compare_menu.py
```

This recomputes 360 development one-step choices from the frozen response features with and without lower-bound screening. The additional 720-row test compares the historical calibration operator over four cached task groups. Its four-step rows only test operator compatibility. The directional path is exercised below. The probe test compares the Jacobian, tangent and forward outputs for all 19 one-step models against independent PyTorch operations.

## 3. Run selection, SPA and future evaluation

First complete step 1 through `audit.py replay`. Stay in the CPU environment from step 2. A self-contained example on the UFCG four-step tasks is

```sh
python -B run_models.py --stage ufcg --horizon 4 --workers 1 --out rerun/ufcg4
```

The complete run covers 288 tasks and 864 budget decisions. Bitbrains requires the original provider archive. Obtain it using [the included provider instructions](foundation/FINAL_REPRODUCTION_GUIDE.md) or the command below. Existing copies with the same SHA-256 can be reused. The archive is excluded from this distribution. Original provider terms apply.

```sh
python -B foundation/code/download_bitbrains.py --output /data/fastStorage.zip
python -B run_models.py --bitbrains /data/fastStorage.zip --workers 4 --out rerun/models
```

Each worker uses one CPU thread. Reduce the worker count if needed. Each task uses only its prefix to compute four-step probe scores and fine-tune the shortlist. One-step development tasks use the frozen response features and rerun selection. One-step UFCG tasks use recorded choices in this mode. Each distinct selected architecture is fitted again using the source checkpoint. Weights and selection are sealed before that task's held-out windows are read. Predictions, truth and scores are retained locally. Do not upload the run directory as it includes provider-derived inputs.

The comparison recomputes MSE, MAE and Worst-10% from the saved predictions and uses fixed study NTK-Q denominators for normalized risk. Inspect `comparison.csv` and `comparison.json` in the chosen output directory. A completed run reports exit 2 for architecture differences. Exit 0 concerns architecture agreement and integrity checks. Inspect the numeric differences separately. Add `--resume` only for the same configuration in a trusted local directory.

To also recompute one-step response features from prefixes, use the separate CPU stream. This can differ from the original random stream. It still uses the frozen donor pool and calibration settings.

```sh
python -B run_models.py --stage all --horizon 1 --live --bitbrains /data/fastStorage.zip --out rerun/responses
```

This writes under `rerun/responses/live/`. The study tables remain unchanged.

## 4. Repeat the separate Table 3 measurements

Use Linux with the CPU environment and a clean extraction. The published experiment used 16 one-thread workers on 32 logical CPUs with PIN_EVEN_CPUS=1. The example uses one worker. Hardware, runtime and load affect the measurements.

```sh
python -B src/prepare_timing.py /data/fastStorage.zip
python -B src/batch.py timing 1
python -B src/batch.py complete 1
python -B verify/timing.py --new
```

The Table 3 timing paths explicitly call adaptation_reference.py (2,945 rows per output across three backbones). The two batches measure Full-Val and MSA-DTI, then Zero-step-Val. The complete step also fits the archived UFCG four-step selections. Fresh measurements go to `rerun/` and `build/audit/measured/`. The replay uses the original 288 pairs from 24 VMs and independent Zero-step-Val times. It resamples whole VMs 4,000 times with seed 20261123. Its output is in `build/audit/recorded/`. Never mix measurements from different hosts.

## 5. Train source models and rerun baselines

Use the Linux GPU environment and pinned cuBLAS libraries in [the included setup guide](foundation/FULL_RETRAINING.md). Use its environment instructions from `foundation/`, then return to this directory. Choose a new directory outside this extraction. The current training launcher prepares a private working copy and integrates the horizon-specific selector and the compact readout generator for the FullAdaptation arm. The control arms retain the reference grids.

```sh
python -B retrain_current.py --plan --out ../training-plan
python -B retrain_current.py --out ../fresh-study --bitbrains /data/fastStorage.zip --cublas-dir /path/to/nvidia/cublas/lib --gpus 0,1,2,3
```

The first command inspects the plan without starting CUDA. The second requires real training resources. The workflow fits the candidate bank, calibration, comparison methods and the adaptation controls. All candidates are evaluated for the shared Full-Val benchmark. The four-step selector receives only the validation values of its three nominees. This shared computation cannot be used as a measurement of selector cost. The separate Table 3 measurements remain in step 4.

Read `../fresh-study/work/full_retraining/publication_data/` for newly generated results. The comparison writes `current_comparison.json` and paired files next to that directory. It checks the listed outcomes against the paper and reports nonzero status for exact differences. It never replaces the article records. Plan validation and successful source training are separate checks. See [verification scope](VERIFICATION.md) for the runs actually performed.
