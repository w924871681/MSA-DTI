# MSA-DTI Multi-Metric Companion Package (Section 5.6 & Section S8)

This lean companion archive supplements `MSA-DTI_Reproduction_v1.4.1.zip` (864 single-metric CPU deployments across Bitbrains, Azure, and UFCG) with the complete multi-metric evaluation (`CPU`, `NetRx`, `NetTx`; $H \in \{3, 12\}$) covering **360 Bitbrains E deployments** and **288 paired single-thread CPU timing runs** on 24 Bitbrains timing VMs (bringing the total across both archives to **1,224 deployments** and **576 paired timing runs**).

## Contents

- `verify_multimetric.py` — One-command integrity and statistical verification script (standard library + NumPy).
- `records/` — Raw per-task evaluation records (`mm_bitbrains_e_rows.json`), paired CPU timing records (`mm_timing_288_rows.json`), aggregated summaries (`mm_bitbrains_e_summary.json`, `mm_timing_288_summary.json`), and checkpoint profiles (`mm_profiles.json`).
- `mm_checkpoints/` — All 40 deterministic source checkpoints (`H3/` and `H12/`, each containing the 19 frozen candidate bank models plus the fixed `A39` PT-FT backbone) and `mm_profiles.json`.
- `scripts/` — Portable reproduction scripts:
  - `analyze_multimetric.py` — Recomputes Table 6, Table S11, Table S12, and all 4,000-draw whole-VM bootstrap 95% CIs (`seed = 20261123`).
  - `gen_supp_multimetric_tables.py` — Regenerates LaTeX sources for Table S11 and Table S12.
  - `plot_fig_multimetric.py` — Regenerates vector Figure 10 (`fig10_multimetric_analysis.pdf/.svg/.png`).
  - `train_multimetric.py` — Deterministic multi-metric source training script for all 40 checkpoints.
  - `eval_multimetric.py` — Multi-metric Bitbrains E evaluation (360 deployments) and single-thread CPU paired timing (288 pairs).
- `SHA256SUMS.txt` — SHA-256 checksums for every file in this package.

## 1. Quick Verification (No GPU or External Data Required)

```sh
python -m pip install -r requirements.txt
python -B verify_multimetric.py
```

This checks all SHA-256 hashes (including all 40 checkpoints), recomputes the 360 deployments and 288 timing pairs directly from the raw JSON records, and asserts exact agreement with every printed number in Table 6, Table S11, Table S12, and Figure 10.

## 2. Regenerate Tables S11–S12 and Figure 10

```sh
python -B scripts/gen_supp_multimetric_tables.py
python -B scripts/plot_fig_multimetric.py
```

Outputs are written under `build/tables/` and `build/figures/`.

## 3. Re-Run Source Training or Live Evaluation (Requires `MSA-DTI_Reproduction_v1.4.1.zip` + Bitbrains `fastStorage.zip`)

Extract `MSA-DTI_Reproduction_v1.4.1.zip` to `<REPRO_ROOT>` and extract the provider Bitbrains `fastStorage.zip` CSVs to `<RAW_DIR>`, then set environment variables:

```sh
export MSADTI_REPRO_ROOT=/path/to/MSA-DTI_Reproduction_v1.4.1
export MSADTI_BITBRAINS_RAW_DIR=/path/to/fastStorage_csvs
python -B scripts/eval_multimetric.py eval 16
python -B scripts/eval_multimetric.py timing 16
```

To retrain all 40 checkpoints from scratch on GPU:

```sh
python -B scripts/train_multimetric.py
```
