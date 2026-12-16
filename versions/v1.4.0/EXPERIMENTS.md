# MSA-DTI v1.4.0 experiment index

Run the commands in [README.md](README.md) from the extraction root. In the following table, replay means rebuilding an output from recorded decisions, measurements or errors. CPU evaluation fits the target models again and scores saved predictions. Fresh training starts with the dedicated source and control workflow. Each uses its own output directory.

| Article item | Published inputs and computation | Independent path |
|---|---|---|
| Section S5 selection rules | 720 paired deployments and center bootstrap intervals | `paired_replay/replay.py` with NumPy 2.2.6 |
| Figure 1 and Tables 1–2 | Static illustration and protocol in `manuscript/` | Protocol files in `foundation/code/protocol/` |
| Figures 2–4 | `paper_figures/method_figures.py`, `paper_figures/build_fig3.py` | Generated PDF and SVG files in `method_figures/` |
| Figure 5 | `records/primary_baselines.csv`, `same_bank_control.csv`, updated task metrics | `verify/rows.py` checks the corresponding S4 rows. Use fresh training for baseline predictions |
| Figures 6–7 | Paired errors, win counts and center bootstrap from development records and PT-FT scores | `paper_figures/src/bitbrains/plot_bitbrains.py`, `src/plot_fig6_readability.py` |
| Figure 8 | Resource profiles and revised choices produce `build/figures/fig8_counts.json` | `verify/rows.py` recounts S2 and S9. `run_models.py` checks selected architectures |
| Figure 9 and Table 4 | Task-level ablation and cross-selector means | `build/publication_data/coupling_matrix_risk.csv`, `verify/rows.py`, fresh adaptation controls |
| Figure 10 and Table 5 | Azure subscription and UFCG project effects and risks | `build/publication_data/adaptation_pairs.csv`, `verify/rows.py`, CPU comparison |
| Table 3 | `records/timing/` and `records/zero/` contain 288 pairs and 288 zero-step measurements | `verify/timing.py` accepts `--new` after the separate timing runs |
| Figure S1 and Table S1 | Fixed illustration and task windows | `foundation/code/protocol/` |
| Table S2 | Recount the two types of points separately from 80 group-B records. A55 is retained as the reference | `foundation/results/current/screening/B_bank.json`, `foundation/code/full_retraining/screen.py` |
| Table S3 | Historical settings for the two support sizes | Inline in manuscript/supplementary.tex and checked against runtime/data/rgms_dev_meta.json |
| Section S3 | Frozen donor parameters, leave-one-out fits and model settings | `runtime/data/`, `foundation/code/data/rgms_dev_cache.npz`, `msa_dti_v13/` |
| Tables S4–S5 | Six budget-by-cohort comparisons. Check all 54 rows from task records or stored filtered aggregates | `build/audit/80_rows.json` and training stages for the baselines |
| Tables S6 and S11 | All 14 selector rows recalculated from deployment MSE with matched NTK-Q normalization | `verify/rows.py` |
| Table S7 | Five Azure ablation rows from deployment records | `table_values.py` |
| Tables S8–S9 | Donor sensitivity, constraint counts and changes from `history_sensitivity_events.csv` and `single_cap_events.csv` | `foundation/code/full_retraining/sensitivity.py` |
| Table S10(a) | Historical row transcription checked against `foundation/results/current/tables/` | New hidden-state computations require `routing_audit.py` in the training workflow |
| Table S10(b) | Five controls from 720 records, 10,000 center draws with seed 62011 | `table_values.py`, `analysis.py` |
| Figure S2 | `verify/latency.py` redraws 76 archived device, model and horizon measurements | `foundation/code/full_retraining/latency.py` measures hardware in the training environment |

## Decision and evaluation records

- `records/decision_check.csv` compares optimized and reference decisions on a common CPU stream. It contains development, additional and timing panels. The additional panel does not enter the headline paper results.
- `verify/fixed_selection.py` uses the complete original response archive from `foundation/` and the current selector. It compares screened and unscreened choices, then compares the result with the frozen study decisions.
- `records/external/` and `records/fit/` hold the four-step UFCG shortlists and fit digests. `verify/fit_models.py` performs candidate probing, verification, SPA and future evaluation without substituting Full-Val test scores. A fitted state can be shared by budgets selecting the same architecture within a task.
- `verify/compare.py` checks seals, checkpoint file hashes, prediction hashes, scores and architecture agreement. Model output differences remain in the comparison files. Only the recorded replay is used to typeset the papers.
- The training workspace uses its own newly fitted response histories and a copy of `verify/current_selector.py`. The archived historical selectors remain available to produce the comparison approaches. The current selection result is stored under `current` and the chosen architecture under `choices.RGMS`. The historical calibration diagnostic under `rgms` is retained for comparison.

## Provenance

The integrated foundation reproduces the file tree of [the historical public archive](https://github.com/w924871681/MSA-DTI/releases/tag/v1.2) after removing its one enclosing directory. Its own manifest verifies 1,300 files. The outer manifest covers this manifest as well. The current paper and method files are at the root of this release. The earlier training references inside the foundation refer to their original version.

| Ancestor | Public ZIP SHA-256 |
|---|---|
| v1.2 | `145c43e56bb4f6a7d630d6f0fc2e9bb1d28876fe726dbb9c18f8632ac10e79d2` |
| v1.3.5 | `64511c5a4039cddac9aa4a8bfb01f13b895cffcf93b23bc3b871273134934fd1` |

The Bitbrains provider archive is external. Expected SHA-256 is `11313f528a0cbcbe57e63162f8ae5a41a9c7e7c1a79872e294ff3c5bbaa2e671`. Azure and UFCG carriers come from the historical public archive. Dataset terms and acknowledgements remain applicable.

The current adaptation and the reference comparison are documented in [MENU.md](MENU.md). Timing commands keep the full reference menu for all selectors.
