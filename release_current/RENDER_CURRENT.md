# Current-baseline rendering adapter

`render_current.py` regenerates seven experimental PDFs and sixteen LaTeX table/text inputs from a declared current result baseline. It calls the existing plotting/table functions in the package; it does not train, infer model predictions, load checkpoints, import the training runtime, or copy reference PDFs.

The current result baseline is adopted as `MSA-DTI_current_20261203_ba2411e4`, from completed source invocation `ba2411e46fd2416ab5e89abb571e784d`. Its manifest SHA-256 is `b77ef3d9b6009f9ad7576cd6cc24ff579b6f2a04cbd049b4aada42539ec8c220`. Actual current-data rendering passed 26 numerical/derived-data checks and a separate seven-figure visual review. Formal `release_current/reproduce.py verify` and `all` subsequently exited 0 in an isolated VM integration directory; the replay comparison returned `CURRENT_REPLAY_CONSISTENCY_PASS` for all 26 checks. All seven experimental PDFs are 164 mm wide with no embedded image objects.

The separate source-run comparison passed 18/18 checks as `SOURCE_RUN_CONSISTENCY_PASS` (`same_source_run`, independent=false). It is not another training run. Original historical strict-comparison differences remain false and unchanged. The earlier historical-fixture test is background adapter validation; it is not used as the current-baseline acceptance result. Public current evidence is indexed by `audit/current_run/ARTIFACT_INDEX.json`.

## Command

The recommended public route is `python -B release_current/reproduce.py all --output-dir work/current_replay`, which renders and compares the outputs. To run the renderer directly, use the tested plotting environment from `code/requirements-retraining.txt`:

```sh
python -B release_current/render_current.py \
  --root /absolute/path/MSA-DTI_final_reproduction \
  --data-dir /absolute/path/MSA-DTI_final_reproduction/results/current/data \
  --output-dir /absolute/path/new_current_render
```

`--package-root` is an alias for `--root`. The output path must not exist and must be outside the current-baseline and training trees. The source package and original baseline remain read-only. Python-observed writes are confined to the newly created output directory, including Matplotlib font caches. Bytecode creation is disabled.

The default requires `CURRENT/BASELINE_MANIFEST.json` with `schema_version: 1`, `release: "v1.1"`, `status: "ADOPTED"`, `execution_complete: true`, nonempty `baseline_id`/`source_run_id`, and `files: [{path, size, sha256, role}, ...]`. Every used input must be listed and match its size/SHA-256. Historical strict-comparison differences are preserved in `source_status`; this adapter does not turn them into PASS.

`--check-inputs-only` verifies required baseline/source bytes without importing numerical plotting modules or creating output. `--validation-only` permits a hashed, unadopted fixture to exercise the adapter and labels the result `VALIDATION_RENDER_COMPLETE`; it does not adopt the fixture or claim official current replay. Use this only for bounded VM validation against an already completed run. The recorded current rendering acceptance was executed on the VM; local source review is not counted as a rendering run.

## Minimum numerical inputs

The adopted baseline needs the following rendering subset; the complete release manifest can include additional data and evidence.

```text
CURRENT/
  BASELINE_MANIFEST.json
  data/
    primary_baselines.csv
    same_bank_control.csv
    primary_task_scores.csv
    unified_benchmark_summary.csv
    coupling_matrix_risk.csv
    pairwise_comparisons.csv
    deployment_events_720.csv.gz
    timing_summary.json
    external_prospective_summary.csv
    external_deployments.csv.gz
    selection_decisions.csv.gz
    budget_resource_profiles.json
    sensitivity_summary.json
  screening/
    B_bank.json
    comparison.json
  latency/
    latency.csv
    hardware.json
  metadata/
    architecture_keys.json
```

The thirteen `data/` files are the corresponding final files from this run's `work/full_retraining/publication_data/`; screening and latency files come from the same completed run. The complete public baseline also retains the three derived plotting CSVs, the generated PDFs/tables, and original run receipts for separate comparison/provenance verification; they are never read as reference PDFs by this renderer.

`architecture_keys.json` contains only static architecture names, such as the verified entry `"0": "MLP_L2_H32_D0.0"`. **Construct the complete mapping from verified original architecture metadata**; every retained ID requires a mapping. A suitable extraction source is the immutable public `code/data/screening_bank.json` member fields `arch_id` and `architecture.arch_key`, verified against the frozen architecture definition. Do not import old check-win counts or old checkpoint hashes into this new metadata file.

The renderer reads the unchanged public `code/protocol/B/cases.json` solely to map B-case slugs to VM IDs for the original 7/7/6 screening-subset display. Resource counts come from the new `budget_resource_profiles.json`; integer count conversion is allowed only when numerically exact. No model runtime or Torch import is needed.

## Existing source dependencies

The package must retain the exact author-confirmed plotting sources and fonts:

- `paper_figures/src/manuscript/{extract_values,collect_adaptation_pairs,plot_figures,plot_adaptation_pairs}.py`
- `paper_figures/src/bitbrains/plot_bitbrains.py` and its `fonts/*.ttf`
- `paper_figures/fonts/liberation/*.ttf`
- `src/plot_fig6_readability.py`
- `code/plotting/generate_paper_assets.py`, `code/plotting/fonts/*.ttf`
- `code/full_retraining/{supp_tables,screen_tables,coupling_tables,latency_style,latency_figure}.py`
- `code/protocol/B/cases.json`

Numeric/rendering dependencies are NumPy, pandas, Matplotlib and PyMuPDF. Use the tested pinned plotting versions rather than upgrading during acceptance. The receipt records actual Python/platform/distribution versions and SHA-256 of all original source/font inputs plus the adapter itself.

## Generated output

```text
NEW_OUTPUT/
  data/                  numeric input working copies plus recomputed plot CSVs
  screening/             copied small input summaries
  latency/               copied measured input records
  metadata/              copied static architecture names
  figures/               7 newly generated PDFs, image previews, S3 style audit
  tables/                16 newly generated LaTeX inputs
  audit/                 commands/logs, input/source receipt, artist/PDF checks
  mplconfig/             isolated font cache
  CURRENT_RENDER_RECEIPT.json
```

During rendering, `data/` temporarily has the name `publication_data/` to satisfy the unchanged supplementary functions. It is renamed after all workers and byte-preservation checks finish; the final output contains one numeric working tree. A failed attempt is retained and must not be reused or overwritten.

Figures: `fig5_overall_comparison.pdf`, `fig6_paired_reliability.pdf`, `fig7_robustness_forest.pdf`, `fig8_budget_feasibility.pdf`, `fig9_ablation_coupling.pdf`, `fig10_external_adaptation.pdf`, `figS3.pdf`.

Tables: `table1_setup.tex`, `table2_baselines.tex`, `table4_feasibility_cost.tex`, `table5_ablation.tex`, `table6_external.tex`, `art_table_supp_3budgets_bitbrains.tex`, `art_table_supp_3budgets_azure.tex`, `art_table_supp_ablation_azure.tex`, `art_table_supp_hist_sensitivity.tex`, `art_table_supp_single_cap.tex`, `art_table_supp_routing_fidelity.tex`, `sup_bank.tex`, `sup_b_subsets_text.tex`, `art_table_supp_7x6_coupling.tex`, `art_table_supp_ufcg_selectors.tex`, `sup_hardware_text.tex`.

`sup_windows.tex` and fixed Figures 1–4/S1 are unchanged protocol/method artwork and are outside this regeneration set.

## Transparent adaptations

1. All input paths redirect to copies of the supplied current baseline. A narrowly scoped data-only `common` namespace exposes original JSON/NumPy metadata to supplementary-table functions; it does not execute `code/full_retraining/common.py`, alter that file, or expose model-training functions.
2. Existing Figure 6 readability and Figure 9 terminology/style functions are used unchanged. Figure 6 retains its numerical-artist equality check.
3. For Figure 8, only the original `Poly3DCollection` surface's rasterized flag is set to `False` immediately before saving. Mesh/color scalar-array hashes, color mapping, limits, alpha and line properties are compared before/after. Panel (b), fonts, labels and layout are untouched. The final PDF check requires zero embedded image objects for all seven experimental PDFs and width 164 mm. Manual visual review is still required.
4. The timing table receives the same current/shared-hardware caption substitution already used by `render_fresh.py`. It does not alter any table value or timing boundary. For any later baseline revision, the baseline table and display adapter must stay consistent; the current integrated manuscript has been checked separately.
5. Three plotting CSVs are recomputed using the original extraction routines. Figure 7 recomputes its existing fixed-seed bootstrap presentation from the supplied task records; this is statistical replay, not retraining. No normalization or CI rule changes.

The final receipt means only that rendering completed from the verified input set, the original bytes were unchanged, and structural PDF checks passed. It does **not** claim independent scientific reproduction, source-weight equality, or a visual-layout pass. `release_current/reproduce.py` and `compare_current.py` perform the separate manifest and replay comparisons; the original run's historical comparison status remains available.

## Completed historical-fixture VM validation

The earlier historical-fixture attempt used the completed-run archive `MSA-DTI_full_retraining_evidence.zip` from the prior 2026-12-01 verification. Each selected member was checked against its internal `ARCHIVE_MANIFEST.json`; the fixture is explicitly `HISTORICAL_FIXTURE` and cannot be adopted by this test. Only the eighteen required inputs and static architecture names were used for rendering. A separate printed-number/SHA test oracle was extracted from verified audit metadata; no reference PDF was copied into the generated output.

The tested adapter SHA-256 is `6f753cf0453e259d7a1df89550da82912f1ddedf79bbd6ef317583042514c55a`. The VM used Python 3.12.3, NumPy 2.2.6, pandas 3.0.3, Matplotlib 3.10.9 and PyMuPDF 1.26.7, with CPU thread limits set to one and CUDA disabled for this process. The inputs, public package manifest and all relevant package plotting sources/fonts were unchanged afterward; the running full-training invocation was not restarted or modified.

Historical-fixture preparation records are provenance, not a dependency of the public renderer. The current public audit directory instead retains the actual current-data rendering receipt/session, numerical validation, separate visual review, formal replay report and manuscript compilation/visual evidence. Machine receipts are preserved verbatim: a pre-adoption `VALIDATION_RENDER_COMPLETE` or `PASS_REQUIRES_VISUAL_REVIEW` status is not rewritten after later adoption/visual review. The corresponding later records establish those separate steps.

## Completed current validation and remaining distribution checks

- The complete 50-stage source run finished, its saved-result metrics and manuscript claims were reviewed, and the current result manifest was explicitly adopted. Historical evidence was preserved.
- Actual current-data rendering and formal adopted-current CLI replay completed with all 26 checks passing; source/input bytes were preserved. The formal replay and source-run reports are `audit/current_run/current_replay_comparison.json` and `source_run_current_comparison.json`.
- Current figure previews and compiled main/supplement were reviewed separately. Those records are `current_render_visual_review.json`, `manuscript_visual_review.json` and `manuscript_integration.json` in the same directory.
- `CURRENT_INTEGRATION_VALIDATION.json` and `formal_current_cli_validation_scope.json` document the formal executable/baseline test. Final documentation and compiled PDFs were integrated separately; final whole-ZIP extraction and anonymous-download checks belong to external distribution receipts. This document does not assert that upload has occurred.

No additional full training is required for figure replay or distribution checks. Integrity, numerical replay, layout review, same-run consistency, distinct-run comparison and public-download verification retain their separate scopes.
