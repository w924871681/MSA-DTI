# Final reproduction status

Recorded: 2026-12-02T01:39:05+08:00. This report distinguishes fresh computation, reference replay,
numerical agreement and archival integrity. No frozen result or scientific definition
has been changed to make a comparison pass.

**Computational coverage:** `COVERAGE_COMPLETE_NUMERICAL_DIFFERENCES_REMAIN`.
**Strict outcome comparison:** `DIFFERENCES_REQUIRE_REVIEW` at unchanged rtol=1e-6,
atol=1e-11. **Publication-display review:** `PUBLICATION_REVIEW_REQUIRED`.
These are separate findings; completed training does not imply strict numerical equality.
The contextual display review is `REVIEWED_DISPLAY_CONTEXT_WITH_AUXILIARY_ROUNDING_DIFFERENCE`: actual non-timing table/figure
number sequences agree, while one auxiliary three-decimal rounding check remains different.

## Fully rerun — current-paper computation from fixed experimental inputs

An isolated Linux Python environment was installed on the VM without system-site-packages.
The original Bitbrains archive was downloaded and SHA-verified. Source networks and
current-paper baseline models were trained anew; final supplied checkpoints and archived
predictions were not substituted for new training outputs. Frozen task schedules,
normalization, role boundaries, representative indices/sample weights and Azure/UFCG
carriers remain experimental inputs. C/D retain their original development roles.

| Verified computation | Completed count |
|---|---:|
| fresh_source_models | 132 |
| screening_A_tasks | 80 |
| screening_B_tasks | 80 |
| response_C_tasks | 80 |
| response_D_tasks | 80 |
| response_E_tasks | 120 |
| response_azure_tasks | 120 |
| response_ufcg_tasks | 48 |
| nested_calibration_fits | 844 |
| nas_meta_jobs | 4 |
| nas_decisions | 1440 |
| nas_decoded_source_models | 94 |
| ptft_C_tasks | 80 |
| reuse_aware_encoders | 4 |
| pave_source_probes | 2 |
| evaluation_tasks | 288 |
| baseline_evaluation_tasks | 240 |
| diagnostic_B_tasks | 120 |
| diagnostic_A1_tasks | 120 |
| diagnostic_A2_A3_A4_tasks | 120 |
| routing_geometry_states | 1082 |
| routing_deployed_instances | 408 |
| timing_cases | 12 |
| latency_architecture_device_cases | 76 |
| regenerated_experimental_pdfs | 7 |

This includes all 66 source architectures at two horizons (50 epochs, 2,000 updates
per model), NAS meta-training and decoded source training, A/B screening, all 448
response tasks, nested calibration, current-paper baseline/target adaptation, the three
120-task diagnostic groups, routing checks and new hardware measurements. The method
definitions, budgets, seeds, normalization and CI procedures are unchanged.

The production run used recorded stage queues executing the public modules, with
original-contract repairs and dependent-stage restarts. It was not one uninterrupted
successful invocation of `code/retrain_paper.py`. The public entry preserves nonzero
comparison failures; see `FULL_RETRAINING.md` for explicit subsequent inspection stages.
Actual commands, exit codes, source hashes and environment snapshots are under
`audit/fresh_run/receipts/` and in the separate fresh-run evidence assets.

## Numerical comparison

| Result file | Matched rows | Cells outside strict tolerance | Result |
|---|---:|---:|---|
| deployment_events_720.csv.gz | 720 | 857 | DIFFERENCES |
| external_deployments.csv.gz | 144 | 0 | PASS |
| coupling_matrix_risk.csv | 42 | 0 | PASS |
| primary_baselines.csv | 21 | 0 | PASS |
| same_bank_control.csv | 15 | 0 | PASS |
| pairwise_comparisons.csv | 62 | 5 | DIFFERENCES |
| unified_benchmark_summary.csv | 126 | 0 | PASS |
| primary_task_scores.csv | 5040 | 180 | DIFFERENCES |
| external_prospective_summary.csv | 33 | 0 | PASS |
| A_TASK_RESULTS.csv.gz | 6120 | 18 | DIFFERENCES |
| A_SUMMARY.csv | 98 | 0 | PASS |
| B_TASK_RESULTS.csv | 120 | 0 | PASS |
| B_PAIRED_COMPARISONS.csv | 8 | 0 | PASS |
| D_UFCG_ROUTING.csv | 144 | 0 | PASS |
| D_UFCG_ROUTING_SUMMARY.csv | 1 | 0 | PASS |

Sensitivity JSON entries outside the same tolerance: **2**. Full values,
coverage exclusions and examples are in `audit/fresh_run/comparison/`.
Historical research variants absent from the current manuscript are not counted as
rerun current-paper baselines. Shared-machine timings are newly measured, not matched
to historical dedicated-device timings.

## Interpretation of retained differences

The original tolerance remains rtol=1e-6 and atol=1e-11. Completed computation,
agreement with historical outcomes, publication presentation and archival integrity
are separate findings. No reference outcome replaced a newly computed value.

- All 132 main source networks, 16 saved NAS meta-training states and 94 decoded
  source models match their reference tensors. The 1,440 NAS choices, A55 winner
  and 19-model bank, PT-FT A39 selection, 720 main final choices, 1,008 external
  selector choices and 1,440 native/budget-filtered Reuse-Aware choices agree.
  Source-C inference nevertheless retains 34 strict residuals among 1,520 scores
  (maximum absolute difference 1.151218618e-8).
- Complete learned-state identity does not hold for every auxiliary model.
  Reuse-Aware selected epochs and NDCG values agree, but its H4/K20 encoder has
  learned-weight differences reaching approximately 0.013 and a BatchNorm running
  mean difference of approximately 3.802. These are not uniformly tiny tensor
  changes. Its checked target choices agree. Two special PT57 source fits also
  differ from the original tensors; the selected PT-FT A39 target metrics pass.
- The core raw comparison covers 864 task/budget rows and 110,016 metric entries.
  Its 600 strict residuals are all Standard FT, with maximum raw absolute
  difference 2.202987670899063e-8. Other adaptation raw entries and all UFCG raw
  entries pass. An isolated check verifies the 76 relevant historical adapted
  states against their original transfer archive and reproduces all 600 old
  metrics from those states within tolerance. Fresh-versus-historical state
  differences reach 3.1813979148864746e-6. Those historical diagnostic states are
  marked ARCHIVED_REFERENCE and never replace fresh production checkpoints.
- All 84 effective k values agree. Sixteen fitted alpha values exceed strict
  tolerance (maximum absolute difference 1.4109771e-6), as do 82 main margins
  (maximum 4.0594892865e-6). Their checked final choices still agree. The main
  primary-baseline, same-bank, unified, external and coupling summaries pass.
  Detailed deployment/task records, five paired-summary cells and two sensitivity
  values retain the differences counted in the report above.
- The A diagnostic task table retains four MSE and 14 normalized-risk residuals.
  Maximum raw MSE difference is 2.8012730000220865e-9. Absolute normalized-risk
  differences are not uniformly negligible: their all-row maximum is about
  0.0299694, and the strict test also depends on relative scale. All 98 A summary
  rows, 120 B task rows, eight B paired rows, 144 UFCG routing rows and its one-row
  summary pass. Missing historical MAE/Worst10 comparison cells are explicitly
  excluded from agreement counts; this run's newly generated outputs are retained.

## Publication presentation review

All seven newly generated PDFs were visually inspected. The six non-timing
figures have identical extracted printed-number sequences to the confirmed paper.
The fourteen non-timing table inputs also have identical printed-number sequences
after aligning fixed captions, placement and terminology with the confirmed
manuscript. That presentation repair copied no numerical result cell. All other
table text/values, all seven PDFs, the numerical-data receipt and the strict
comparison were hash-checked or compared and remained unchanged. The original
verbose-caption review and the failed punctuation export are preserved.

All 24 matched method rankings agree. For all 62 paired comparisons, gain signs,
center win/loss counts and CI zero-crossing classifications agree; the checked
paired values also agree at two decimal places. One auxiliary three-decimal check
crosses a rounding boundary: Azure gain for RGMS+SPA versus Full-val+StandardFT is
29.103500846146023% historically and 29.103497939580148% in the new run. Both print
as 29.10% at two decimals, but print as 29.104% and 29.103% at three decimals. Those
three-decimal literals are absent from the manuscript TeX. This difference remains
reported; the automated display status is still PUBLICATION_REVIEW_REQUIRED.
The separate publication_context_review.json records the reviewed scope.

New timing tables, Figure S3 and its hardware paragraph describe the actual shared
VM measurements. They are not expected to equal historical dedicated-device
measurements. The author-confirmed manuscript retains its frozen scientific
figures and values. Printed-value/ranking/interval checks are narrower than
full-precision equality and do not constitute new independent scientific validation.

Original-contract port repairs restored the NAS/R06 backend and RNG progression,
recorded LEAD cache-miss execution, R63 causal-input precision and sensitivity
file order. Their earlier attempts and original sources are preserved. No frozen
outcome, normalization, seed, method threshold or CI definition was changed to
force agreement. The original duplicate A4 summary row is retained twice and
explicitly paired by occurrence; unexpected or unequal duplicates still fail.

## Replay verified — separate scope

The earlier release's frozen-artifact checks remain recorded under `audit/public_run/`
and `audit/previous_release_scope/`. They recompute cached-response selections, replay
sealed A55 panels, check reference checkpoints/physical splits and execute bounded
live adaptation fixtures. Those older checks are not relabeled as new source training.
The A55 public helper resolves the hashed A-stage seal rather than the stale static
A22 entry retained in historical evidence. Its threshold and 19-model bank are unchanged.

## Not run / not claimed

- Provider-level re-ingestion of the original Azure and UFCG archives; the supplied
  frozen carriers were used. Cross-platform regeneration of every representative
  clustering assignment is not claimed; fixed indices/weights were reconstructed and checked.
- Retraining historical exploratory baselines absent from the current article.
- Exact equality of every learned tensor across Windows/RTX and Linux/V100 runtimes.
- Exclusive-GPU timing equivalence, a fresh OS/driver installation, or validation on
  all possible machines. A new isolated Python environment on the existing VM was tested.
- New independent scientific validation, collection of new outcomes, or new conclusions.
- Editable regeneration of Figures 1-4/S1; their author-confirmed final artwork is supplied.

## Environment, manuscript and preservation

The run used Linux, Python 3.12.3, PyTorch 2.5.1+cu121, four shared V100S GPUs and
explicitly hash-verified/preloaded cuBLAS 12.4.5.8. Numerical threads were fixed to one;
deterministic/backend settings follow each original method. Exact distributions and
loaded-library hashes are in the environment snapshots and `FULL_RETRAINING.md`.

The author-confirmed manuscript retains its frozen scientific figures/tables. Its
availability paragraph describes the fresh code and explicit status report. Main and
supplementary PDFs compiled for three passes (19 and 11 pages), with no overfull hbox or
unresolved references; the repaired first main page remained pixel-identical.
Fresh experimental figures are validation outputs under `work/full_retraining/figures/`.

The clean runnable package and the separate `MSA-DTI_fresh_run_evidence_partNN.zip`
assets have distinct purposes. The evidence index records every part and member hash.
The complete current generated work trees, actual emitted checkpoints/predictions,
configuration, command logs and receipts are retained. This does not mean that optimizer
states or every epoch checkpoint not emitted by an original recipe were retroactively saved.
Failed and superseded attempts remain in the private complete run archive; their
diagnostic/restart receipts are retained. Archived references never replace fresh outputs.

Release version remains **v1.1**; source, assets and notes are refreshed together after
verification. Publication/download receipts are stored outside the package to avoid
self-referential hashes. Integrity verification alone is not scientific-equivalence evidence.
