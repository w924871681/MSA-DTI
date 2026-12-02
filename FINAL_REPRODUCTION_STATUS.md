# Final reproduction status

Release label: **v1.1**. Recommended package: **MSA-DTI_final_reproduction**. Adopted baseline: `MSA-DTI_current_20261203_ba2411e4`. Originating invocation: `ba2411e46fd2416ab5e89abb571e784d`.

`results/current/BASELINE_MANIFEST.json` has SHA-256 `b77ef3d9b6009f9ad7576cd6cc24ff579b6f2a04cbd049b4aada42539ec8c220`. Its status is `ADOPTED`; its original workflow status remains `COMPLETED_WITH_DIFFERENCES`, with historical strict comparison and historical publication review both false. Adoption does not rewrite those original outcomes.

## Fully rerun from fixed experimental inputs

The complete public entry finished **50 of 50 ordered stages in one clean VM invocation**, with `clean_start=true`, `resume_requested=false`, and final exit **2**. Valid historical-difference reports were retained and the same invocation continued through figures and final coverage audit. This closes the earlier entry-point gap; it is not a claim that historical results match exactly.

The executed environment was Linux/Python 3.12.3, PyTorch 2.5.1+cu121, cuBLAS 12.4.5.8, with four shared Tesla V100S-PCIE-32GB GPUs. Exact commands, loaded-runtime identities, per-stage logs and source/context hashes are retained. No exclusive-GPU timing claim is made.

| Completed scope | Count |
|---|---:|
| Fresh source models, 66 architectures × two horizons | 132 |
| Screening A and B tasks | 80 each |
| Response tasks C / D / E / Azure / UFCG | 80 / 80 / 120 / 120 / 48 |
| Nested calibration fits | 844 |
| NAS meta jobs / decisions / decoded source models | 4 / 1,440 / 94 |
| PT-FT C tasks / Reuse-Aware encoders / PAVE source probes | 80 / 4 / 2 |
| Main evaluation / baseline evaluation tasks | 288 / 240 |
| Matched-LR diagnostic B tasks | 120 |
| Validation-window diagnostic A1 tasks | 120 |
| A2/A3/A4 diagnostic tasks | 120 |
| Routing geometry states / deployed instances | 1,082 / 408 |
| Full selection-timing cases / latency architecture-device cases | 12 / 76 |
| Regenerated experimental PDFs | 7 |

The source and integrity review rehashed 130 executed Python sources, 9,885 frozen files and the 11,101 original package members. Input roles, current-source context and recorded pre-future seals were checked. These are implemented audit checks, not a proof against every unimplemented leakage route. The original Bitbrains input SHA-256 is `11313f528a0cbcbe57e63162f8ae5a41a9c7e7c1a79872e294ff3c5bbaa2e671`.

Public records: `results/current/audit/workflow_summary.json`, `complete_run_audit.json`, `run_context.json`, and `audit/current_run/workflow_acceptance_review.json`. The independently indexed execution evidence retains the complete two generated scientific work trees and emitted models/predictions, as well as the relevant original failure and download-retry records. Archive/part/member integrity and publication verification have separate receipts; execution completion alone does not certify a backup.

## Independent saved-result verification

`audit/current_run/independent_prediction_metrics.json` independently recomputes metrics from saved prediction arrays without calling production metric functions. All six prediction groups passed: core 288, all-bank 288, baseline 240, B 120, A1 120, and A2/A3/A4 120 tasks. All five summary groups passed: unified 150 rows (including 16 legitimate infeasible rows), external 33, B 6, A1 36 and A2/A3/A4 12. No metric discrepancies were found at rtol `1e-6`, atol `1e-11`. This is independent calculation, not another training experiment.

`audit/current_run/current_vs_prior.json` compares this computation with the previous separately executed fresh run preserved in its immutable evidence archive. All 45 comparison groups have complete coverage; 150 scientific source/protocol files agree. Final selected parameters, outer/scored calibration outputs, deployment selections, raw/summarized evaluation metrics, diagnostics and publication data agree within tolerance.

The complete internal calibration-search group **does not match**: candidate enumeration, repairs, regions and related records differ, and differences are not exclusively metadata. Five internal TargetBlindPair/IsotropicPair subset winners contain 10 differing alpha/pair values. Other internal candidate alpha/ABC/stationary fields also differ. Those five branch winners do not change the final adopted four configurations, target choices or evaluated metrics. The full comparison remains `COMPARISON_COMPLETE_WITH_DIFFERENCES`. We do not claim every optimization trace is identical, nor that these checks constitute an independent implementation of the whole method.

## Historical numerical agreement — differences retained

The original strict comparison remains `DIFFERENCES_REQUIRE_REVIEW` at rtol `1e-6`, atol `1e-11`. Task scores, summary CSVs, diagnostic and sensitivity residuals remain available in `results/current/audit/comparison/published_comparison.json`; no thresholds or archived values were changed to force a pass.

The original publication review remains `PUBLICATION_REVIEW_REQUIRED`. Its remaining display discrepancy is an Azure gain on a three-decimal rounding boundary: historical `29.103500846146023` versus current `29.103497939580148`. The review's 24 ranking checks and 62 compared groups retained their recorded directions, interval signs and center counts. This limited finding does not erase the full-precision differences or certify unexamined claims.

The current manuscript was then reviewed against the adopted records: the corrected 151-item claim catalogue has 120 unchanged displays, 21 required value/context updates and 10 explicit manual items. The updates and manual wording decisions were integrated. In particular, validation-window sensitivity is attributed to the combined selection/adaptation process, and the unsupported standalone routing maximum-absolute-deviation figure was removed. Main conclusions were not strengthened to conceal residuals.

Two apparent changes were audit-mapping errors, not experimental changes. The direct-margin CI retains its original 10,000 draws/seed 4319 and remains `1.07% [0.35%, 3.35%]`; 3.59 arose from incorrectly applying the different R117 main CI configuration. UFCG retains the mean per-deployment relative MSE increase `7.50%`; the pooled mean ratio is a different `7.45%` estimand. See `audit/current_run/audit_mapping_corrections.json` and `direct_margin_ci.json`. Earlier audit reports remain preserved.

## Replay verified and manuscript integration

The actual current-data rendering completed: all 26 numeric/derived-data checks passed (seven PDF number sequences, sixteen table/text sequences and three derived CSV hashes). All seven figures passed visual review; the vector PDFs have no embedded image objects. This current-data result is distinct from the earlier historical-fixture renderer test.

The article and supplement were integrated and recompiled successfully. Both have zero compilation errors, overfull boxes, undefined references and missing glyphs. The remaining warnings are disabled optional epstopdf shell escape and one underfull bibliography box. The CAS author information is retained. Public evidence: `audit/current_run/current_render_validation.json`, `current_render_visual_review.json`, `manuscript_integration.json`, `manuscript_compile.json`, and `manuscript_visual_review.json`.

Formal public CLI acceptance completed in an isolated VM integration directory. The default current-baseline `verify`, clean-output `all`, and explicit source-run comparator all exited 0. Current replay passed 26/26 checks (`CURRENT_REPLAY_CONSISTENCY_PASS`); the source-run comparison passed 18/18 (`SOURCE_RUN_CONSISTENCY_PASS`, `same_source_run`, independent=false). Both bind to the baseline manifest above and the recorded source invocation. The original source run and baseline remained unchanged. See `audit/current_run/current_replay_comparison.json`, `source_run_current_comparison.json` and `CURRENT_INTEGRATION_VALIDATION.json`.

This CLI check used real copies of the original package files plus the exact current executable and baseline additions; it reused the tested VM numerical environment. Final documentation and newly compiled PDFs were integrated separately. Final full-ZIP extraction/integrity checks and anonymous-download checks are separate external acceptance steps; this CLI result does not certify a later asset upload.

The comparator labels retain their distinct meanings: `CURRENT_REPLAY_CONSISTENCY_PASS` is figure/table regeneration from adopted records; `SOURCE_RUN_CONSISTENCY_PASS` compares the originating run to its copied baseline; `NEW_RUN_NUMERICAL_AGREEMENT` requires another completed invocation. A source-run check is not a second full retraining. The separate earlier fresh-run comparison supplies the cross-run evidence described above.

## Not run / not claimed

- Provider-level re-ingestion of original Azure/UFCG source archives; declared frozen carriers are used.
- Re-clustering fixed representative-window indices/weights as newly acquired inputs. The short-validation diagnostic retains its own original live-clustering protocol.
- Historical exploratory methods absent from the current article.
- Fresh operating-system/driver installation, exclusive GPU timing or validation on every machine.
- Exact equality of all tensors, search traces, timing measurements or PDF metadata across hardware/software.
- Verified source export for every method diagram. Four original Draw.io files are recovered; Figure 3 has older wording and no confirmed Figure S1 Draw.io or complete final five-figure export chain is supplied.
- Optimizer states or intermediate checkpoints never emitted by the original recipe.
- Additional independent retraining merely from adoption, replay, packaging or manuscript consistency checks.

Publication/anonymous-download acceptance is recorded **outside** the immutable packages, against their actual final checksums. This document records the provided content and completed local/VM evidence; it is not an upload receipt. No further full retraining is required merely to compile, replay, compare existing complete results or package the release.
