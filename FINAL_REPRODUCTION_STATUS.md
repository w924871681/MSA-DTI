# Final reproduction status

Date: 2026-12-01 (Asia/Shanghai). Scope: release engineering and verification of frozen MSA-DTI evidence, not a new research experiment. Verification status: VERIFIED within the explicitly bounded scopes below. Complete raw-data-to-paper retraining: **NOT RUN**.

## Material Passport

- Inputs: the audited closeout code/evidence, author-confirmed cumulative manuscript, final Figure 6/8/9 sources and frozen inputs.
- Changes allowed: public-entry engineering, display terminology, Data Availability, compilation and packaging.
- Scientific definitions, normalizations, CI procedures, model definitions and thresholds: unchanged.
- Immutable-file evidence: `audit/FROZEN_INPUTS.json` contains 9,885 byte-preserved inputs/evidence files. Historical archives remain untouched.

## Fully rerun — bounded computations and engineering checks

“Fully rerun” below applies only to the stated computation or fixture, not to the complete research pipeline.

- All 720 public RGMS selection decisions were recomputed from the bundled frozen response cache; the cache itself was not regenerated.
- Three live SPA verification fixtures executed from the frozen initial states, with strict CPU verification required.
- The Azure public example executed one task at all three deployment budgets, using bundled source checkpoints and frozen RGMS responses. Prefix verification, decisions/adaptation, state sealing and future scoring were executed. This is a bounded target-instantiation run, not source or baseline retraining.
- 29 reference/boundary/access tests (4 A55 + 9 selection + 12 access + 4 Azure split), 38 source-checkpoint identity checks and 120 Azure split checks executed.
- Figures 5-10 were rebuilt through the unified public entry; derived tables and manuscript mapping were checked. Local Figure 6/8/9 and Figure 10 outputs are byte-identical to the final supplied PDFs. Figure 7 retains the documented Matplotlib-version rendering tolerance; scientific inputs and displayed results agree.
- Main and supplementary LaTeX each compiled for three passes: 19 and 11 pages; no overfull hbox or unresolved references/citations. The first main page is pixel-identical to the earlier fixed baseline.

## Replay verified — frozen artifacts

- A55 screening: 80 sealed validation/check panels, 3,728 prediction rows, 38 retained source weights and the 19-architecture bank; threshold remains 2. Public output equals both frozen bank JSON files field for field. The comparator is read from the hashed A-stage seal; the original stale static A22 configuration is not edited.
- Frozen evaluation/diagnostic records, normalized risks, plotting inputs, table cells and model/source receipts were checked by the public verification scripts. These steps do not regenerate training trajectories.
- The existing R470 evidence return (including R14/R28/R34 checks, 3,600 baseline deployment replays and historical representative forward checks) is included unchanged in `evidence/`. Those historical results are **not** counted as newly rerun in this final-release check.

## Not run

- Complete source training (66 architectures x two horizons), all adapted-baseline training, complete response-cache generation and all nested calibration optimizations.
- The full 120-task Azure target-instantiation run and a full Bitbrains raw-data target run in this release check; only the explicitly listed example/fixtures executed.
- New timing experiments, matched-learning-rate experiments, independent scientific validation or new data collection.
- A complete fresh-machine installation of the core stack. The VM reused its installed numerical/PyTorch libraries; plotting/PDF environment details and setup failures are recorded. A successful clean-package check does not imply all OS/toolchain installations were tested.
- Editable regeneration of Figures 1-4/S1 from unavailable drawing tools. Final artwork is bundled.
- New scientific validation or a claim of full retraining is not implied by publishing this package. Distribution uses the existing v1.1 release identifier; publication receipts are maintained outside the ZIP to avoid self-referential hashes.

## Actual public check commands and results

The entire package snapshot was extracted in a fresh directory with spaces and Chinese characters on the existing VM. No historical project paths were needed for public input data. Actual absolute commands, return codes, timings and environment are in `audit/public_run/work/public_validation/RESULTS.json` and `ENVIRONMENT.json`.

| Check | Result | Elapsed |
|---|---|---|
| screening_reference_regression | PASS | 0.16 s |
| selection_boundaries | PASS | 0.21 s |
| access_isolation | PASS | 2.17 s |
| azure_physical_split | PASS | 2.22 s |
| source_checkpoint_identity | PASS | 2.32 s |
| azure_split_identity | PASS | 0.56 s |
| recommended_entry | PASS | 30.21 s |
| azure_target_instantiation | PASS | 4.67 s |

Core runtime: `3.12.3 (main, Feb  4 2025, 14:48:35) [GCC 13.3.0]`; `Linux-6.8.0-57-generic-x86_64-with-glibc2.39`. Package versions: `{"PyMuPDF": "1.26.7", "matplotlib": "3.10.9", "numpy": "2.2.6", "pandas": "3.0.3", "scipy": "1.18.1", "torch": "2.5.1+cu121"}`.

## Failures and recovery

The first extraction failed because the VM home filesystem was full. The same transport archive was hash-checked and moved to a separate user-owned runtime filesystem; only this attempt's partial extraction and redundant transport copy were cleaned. No historical experiment files were deleted. The default venv setup then failed because ensurepip was absent; its log is preserved and environment setup was repaired without changing system software. Any later figure/PDF setup notes are recorded in the returned logs. The first public-flow attempt also exposed the missing preliminary SHA manifest and an old merged-row Table 1 renderer. The manifest was supplied, the renderer was aligned to the unchanged author-confirmed table, and its cohort counts were independently checked (including eligible UFCG tasks only). Failed logs are retained in `audit/first_public_run/`; the full repaired public workflow then passed. These failures are not relabeled as successful runs.

## Interpretation limits

No new statistical hypothesis or scientific conclusion was tested here. The integrity review checks file identity and equality under the original deterministic definitions. It does not infer statistical significance, causal validity, generalization, population representativeness, effect-size importance, CI calibration, multiple-testing control, power, or training completeness from a successful artifact replay. Historical statistics retain their original scope and limitations.
