# MSA-DTI final reproduction — v1.1 content refresh

The version stays **v1.1**. This refresh adds the current-paper fresh training/evaluation
workflow, its generated evidence and a documented pinned runtime. It supersedes the
earlier replay-only status; previous v1.1 assets were backed up before replacement.

- Fresh computation: COVERAGE_COMPLETE_NUMERICAL_DIFFERENCES_REMAIN.
- Strict numeric comparison: DIFFERENCES_REQUIRE_REVIEW (rtol=1e-6, atol=1e-11).
- Publication-display review: PUBLICATION_REVIEW_REQUIRED.
- Contextual review: actual non-timing table/figure number sequences match the manuscript;
  one auxiliary three-decimal rounding boundary remains documented.
- Scientific definitions/frozen manuscript results unchanged; detailed residuals and
  unrerun input-preparation steps are disclosed in FINAL_REPRODUCTION_STATUS.md.

Download MSA-DTI_final_reproduction.zip for the clean runnable code, manuscript and
fixed inputs; MSA-DTI_final_LaTeX.zip for the manuscript alone. Download the fresh-run
evidence index and every listed part for the complete generated output trees. Verify
SHA256SUMS.deliverables and use code/verify_fresh_run_evidence.py for member-level checks.
Follow FULL_RETRAINING.md for fresh execution and the README's separate replay commands.

Main and supplementary PDFs compile. The A55 public reference is repaired. No new
research claim, universal hardware equivalence or unqualified bitwise retraining success
is asserted. Keep provider citations and data licenses.
