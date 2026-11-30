# Final changes

Date: 2026-12-01. Output name: `MSA-DTI_final_reproduction`. No new scientific results or historical archive overwrite. At the author’s explicit request, GitHub v1.1 keeps its version identifier while its current source, release attachments and description are updated after validation; previous v1.1 materials were backed up.

| File or area | Change |
|---|---|
| `code/screening.py` | New public helper derived from the original aggregator. Reads the sealed A-stage reference, verifies run/source hashes, and requires full equality with both frozen bank JSONs. All other aggregation operations are unchanged. |
| `code/tests/test_screening_reference.py` | Four regression tests for A55 selection and rejection of missing/tampered reference evidence. |
| `code/reproduce.py` | Includes screening replay in the recommended verification/all entry. |
| `paper_figures/render_figures.py` | Adds the final Figure 6 adapter after the formal builders, preventing the old Figure 6 style from becoming the public output. |
| `src/plot_fig6_readability.py` | Carries forward the approved readability adapter with exact numerical-artist comparison. |
| `code/plotting/generate_paper_assets.py` | Synchronizes Table 1 generation with the unchanged author-confirmed eight-row layout; no cohort counts or scientific values change. |
| `code/verification/verify_publication.py` | Uses the final main/supplementary PDFs, current page counts and repository link instead of historical V3 fixtures; independently checks cohort/task counts against frozen manifests. |
| `code/tests/audit_c03_c04.py` | Removes author-machine default paths; optional historical diagnostics remain explicitly bounded. |
| `code/validate_public.py`, `code/verification/verify_release.py` | Public orchestration with per-command results and standard-library SHA verification. |
| `manuscript/latex/main.tex` | Only Data Availability and its bibliography entry updated; final terminology retained. The approved front-matter patch remains intact. |
| `manuscript/latex/supplementary.tex` | Adds a short matching availability paragraph; unrelated scientific text/tables unchanged. |
| `manuscript/latex/figures/`, `paper_figures/reference/figures/` | Uses the author-confirmed final figure PDFs, all unchanged from the cumulative baseline. |
| Documentation/environment/audit | One recommended entry, explicit replay/retraining limits, pinned environment files, draft release notes, immutable-input manifest and execution logs. |

Source baseline: `MSA_DTI_FRONTMATTER_FIX_20261201/latex` for the manuscript, the audited R470 candidate for reproduction code, and the approved Figure 6/8/9 workspaces for plotting. Local absolute input origins and original archives are retained in the necessary source backup outside the public package.

The 9,885 protected input/evidence files remain byte-identical. Original A22 protocol bytes and legacy data schema identifiers (`EarlyAdapt`, `early_state_selection_normalized_risk`) are retained for integrity; active paper/display terminology uses backbone state selection. Historical evidence remains clearly marked rather than rewritten to conceal old labels or failed attempts.

The final workspace contains one public package, final release artifacts/documents and one necessary source-backup directory. Unneeded compilation caches, stale figure hash lists, interim exports and the duplicate transport ZIP are removed only from this new workspace after validation. Older archives/workspaces are retained; the author-authorized v1.1 in-place refresh is documented above. Essential duplicate input paths used by historical evidence scripts are preserved; they are not competing manuscript versions.
