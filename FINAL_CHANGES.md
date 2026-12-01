# Final changes

The release keeps the existing v1.1 identifier and the author-confirmed scientific
manuscript. Prior release assets and the original frozen archives are preserved.

- Added the complete current-paper training/evaluation entry, pinned GPU environment,
  verified provider downloader and recovered original numerical implementations.
- Regenerated source models, current-paper baselines, screening, responses, calibration,
  target predictions, diagnostics, statistics, experimental figures and hardware measurements.
- Restored the original NAS target backend/RNG progression, LEAD's recorded cache-miss
  execution branch, R63 causal-input precision (including its timing use), and the original
  lexicographic sensitivity sampling order. These repair the ports to the original contracts;
  seeds, hyperparameters, scientific definitions and frozen values were not changed.
- Added strict comparisons, explicit residual diagnostics, separate printed-value/ranking/CI
  review, complete coverage/hash auditing and independently verifiable evidence ZIP parts.
- Aligned fixed table captions, placement and terminology with the confirmed manuscript.
  Computed result cells and all seven fresh PDFs are unchanged. The auxiliary rounding
  difference and the original failed presentation checks remain explicitly recorded.
- Preserved nonzero failures and earlier attempts. Computational completion and numerical
  equivalence remain separate; no failed strict comparison is relabeled as a pass.
- Updated README/status/release notes and only the necessary Data Availability text.
  Existing Figure 6 readability improvements, Figure 8/9 terminology/layout approvals and
  the minimal CAS front-matter repair are retained. Article conclusions and statistics are unchanged.
- Kept the repaired A55 public entry. Original stale A22 evidence bytes and historical
  schema identifiers remain intact as provenance, not as active display labels.

See FINAL_REPRODUCTION_STATUS.md for actual scope and remaining numerical differences.
The SHA manifest covers shipped files; audit/FROZEN_INPUTS.json lists 9,885 immutable
input/evidence files. Full raw historical caches are not all supplied; the separate
fresh-run evidence assets contain this verification run's complete current output trees.
