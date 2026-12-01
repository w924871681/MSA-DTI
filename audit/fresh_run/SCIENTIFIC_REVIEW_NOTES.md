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
