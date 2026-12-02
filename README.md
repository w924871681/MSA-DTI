# MSA-DTI final reproduction package

This package accompanies *Response-Guided Model Selection and Structure-Preserving Adaptation for Few-Shot Digital Twin Instantiation*. It provides the current article, supplement, fixed experimental inputs, complete current-paper training/evaluation entry, adopted current results, and separate replay and verification tools.

The release identifier remains **v1.1**. Use [MSA-DTI_final_reproduction.zip](https://github.com/w924871681/MSA-DTI/releases/download/v1.1/MSA-DTI_final_reproduction.zip) on the [v1.1 release page](https://github.com/w924871681/MSA-DTI/releases/tag/v1.1). The content is identified by the commit and SHA-256 manifests, not by a new version number. `README.md` and `FINAL_RELEASE_README.md` contain the same recommended instructions.

The complete 50-stage workflow finished in one clean VM invocation, `ba2411e46fd2416ab5e89abb571e784d`. It ended with **COMPLETED_WITH_DIFFERENCES, exit 2**: computation and coverage completed, while historical strict comparisons remain false and are preserved. Reviewed current results are adopted as `MSA-DTI_current_20261203_ba2411e4`. Independent saved-prediction metric checks passed all 11 declared groups. This is fixed-input retraining and evaluation, not provider-level data acquisition or a promise of identical results on arbitrary hardware. Read [FINAL_REPRODUCTION_STATUS.md](FINAL_REPRODUCTION_STATUS.md) for the complete distinction.

## Package contents

| Path | Contents |
|---|---|
| `manuscript/latex/` | Authoritative article/supplement sources, compiled `main.pdf` and `supplementary.pdf`, final figures and tables |
| `results/current/` | Adopted current data, parameters, figures, tables and original run receipts; `BASELINE_MANIFEST.json` binds their hashes and originating run |
| `release_current/` | Recommended current-result replay, comparison and vector rendering tools |
| `code/` | Full training/evaluation workflow, selection/adaptation algorithms, original statistical definitions, protocols and historical fixtures |
| `paper_figures/`, `src/plot_fig6_readability.py` | Figure builders, fonts/licenses and original plotting provenance; the current renderer supplies the adopted inputs |
| `artwork_source/method_figures/` | Four recovered original V3 Draw.io sources and the separately labeled historical Figure 3 PDF; consult its provenance README |
| `diagnostics/`, `evidence/`, `original_evidence/` | Frozen inputs, recovered original sources, historical evidence, seals and prior failure records |
| `audit/current_run/` | Current verification, independent metric/cross-run checks, claim review, rendering and compilation evidence; see `ARTIFACT_INDEX.json` |
| `environment/`, `code/requirements-retraining.txt` | Historical environment descriptions and the pinned runtime used for current training/rendering |
| `SHA256SUMS` | Shipped-file manifest; generated `work/` outputs are outside the clean package |

For complete emitted training outputs, download `MSA-DTI_FRESH_RUN_EVIDENCE_INDEX.json` and **every** ZIP part it lists from the same release. These independent ZIP archives are separate from the clean runnable package. Verify them before extracting into a separate evidence directory:

```sh
python -B code/verify_fresh_run_evidence.py --index /downloads/MSA-DTI_FRESH_RUN_EVIDENCE_INDEX.json
```

Do not extract archived completed `work/` trees over a new training directory. Historical local paths inside receipts are provenance, not runtime dependencies. The public entry points resolve paths within this package or use explicit input arguments.

## Recommended entry points

Run from the extracted package root. Follow [FULL_RETRAINING.md](FULL_RETRAINING.md) to install the tested Linux Python 3.12.3 / PyTorch 2.5.1+cu121 environment, `code/requirements-retraining.txt`, and the separate cuBLAS 12.4.5.8 runtime. The same numerical/plotting environment is the recommended current replay environment; `environment/requirements-figures.txt` describes an older figure environment, not the current tested renderer stack.

### Verify and replay adopted current results

```sh
.venv-retraining/bin/python -B code/verification/verify_release.py
.venv-retraining/bin/python -B release_current/reproduce.py verify
.venv-retraining/bin/python -B release_current/reproduce.py all --output-dir work/current_replay
```

The output directory must not already exist. This route verifies the adopted manifest, regenerates Figures 5–10 and S3 plus their tables, and compares their values with the adopted baseline. It does not train. The formal current CLI was tested in an isolated VM integration directory: verify/all/source-run comparison each exited 0, with 26 replay checks and 18 same-source-run checks passing. This is separate from the 50-stage fresh computation. It refuses a missing or inconsistent baseline and never silently switches to historical data. The final comparison is written to `work/current_replay/audit/current_replay_comparison.json`. Rechecking an existing replay uses `release_current/reproduce.py verify-figures --output-dir work/current_replay`.

Method Figures 1–4 and S1 are supplied as final vector PDFs. Four original V3 Draw.io sources are available; Figure 3's recovered source has older wording, and no verified complete export chain or `figS_bank.drawio` is claimed. The experimental replay does not regenerate these method diagrams.

### Train and evaluate anew, then compare current results

After obtaining the verified Bitbrains input and runtime as documented in `FULL_RETRAINING.md`, use this Bash example. It explicitly permits a **completed** historical-difference exit before the separate current comparison:

```sh
.venv-retraining/bin/python -B code/download_bitbrains.py --output inputs/fastStorage.zip
run_code=0
.venv-retraining/bin/python -B code/retrain_paper.py \
  --bitbrains "$PWD/inputs/fastStorage.zip" \
  --cublas-dir "$PWD/.runtime-cublas124/nvidia/cublas/lib" \
  --gpus 0,1,2,3 || run_code=$?
case "$run_code" in
  0|2) ;;
  *) exit "$run_code" ;;
esac
.venv-retraining/bin/python -B release_current/compare_current.py \
  --mode run --candidate-dir "$PWD/work/full_retraining" \
  --output "$PWD/work/current_run_comparison.json"
```

The run comparator requires complete, consistent 50-stage/context receipts; an argument error returning 2 cannot masquerade as completed computation. `retrain_paper.py` continues through figures and audits after valid historical comparison differences. Missing/malformed reports, operational failures or incomplete coverage remain fatal. Do not restart training merely because the completed historical comparison returns 2.

The separate current comparator uses `abs(candidate-reference) <= 1e-11 + 1e-6*abs(reference)`. `NEW_RUN_NUMERICAL_AGREEMENT` applies to a distinct completed invocation. `SOURCE_RUN_CONSISTENCY_PASS` checks the adopted source run against its own baseline and is not another independent retraining. `CURRENT_REPLAY_CONSISTENCY_PASS` concerns figure/table replay. None of these labels rewrites the original historical comparison status. Comparison exit 0 passes its stated scope, 2 records numerical differences, and 1 indicates failed prerequisites or exceptions.

### Historical regressions and A55 compatibility

```sh
.venv-retraining/bin/python -B release_current/reproduce.py verify --historical \
  --output-dir work/historical_checks --verification-device cpu
```

This explicitly checks frozen scientific fixtures, supplementary diagnostics and screening. It does not validate the revised manuscript or render historical figures. Its tier report can be `PARTIAL`; inspect it rather than treating every zero subprocess result as complete coverage. The original `code/reproduce.py` retains its historical meaning; it is not the recommended current publication replay. `code/train.py paper` trains source models only and does not replace the complete workflow.

The public A55 screening helper reads the sealed A-stage selection and verifies its source-checkpoint hashes against the resource profiles. It uses bundled relative paths, with no historical private-path dependency or unverified static-reference fallback. A55 is the recorded screening comparator, not an additional fixed reference model required by the proposed deployment selector.

## Results and boundaries

The current article uses the reviewed current baseline. Original frozen inputs, historical reference results and their failed strict comparison reports remain unchanged. Cross-run checks of two distinct fresh computations found matching final selected parameters, deployment choices, metrics and publication data within the declared tolerance. Some internal calibration-search records differ, including five internal ablation-subset winners; the report does not claim bitwise equality of all traces.

Main paired CIs retain 4,000 draws/seed 20261123; the direct-margin gate retains its original R44 10,000 draws/seed 4319; routing controls retain 10,000 multinomial draws/seed 62011. UFCG's 7.50% is the mean per-deployment relative MSE increase, not the distinct pooled mean ratio. Shared-machine timing is reported as measured, without exclusive-GPU or cross-hardware equality claims.

The clean package excludes bulky generated work trees, which belong in the separately indexed execution evidence. Preserve those trees, emitted checkpoints/predictions, seeds, seals, logs, failed attempts and runtime records. No claim is made to provide optimizer states that the original recipe never emitted. Provider-level Azure/UFCG ingestion and reclustering the fixed representative sampling inputs were not rerun. See the status report for all exclusions.

## Availability and license

The [repository](https://github.com/w924871681/MSA-DTI) and its v1.1 release are the stable distribution locations. The runnable ZIP, LaTeX ZIP, PDFs and evidence parts are identified by deliverable checksums. Publication and anonymous-download verification are recorded outside these immutable ZIPs, avoiding a self-referential rebuild solely to embed an upload receipt.

Code uses the included MIT `LICENSE`; original data-provider terms and font licenses continue to apply. Bitbrains is obtained from GWA-T-12 with its required citation. Azure/UFCG frozen carriers retain their source citations and terms. No new release version or parallel final package is introduced.
