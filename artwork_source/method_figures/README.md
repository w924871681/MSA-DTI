# Method artwork and recovered editable sources

This directory supplies four untouched recovered native Draw.io files under `editable/`, the original Figure 3 PDF under `historical/`, and `provenance.json`. Their source-to-PDF export has not been executed or certified.

The current Figures 1, 2 and 4 are byte-identical to the original V3 PDFs that accompanied recovered native Draw.io files. The current Figure 3 uses a later wording variant; its original Draw.io remains useful editable provenance and must be labeled accordingly. Figure S1 is supplied as a final PDF, with no confirmed Draw.io source.

## Recovered native sources

| Source | SHA-256 | Native cells | Interpretation |
|---|---|---:|---|
| `fig1.drawio` | `6558b15128c5318f935e7e00cb1f2f6682489e00aa86151aabaa378cd25bb3ad` | 238 | Original V3 source, co-packaged with the PDF identical to current Figure 1 |
| `fig2.drawio` | `5f586354a3b3f8804bd46eda6fca398ca1033865bfa1d62b8a870a55102c1aae` | 352 | Original V3 source, co-packaged with the PDF identical to current Figure 2 |
| `fig3.drawio` | `6e116c005e00aceed410e174a73197511faa84743c6ef808ac39177c879d3177` | 242 | Original V3 “Feasible Candidates” wording, not the exact current Figure 3 wording |
| `fig4.drawio` | `ce6ec35b92837e34a94e0bc46df87fa7ea25e3a48179e12e0ca74b576b0ce70c` | 71 | Original V3 source, co-packaged with the PDF identical to current Figure 4 |

All four contain native mxGraph cells and zero image cells. Their identities were checked against the existing source manifest and original desktop files. They were inspected as XML; no Draw.io export was executed. Same-package association and matching PDFs establish provenance, not a verified source export pipeline.

## Supplied PDF identities and Figure 3 distinction

| Figure | Current PDF SHA-256 | Size (mm) |
|---|---|---|
| Figure 1 | `234c0cf9ba23bace86a71494d702389f418bd0511a083db390912a117d9d3eb0` | 164 × 94 |
| Figure 2 | `5432a65ec6f06733f7ff6cea8a9848c3d42f74de0bf54110dd446e1063d6f3cb` | 164 × 91 |
| Figure 3, current “Candidate Models” | `63a52bac58c31a09bf98d599aab6c02a57c1560a03c0d7f456c3352de5271834` | 164 × 68 |
| Figure 4 | `d38ad74af230a14abd764b4f9a62f69621e64ce36032660a262d0a3a8b13cd91` | 164 × 58 |
| Figure S1 (`figS_bank.pdf`) | `37fde1c5e8caa37847eb021a1adf28b34f47b3bc967e28b2680f5c877039fa90` | 164.595 × 54.865 |

The original Figure 3 PDF has SHA-256 `86f3d52c26a72d310038023df3c525248c8852b2a9283a90895355f78476d60b` and says “Feasible Candidates”, matching the recovered original Draw.io text. Its byte size, page dimensions and creation metadata are the same as the later PDF, so those properties alone cannot distinguish the variants. Keep the original PDF separately, for example as `fig3_original_v3.pdf`, without replacing `manuscript/latex/figures/fig3.pdf`.

All five current method PDFs have one page and zero embedded image objects. Figures 1, 2, 4 and S1 exactly match the recovered reference PDFs. Figure 3 exactly matches the separately retained submission variant.

## Included provenance

The four original Draw.io files, `historical/fig3_original_v3.pdf`, this explanation and `provenance.json` are listed in the package SHA-256 manifest. The untouched recovery ZIP is retained in the necessary source backup. These artwork files are not dependencies of the statistical figure replay tools.

Original desktop provenance is `MSA-DTI_figures_final/` and its associated ZIP. The read-only recovery copy is `v3_method_figs_export/v3_original/editable/`; its `manifest.json`, `findings.json` and the later `METHOD_ARTWORK_SOURCE_REVIEW.json` retain exact source mappings. Machine-specific original paths are provenance, not required public runtime locations.

Eight related Python files and three earlier SVGs were found in a separate unverified-source collection. They are not all current final drawing generators and should not be copied wholesale into the recommended current rendering route. In particular, `build_method_figs.py` creates an older Figure 4 height, and `patch_fig3.py` is a static provenance candidate for Figure S1 under an old figure number. Neither has been executed to verify the final PDFs in this recovery task. No confirmed `figS_bank.drawio` or complete final five-figure Python generation chain is claimed.

The statistical figure replay in `release_current/render_current.py` remains separate and covers Figures 5–10 and S3. Recovering these editable method sources does not change any experimental input, numeric result or method definition.
