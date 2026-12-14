# MSA-DTI v1.3.6

MSA-DTI v1.3.6 integrates the current study and the archived training foundation in one reproduction ZIP. The paper and supplement update only the release references. Study data, figures, tables and reported results are unchanged.

The package includes the response and probe checks, a CPU path for fitting and scoring all three cohorts, and a separate source-training launcher. The recorded replay reproduces the published statistics. A separate Windows CPU check rescored 864 deployments. Two budget decisions on one Bitbrains task differed from the study. Full-Val on the same CPU stream agreed with both new decisions. The full Linux CUDA training workflow was prepared but not run in this check. See the verification notes for input reuse and numerical differences.

[Start here](https://github.com/w924871681/MSA-DTI/blob/v1.3.6/versions/v1.3.6/README.md) · [Experiment index](https://github.com/w924871681/MSA-DTI/blob/v1.3.6/versions/v1.3.6/EXPERIMENTS.md) · [Verification notes](https://github.com/w924871681/MSA-DTI/blob/v1.3.6/versions/v1.3.6/VERIFICATION.md) · [Checksums](https://github.com/w924871681/MSA-DTI/releases/download/v1.3.6/MSA-DTI_v1.3.6_SHA256SUMS.txt)

## Historical release notes

# MSA-DTI v1.3.5

MSA-DTI v1.3.5 replaces Figure 8 with the output of the published reproduction script. Panel (a) uses the exact resource breakpoints for the feasible counts and the 5-, 10-, and 15-candidate frontiers. The three budget counts remain 10, 17, and 19. Panel (b) retains all 21 selection percentages.

The article and supplement now link to v1.3.5. All other figures, tables, code, model checkpoints, and experimental records are unchanged from v1.3.4.

[Reproduction instructions](https://github.com/w924871681/MSA-DTI/blob/v1.3.5/versions/v1.3.5/README.md) · [Download checksums](https://github.com/w924871681/MSA-DTI/releases/download/v1.3.5/MSA-DTI_v1.3.5_SHA256SUMS.txt)

# MSA-DTI v1.3.4

MSA-DTI v1.3.4 synchronizes the final article, supplement, LaTeX sources, and reproduction package. The article includes the revised wording and final Figures 2–4. The package includes the plotting scripts for these three figures.

The selection and adaptation code, source checkpoints, experimental records, numerical tables, and Figures 5–10 are unchanged from v1.3.3.

[Reproduction instructions](https://github.com/w924871681/MSA-DTI/blob/v1.3.4/versions/v1.3.4/README.md) · [Download checksums](https://github.com/w924871681/MSA-DTI/releases/download/v1.3.4/MSA-DTI_v1.3.4_SHA256SUMS.txt)

# MSA-DTI v1.3.3

The article derives both response probes from the linearized support loss. Proposition 1 quantifies the gap between the optimal linearized losses in the Jacobian row space and along the initial gradient. Proposition 2 establishes that lower-bound screening preserves the initial choice, reachable set, and final selection under fixed shared scales and historical standardization.

The release updates the manuscript and archive references. The selection and adaptation implementations, source checkpoints, experimental records, figures, and numerical tables are unchanged from v1.3.2.

[Reproduction instructions](https://github.com/w924871681/MSA-DTI/blob/v1.3.3/versions/v1.3.3/README.md) · [Download checksums](https://github.com/w924871681/MSA-DTI/releases/download/v1.3.3/MSA-DTI_v1.3.3_SHA256SUMS.txt)

# MSA-DTI v1.3.2

This release aligns the article, supplement, and reproduction package. Figure 8(a) now computes exact counts from the 19 one-step resource profiles on logarithmic axes. The tight, medium, and loose budgets admit 10, 17, and 19 models. Figure 8(b) uses the same 120 Bitbrains E tasks per budget. Figure 10 has additional space for the cohort labels.

The selection and adaptation code, model checkpoints, deployment records, timing measurements, and numerical results are unchanged from v1.3.1. The article clarifies the relation to Reuse-Aware and the two selection paths. The supplement documents the implementation and updated model-bank diagram.

[Reproduction instructions](https://github.com/w924871681/MSA-DTI/blob/v1.3.2/versions/v1.3.2/README.md) · [Download checksums](https://github.com/w924871681/MSA-DTI/releases/download/v1.3.2/MSA-DTI_v1.3.2_SHA256SUMS.txt)

# MSA-DTI v1.3.1

This manuscript revision restores the primary Bitbrains comparison in the abstract, aligns Figure 2 with the two selection rules and labels Figure 4 by training stage. Section 5.1 specifies the horizon assignments, probe budgets and adaptation settings. The supplement describes how the UFCG selections were matched to the recorded evaluations. The v1.3 task records, model checkpoints, result figures and numerical tables are unchanged.

The reproduction package includes the vector diagram generator, the recorded-data workflow and the 34-file LaTeX project. Descriptive names replace internal readout identifiers in the adaptation helper.

[Reproduction instructions](https://github.com/w924871681/MSA-DTI/blob/v1.3.1/versions/v1.3.1/README.md)


# MSA-DTI v1.3

The v1.3 article and supplement document response-guided selection under two deployment limits and structure-preserving adaptation. The reproduction package includes the horizon-specific selectors, 24 four-step UFCG tasks, paired CPU measurements, and the scripts and records for Figures 5–10 and the updated tables.

Download MSA-DTI_LaTeX_v1.3.zip for the 34-file manuscript project or MSA-DTI_Reproduction_v1.3.zip for the code, records, manuscript and compiled PDFs. The two PDFs are also available separately. Verify downloaded files against MSA-DTI_v1.3_SHA256SUMS.txt.

[Reproduction instructions](https://github.com/w924871681/MSA-DTI/blob/v1.3/versions/v1.3/README.md)


# MSA-DTI final reproduction — refreshed v1.1 content

The release identifier remains **v1.1**. This content refresh provides one recommended `MSA-DTI_final_reproduction` package with the current article/supplement, fixed inputs, complete public training/evaluation workflow, adopted current baseline, current vector replay and checksummed execution evidence.

The public total entry completed all 50 stages in one clean VM invocation (`ba2411e46fd2416ab5e89abb571e784d`). Valid historical comparison differences no longer prevent subsequent figures and coverage audits. The final original status remains `COMPLETED_WITH_DIFFERENCES`, exit 2; its strict numerical and historical display reports are retained unchanged.

The adopted baseline is `MSA-DTI_current_20261203_ba2411e4`. Independent saved-prediction calculations passed six task groups and five summary groups. Comparison with a separate earlier fresh computation found matching final choices, metrics and publication data within tolerance; internal calibration-search differences are disclosed. Formal current verify/replay/source-run comparison all exited 0; replay passed 26/26 and same-source-run comparison passed 18/18. Current replay and source-run consistency have separate labels and never count as another full retraining.

The actual current renderer passed 26/26 numeric/derived-data checks and seven visual checks. The updated main article and supplement compile with no errors, overfull boxes, undefined references or missing glyphs. The manuscript uses reviewed current values and shared-machine timing; unsupported attribution/deviation wording was narrowed. Original statistical definitions are preserved, including the gate's 10,000/4319 CI and UFCG's per-deployment 7.50% estimand.

Recommended assets:

- `MSA-DTI_final_reproduction.zip`: clean runnable package and adopted publication records.
- `MSA-DTI_final_LaTeX.zip`: integrated article/supplement project.
- `main.pdf` and `supplementary.pdf`: compiled publication PDFs.
- `MSA-DTI_FRESH_RUN_EVIDENCE_INDEX.json` and every listed independent ZIP part: complete emitted current execution evidence.
- Release README, reproduction status, changes and deliverable checksums.

Follow the README for `release_current/reproduce.py` and `FULL_RETRAINING.md` for a new fixed-input run followed by explicit `compare_current.py --mode run`. The public A55 helper remains bound to its sealed A-stage selection, using package-relative evidence. Frozen input data, scientific definitions and method thresholds were not changed.

Provider-level Azure/UFCG acquisition, reclustering frozen representative inputs, exclusive-device timing, exact equality of every internal trace, and a verified final export chain for all method diagrams are outside the completed scope. Four original V3 Draw.io sources are provided with the Figure 3 wording distinction documented.

Publication and anonymous-download receipts are separate final acceptance artifacts attached to the actual hashes after upload. No new release version is introduced and no earlier failed comparison is hidden or relabeled as a pass.
