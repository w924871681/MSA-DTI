# MSA-DTI v1.2

Code, fixed experimental inputs, adopted result records and manuscript sources for **Response-Guided Model Selection and Structure-Preserving Adaptation for Few-Shot Digital Twin Instantiation**.

The current public release is **v1.2**. Its adopted-baseline inventory binds 94 scientific result and publication records, the plotting sources and the complete 36-file manuscript. The publication version is separate from the identity of the recorded experimental invocation.

Read **[FINAL_REPRODUCTION_GUIDE.md](FINAL_REPRODUCTION_GUIDE.md)** for directory layout, environments, data acquisition and licenses, full training, experimental plotting, method-diagram sources and integrity checks.

- Current article and supplement: `manuscript/latex/main.pdf`, `manuscript/latex/supplementary.pdf`; complete 36-file LaTeX project in the same directory.
- Full fixed-input workflow: `FULL_RETRAINING.md`, then `code/retrain_paper.py`.
- Current experimental figures and tables: `python -B release_current/reproduce.py all --output-dir work/current_replay` in the plotting environment.
- Current Figure 1–4 sources: `artwork_source/fig1_to_fig4/`; final PDFs in the manuscript.
- File integrity: `python -B code/verification/verify_release.py` and `python -B release_current/reproduce.py verify`.

The adopted baseline is identified in `PUBLIC_BASELINE_MANIFEST.json`, with an identical runtime copy at `results/current/BASELINE_MANIFEST.json`. Replay uses saved records; it is not independent retraining. New outputs must use a separate `work/` directory. Input-provider and third-party license terms continue to apply.
