# MSA-DTI v1.4.0 readout enumeration

The default fit uses msa_dti_v13/adaptation.py. The old module is retained byte for byte as adaptation_reference.py. The independent timing path uses the reference module for all three selectors to match Table 3. The default fit command and the FullAdaptation arm in a newly prepared training tree use the compact generator. Separate training controls retain the original grid. Use a new output directory for each version. Old training workspaces do not acquire these changes on resume.

The initial validation choice still covers 22 configurations. For each output row, the subsequent search skips 64 repeated direct endpoints and 72 decompositions with t and gamma both 0.5 on each of three backbones. The direct family precedes the decomposition family. All retained candidates keep their relative order. The 161 extra configurations on the original backbone remain intact. This reduces the total from 2,945 to 2,537 per output. It is a partial elimination of repeated formulas. The grid guard rejects other values.

## Recheck

Use the CPU environment from README.md and keep assertions enabled. From the package root run

    python -B verify/compare_menu.py

This runs three self-contained fixtures. To recover the study prefixes use the provider archive and a new directory. The first command below also fits models and scores future data. Only prefix.bin files are read by the second command.

    python -B run_models.py --stage all --workers 1 --bitbrains /data/fastStorage.zip --out rerun/prefixes
    python -B verify/compare_menu.py --prefix-root rerun/prefixes --workers 4

The second command checks the prefix hashes in verification/compact/tasks.json. Its comparisons fix the published architecture choices, fit one common starting state for each task and architecture, and evaluate both implementations on independently initialized copies of that state. The file build/compact/comparison.json contains both results. The included verification/compact/comparison.json was generated on Windows with Python 3.13.5, NumPy 2.1.3 and PyTorch 2.13.0+cu126 on CPU, using one thread per worker. It covers 179 Bitbrains E, 232 Azure and 93 UFCG fits across 864 budget decisions. Every fitted model agreed in branch losses, selected backbone, winning action names and deployed tensor hash. Row indices change when candidates are skipped.

The earlier full-grid coefficient audit in alias_by_branch.csv records 2 endpoint and 39 decomposition differences in 205,632 single-precision comparisons. To inspect the test logic, alias_map.py maps labels from the reference generator to their algebraic counterparts and compares the float32 bit patterns. Alias counts are from the reference enumeration. Comparison of deployed results is a distinct test. There is no general bitwise guarantee for new inputs, hardware or control arms. These checks do not replace archived measurements, retrain the bank or establish a timing gain for the compact implementation.

## Supplementary tables in v1.4.0

| Table | Subject |
|---|---|
| Table S1 | Task windows and decision times |
| Table S2 | Retained source checkpoints and screening wins |
| Table S3 | One-step historical calibration settings |
| Table S4 | Bitbrains E across three budgets |
| Table S5 | Azure across three budgets |
| Table S6 | Selection and adaptation on Bitbrains E and Azure |
| Table S7 | Azure ablation |
| Table S8 | Historical pool size |
| Table S9 | Individual deployment limits |
| Table S10 | Routing fidelity and channel selection controls |
| Table S11 | Selection and adaptation on UFCG |

Section S5 compares the two selection paths. Its paired replay covers 720 deployments. The reduced enumeration check in Section S3 covers 504 distinct fits across 864 deployments. Section S7 describes the original measurements reported in Table 3 of the article.
