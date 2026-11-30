# Supplementary diagnostics for MSA-DTI v1.1

Run from the release root.

~~~sh
python diagnostics/reproduce.py
~~~

The script recomputes the published §S6/§S7 statistics from frozen task-level outcomes and verifies coverage, eligible windows, decision matches, and paired comparisons. It writes work/diagnostics/supplementary_checks.json. The protocol documents the runtime, settings, controls, observable windows, and SHA-256 provenance of the closure records.

| Diagnostic | Evidence |
| --- | --- |
| A, §S6 | A_TASK_RESULTS.csv.gz and A_SUMMARY.csv hold 6,120 rows and 98 paired summaries. The short validation arms keep the original decision time. The full-prefix SGD and higher-budget Adam controls, causal regressions, and support-recency comparison are retained. |
| B, §S6 | B_TASK_RESULTS.csv, B_SUMMARY.csv, and B_PAIRED_COMPARISONS.csv hold the fixed-architecture 0.01/0.02 SGD comparison and the early-stopping controls. |
| D, §S1 and §S6 | D_SUPPORT_CHRONOLOGY.csv gives exact window indices. D_UFCG_ROUTING.csv matches retained forecasts to the 144 deployments. D_UFCG_ROUTING_SUMMARY.csv gives the six high-load cases. The reported 7.50% is the mean of the six deployment-level percentage changes. The ratio of pooled mean errors gives 7.45%. UFCG physical forward error is unavailable in the retained artifacts. |
| C, §S7 | C_TIMING_CASES.csv, C_TIMING_RAW.csv, and C_TIMING_SUMMARY.csv hold the isolated RTX 3060 Laptop GPU results. C_ZERO256_RAW.csv contains the 256-window remeasurement. C_FROZEN_SELECTORS.csv is the archived choice ledger. The three-budget wall clock includes real decisions on an already loaded and warmed system. |

The checks reproduce manuscript summaries from the actual diagnostic records. They do not fit source models or benchmark the current device. GPU wall-clock measurements depend on the original device and execution environment. The raw paired losses and timings retain unfavorable cases.

