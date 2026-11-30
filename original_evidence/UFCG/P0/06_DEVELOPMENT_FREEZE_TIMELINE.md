# 06. Development Freeze Timeline & Data Role Audit (P0-14)

> **Audit Scope**: Complete chronological reconstruction of `R01–R119` (2026-11-04 through 2026-11-23) from historical round registries (`E:\MSA-DTI\work\实验轮次登记.md`), frozen protocol configs, seal receipts (`seal.json`, `decision_seal.json`, `prefix_seal.json`, `task_clock_seal.json`), and provenance audits (`R50`, `R78`, `R99`, `R117`, `R119`).

---

## 1. Verified Chronological Timeline

| Phase | Dates (UTC / Local) | Rounds / Artifacts | Data Cohorts Accessed | What Was Frozen / Decided | Key Provenance Evidence |
|---|---|---|---|---|---|
| **Stage 0: Source Training & Bank Screening** | 2026-11-04 (original frozen bank) | Original `strong50` source training; Groups A & B screening | Bitbrains Source (20 VMs), Group A (20 VMs), Group B (20 VMs) | 66 architectures trained (50 epochs Adam/MSE) for $H\in\{1,4\}$; A55 selected on Group A; 19-architecture bank frozen via Group B screening. **Never retrained in R01–R119.** | `R78/recovery/remote_proof.json`, `code/data/screening_bank.json`, `code/data/roles.json` |
| **Stage 1: Baseline Migration & Fairness Audit** | 2026-11-15 | `R01–R11` (`R01`, `R06`, `R07`) | Bitbrains C (20), D (20), E (30); Azure V2 (30) | Migrated and audited all external baselines (`Reuse-Aware`, `PAVE`, `T-NAS`, `H-Meta-NAS`, `LEAD (Full-NTK)`, `MeDeT`, `PT-FT`, `Zero-step-Val`, `Full-Val`). Explicitly logged that E & Azure had prior study history and serve as **development evaluation panels**. | `R01/README.md`, `R06/outputs/method_core_audit.json`, `R06/src/build_tables.py:84` |
| **Stage 2: Mechanism 1 Iterative Development** | 2026-11-16 – 2026-11-19 | `R12–R44` (key milestones: `R14`, `R16`, `R28`, `R30`, `R34`, `R36`, `R42`, `R43`, `R44`) | Hyperparameters $(k,\alpha)$ fitted strictly via LOO on **Bitbrains C (20 VMs)**; method variants evaluated on **Bitbrains E (30) + Azure V2 (30)** | Evolved Mechanism 1 from linearized response (`R28`) → Pairwise-KNN (`R36`) → reachable set (`R42`) → pairwise consensus (`R43`) → direct margin guard (`R44`). Frozen `R44` seal: `R44/outputs/seal.json` (`sha256=fd5f2791...`). | `R28–R44` READMEs; `实验轮次登记.md` L9–25; `R44/outputs/seal.json` |
| **Stage 3: M1 Attribution & Independent History Audit** | 2026-11-20 | `R45–R57` (key milestones: `R49`, `R50`) | Bitbrains C, E, Azure V2; metadata-only audit of remaining 1,120 fastStorage VMs | `R49` confirmed `R44` over `R45–R48`. `R50` audited all 1,120 unregistered fastStorage VMs and honestly concluded `0` fastStorage VMs could be guaranteed unexposed — motivating external prospective cohorts. | `R49/README.md`, `R50/README.md` |
| **Stage 4: Mechanism 2 Iterative Development** | 2026-11-20 – 2026-11-21 | `R58–R65` (key milestones: `R58`, `R59`, `R62`, `R63`, `R64`, `R65`) | Preset grids/ridge strengths (not fitted to E/Azure); variants evaluated on **Bitbrains C (20), E (30), Azure V2 (30)** | Evolved Mechanism 2 from early stopping (`R58–R61`) → output calibration (`R62–R63`) → in-architecture single-channel routing (`R64`). Sealed at `2026-11-20T17:12:36Z` (`R64/outputs/decision_seal.json`, `R64_future_seen=false`). `R65` confirmed single-channel `R64` over dual-channel. | `R64/outputs/decision_seal.json`, `第一篇_冻结主线与三条贡献_R44_R64.md` |
| **Stage 5: Post-R64 Exploration & External Cohort Sealing** | 2026-11-21 – 2026-11-22 | `R66–R116` (key provenance milestones: `R78`, `R99`) | Exploration variants tested on C, E, Azure V2 (none replaced `R44+R64`). **Metadata-only** sealing of Rnd6 (`R78`) and UFCG (`R99`). | Retained frozen `R44 + R64` as final method. `R78` isolated 6 Bitbrains Rnd VMs (`qualification_seal.json`, no prediction/future outcomes opened). `R99` sealed 27 UFCG projects / 108 tasks from administrative metadata alone (`2026-11-22T18:27:22Z` → `19:33:39Z`, `workload_files_opened=0`, `external_outcomes_opened=0`). | `R78/recovery/核验结论.md`, `R99/provenance/ufcg/{roster_receipt,calendar_receipt,task_clock_seal}.json` |
| **Stage 6: Final Unified Dev Coupling & Timing** | 2026-11-23 (07:33Z) | `R117`, `R118` | Bitbrains E (30), Azure V2 (30) (720 deployments); 12-case isolated GPU/CPU timing | Re-verified `R44+R64` vs all 7×6 selector×adaptation combinations (`R117/outputs/prefix_seal.json` `2026-11-23T07:33:45Z`, bit-exact alignment to `R64` within `4.97e-14`) and isolated single-center runtime (`R118`). | `R117/README.md`, `R117/outputs/r64_alignment_audit.json`, `R118/README.md` |
| **Stage 7: One-Shot Prospective Confirmation** | 2026-11-23 (08:21Z – 09:51Z) | `R119` | **UFCG 2024–2025** (first-ever download `08:21:50Z`, 12/27 eligible projects, 48 tasks, 144 deployments); **Bitbrains Rnd6** (6 VMs, 24 tasks, 72 deployments) | Zero-tuning, zero-retraining one-shot execution of frozen `R44 + R64` and 7 selectors × 6 adaptation controls. Prefix sealed at `2026-11-23T09:06:44Z` (`future_seen=false`) prior to unlocking future evaluation once (`2657.6 s`). | `R119/outputs/{ufcg_prepare_receipt.json, prefix_seal.json, master.log, prepare.log}` |

---

## 2. Separation of Hyperparameter Calibration vs. Method-Variant Inspection

A key distinction uncovered by the audit is the difference between **numerical hyperparameter fitting** and **iterative architectural/method design selection**:

1. **Hyperparameter Calibration (Strictly Disjoint from E, Azure, UFCG, Rnd6)**:
   - Source weights (19-model bank): trained solely on 20 Bitbrains source VMs, screened on Groups A (20) & B (20).
   - Mechanism 1 hyperparameters $(k, \alpha)$: calibrated strictly via leave-one-center-out (LOO) cross-validation on **Bitbrains Group C (20 VMs)** (`H1/K10: k=1, α=0.324966`; `H1/K20: k=3, α=0.255470`; `H4/K10: k=20, α=0.018671`; `H4/K20: k=1, α=0.410242`).
   - Mechanism 2 settings (`lr=0.02`, 5 checkpoints, scales `{1,5,20,96}`, ridge penalties `0.01 / 1e-6`, grids `Ω, T, Γ`, GRU input scale `0.05`): fixed preset constants never tuned per target platform.
2. **Iterative Method-Design Evaluation (Retrospective on Bitbrains E & Azure V2)**:
   - Across `R01–R116`, the 60 development centers (`Bitbrains E` 30 VMs + `Azure V2` 30 subscriptions) were **repeatedly evaluated** when comparing design iterations (e.g., adopting `R44` over `R30–R43` and `R45–R48`, and adopting `R64` over `R58–R63` and `R65–R116`).
   - Consequently, **Bitbrains E and Azure V2 are retrospective development evaluations**, NOT untouched prospective test sets.

---

## 3. Consistency Check Against V3 Manuscript Claims

| Location | Current V3 Text | Audit Assessment |
|---|---|---|
| `main.tex` L407 | *"Bitbrains E and Azure were also examined during iterative development, whereas UFCG was held out strictly as a zero-tuning prospective cohort whose selections and adapted weights were sealed before future evaluation was unlocked once."* | **ACCURATE** — candidly discloses retrospective development inspection on Bitbrains E and Azure. |
| `main.tex` L483 | *"Azure serves as a cross-platform benchmark also inspected during development, whereas UFCG is a strictly held-out, zero-tuning prospective cohort sealed before future evaluation was unlocked once."* | **ACCURATE** — transparent and honest. |
| `supplementary.tex` L23 | *"Both Bitbrains E and Microsoft Azure Public Dataset V2 (30 subscriptions, 120 tasks per budget) were examined during iterative method development, so their comparisons are retrospective."* | **ACCURATE** — explicitly marks both as retrospective. |
| `supplementary.tex` L49 | *"All algorithmic hyperparameters of MSA-DTI were determined strictly on Bitbrains development groups before evaluating Bitbrains E, Azure Public Dataset V2, UFCG OpenStack 2024--2025, and Bitbrains Rnd6."* | **NEEDS CLARIFICATION (`PASS_CLARIFY`)** — While numerical hyperparameters were indeed fixed on Bitbrains C (or preset) without fitting to E/Azure, phrasing *"before evaluating Bitbrains E, Azure..."* can be misread as claiming E and Azure were never examined during iterative method design, creating mild tension with L23. Aligning L49 to explicitly distinguish hyperparameter calibration (Group C / preset) from retrospective design evaluation on E/Azure (with UFCG and Rnd6 strictly held out until final freeze) resolves this cleanly. |
