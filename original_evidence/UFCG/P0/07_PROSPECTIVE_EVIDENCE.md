# 07. Prospective Evaluation Evidence & Integrity Audit (P0-15)

> **Audit Scope**: Independent verification of the prospective protocol, pre-download/pre-evaluation seals, objective eligibility filtering, and local artifact completeness for:
> 1. **UFCG OpenStack Private Cloud 2024–2025** (`12` qualifying projects / `48` tasks / `144` deployments, from `27` pre-sealed projects / `108` scheduled tasks);
> 2. **Bitbrains Rnd6 Queue** (`6` VMs / `24` tasks / `72` deployments, isolated in `R78` from `500` Rnd VMs).

---

## 1. Evidence Grading Framework

| Grade | Meaning |
|---|---|
| **Grade A** | Complete unbroken pre-exposure seal chain AND raw serialized checkpoints/prefix carriers present locally for full offline bit-exact PyTorch forward re-execution. |
| **Grade B** | Complete unbroken chronological pre-exposure/pre-evaluation seal receipts, cryptographic SHA-256 manifests, execution logs, and frozen task/deployment tables present locally; raw intermediate `.pt`/`.npz` weight carriers remained on the remote GPU VM (so offline weight-level re-execution is not locally repeatable, while all seal hashes, timestamps, eligibility counts, and downstream aggregations are independently verified). |
| **Grade C** | Partial logs or post-hoc summaries without pre-evaluation timestamped seals. |
| **Grade D** | Evidence of post-hoc peeking, retuning, or missing provenance. |

---

## 2. Cohort 1: UFCG OpenStack Private Cloud 2024–2025 — **Evidence Grade: B**

### Verified Chronological Seal Chain (Zero Pre-Download Leakage)
Every step in the UFCG pipeline has an archived JSON receipt with monotonically increasing UTC timestamps and matching SHA-256 / CRC32 hashes (independently asserted by `audit_verify_p2.py`):

1. **Pre-Download Administrative Roster Seal (`2026-11-22T18:27:22.942229+00:00`, UTC)**
   - File: `R99/provenance/ufcg/roster_receipt.json` (SHA-256 `be787dcf8bfcba1d...`)
   - Source: Mendeley Data DOI `10.17632/trvb5k4x5m.2` (V2, CC BY 4.0; publisher archive SHA-256 `4994783a5e0cfa204273083060b4895ae4ba50ba1d24e99920fd0f68bc2cd976`).
   - Verified fields: `workload_files_opened = 0`, `outcomes_read = 0`, `algorithm_status = "not selected using this dataset"`. Only administrative lifecycle/ownership metadata was accessed via HTTP Range requests.
2. **Pre-Download Multi-Month Calendar Roster Seal (`2026-11-22T18:32:20.131245+00:00`, UTC)**
   - File: `R99/provenance/ufcg/calendar_receipt.json` (SHA-256 `22b566224911d3b1...`)
   - Prespecified 11 monthly intakes → sealed **27 unique UFCG projects / 27 VMs** (`sealed_calendar_projects.csv`).
   - Verified fields: `workload_bytes_requested = 0`, `target_evaluations = 0`.
3. **Pre-Download Task & Cutoff Clock Seal (`2026-11-22T19:33:39.703040+00:00`, UTC)**
   - File: `R99/provenance/ufcg/task_clock_seal.json` (SHA-256 `0dea004c00b48f8b...`)
   - Froze `frozen_tasks.csv` (`expected_projects = 27`, `scheduled_HK = 108`, `scheduled_budget_deployments = 324`).
   - Verified fields: `observed_prefixes = 0`, `external_outcomes_opened = 0`.
4. **First-Ever Utilization Download & Objective Pre-Cutoff Eligibility (`2026-11-23T08:21:50.123139+00:00`, UTC — 12h 48m AFTER task clock seal)**
   - Files: `R119/outputs/ufcg_prepare_receipt.json`, `R119/outputs/prepare.log`, `R119/outputs/ufcg_cases.csv`.
   - Verified `servers_utilization.csv` (`size = 2,011,211,026`, `CRC32 = 2491817987`, `archive_sha = 4994783a...`, `total_rows = 14,739,325`, `kept = 1,078,352` for the 27 sealed VMs; `scale_to_pct = 1.0`, `max = 1324.07%`).
   - **Objective Pre-Cutoff Exclusion Audit**: Of `27` sealed projects (`108` tasks), **15 projects (`60` tasks)** failed objective prefix data validity checks (`40` `SUPPORT_INVALID` due to missing support labels + `20` `MATURE_ENDPOINT_OR_COUNT_INVALID` due to missing mature endpoint at cutoff `T`), leaving **`12` eligible projects / `48` eligible tasks / `144` deployments**. Zero model predictions or future error outcomes were used in eligibility filtering.
5. **Two-Phase Prefix Seal Before Future Unlock (`2026-11-23T09:06:44.543493+00:00`, UTC)**
   - Files: `R119/outputs/prefix_seal.json` (`future_seen = false`, `eligible_tasks = 72` [48 UFCG + 24 Rnd6], hashing all 72 `task_meta.json` decision manifests), `R119/outputs/master.log`.
   - Local SHA-256 of `prefix_seal.json` (`6a300c86125b48893980cfcae10dde6656eea52f883ce25f974d6c1a6163adf6`) matches `master.log` line 2 (`R119 PREFIX SEALED: 72 6a300c86...`) bit-for-bit!
   - Future evaluation executed strictly once (`ALL R119 DONE in 2657.6s`), producing `external_deployments.csv.gz` (SHA-256 `4277d1f4...`) and `summary119.json`.

### Why Grade B (Not Grade A) Locally
- `R119/outputs/prefix_tasks/` (the raw `.pt`/`.npz` model weight files and `task_meta.json` binaries) remained on the remote GPU VM (`r119_local_prefix_tasks_exists = False`) and were not copied to local disk.
- Everything else — pre-download receipts (`R99`), download receipt, case eligibility CSV, `prefix_seal.json`, `master.log`, `prepare.log`, `external_deployments.csv.gz`, `instance_future_metrics.csv.gz`, and `summary119.json` — is archived locally and passes every cryptographic & numerical check. There is **zero evidence of peeking or post-hoc tuning** (indeed, the manuscript candidly reports that on UFCG, `R44` historical bias correction slightly trails target-only `NTK-P + R64`: `0.8299` vs `0.8166`).

---

## 3. Cohort 2: Bitbrains Rnd6 Queue — **Evidence Grade: B (with R78 Provenance Caveat)**

### Verified Execution Seal vs. Pre-R78 Chain-of-Custody Caveat
1. **R119 Evaluation Execution (Sealed Once, Zero Tuning)**:
   - All `6` VMs (`rnd:491, 492, 494, 496, 497, 499`) passed prefix eligibility (`6/6` VMs, `24/24` tasks, `72/72` deployments, `1,342–1,351` val windows, `621–627` future windows).
   - All 24 Rnd6 tasks are included in the exact same `R119/outputs/prefix_seal.json` (`2026-11-23T09:06:44Z`, `future_seen = false`) before future evaluation was unlocked once.
2. **Critical Pre-R78 Provenance Nuance (`R78/recovery/核验结论.md`)**:
   - In `R78` (`2026-11-22`), the author rigorously audited all `500` VMs of `gwa_t_12_rnd.zip` (`SHA-256: d3d9ddeb...`):
     - `448` VMs (`1–448`) excluded conservatively from earlier/other work;
     - `24` VMs (`449–472`) had prefix screening records;
     - `18` VMs (`473–490`) had exact August observation row overlap with `fastStorage`;
     - `4` VMs (`493, 495, 498, 500`) appeared in the recovered Nov-3 70-VM modeling roster;
     - Remaining **6 VMs (`491, 492, 494, 496, 497, 499`)** had **zero traceable modeling use** across 972 archived dialogues and 434,889 VM directories, **zero exact August row overlap** with fastStorage or other Rnd VMs, and **zero prior prediction/future evaluation**.
   - **HOWEVER**, `R78/recovery/核验结论.md` L3 & L42–46 explicitly records an honest epistemic caveat:
     > *"此前针对全库做过结构、合法性和重复轨迹检查，其中包含这六台。这个检查没有产生候选模型的预测和后续评分……六台以‘可追溯实验内无建模使用记录的同来源候选’封存。严格资格确证数为 0。"*
   - In other words, while **UFCG** has an unbroken external pre-download seal proving zero prior access of any kind before `2026-11-23T08:21:50Z`, **Rnd6** is a *same-archive held-out queue with no traceable prior modeling use and sealed once prior to R119 evaluation*, rather than an external dataset with an unbroken acquisition-to-evaluation chain of custody.

### Manuscript Alignment Check
- `main.tex` L407 & L483 ONLY cite **UFCG** as the zero-tuning prospective cohort (Rnd6 does not appear in `main.tex`) — **100% accurate**.
- `supplementary.tex` L23 & L176 group UFCG and Rnd6 together under *"were evaluated strictly once under a zero-tuning prospective protocol in which all candidate selections and adapted network parameters were sealed prior to unlocking future evaluation windows."* While literally true for the R119 execution protocol itself, adding one brief qualifying phrase noting that Rnd6 is a same-archive held-out queue with no traceable prior modeling use (whereas UFCG is a strictly external pre-download-sealed cohort) aligns `supplementary.tex` 100% with `R78`'s own provenance audit (`PASS_CLARIFY`).
