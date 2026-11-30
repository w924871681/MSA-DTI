# Archived UFCG / Rnd6 prospective evidence

This directory is a read-only copy of the original R119 prospective records and
the R99/R64/R78 seals that precede it.  It does not contain a new run, a new
deployment, a retuned method, or a new future evaluation.

## Chain of custody (original timestamps)

| Step | Original UTC | Record |
|---|---|---|
| R64 decision seal | 2026-11-20T17:12:36Z | `P0/r64_decision_seal.json` (`R64_future_seen=false`, `new_R62_R63_dev_seen=false`) |
| R78 reserve audit | 2026-11-22T06:45:21Z | `P0/r78_qualification_seal.json` (6 reserve IDs; `strict_new_project_wide_n=0`) |
| R99 administrative roster | 2026-11-22T18:27:22Z | `R99/roster_receipt.json` (`workload_files_opened=0`, `outcomes_read=0`) |
| R99 calendar | 2026-11-22T18:32:20Z | `R99/calendar_receipt.json` (`workload_bytes_requested=0`, `target_evaluations=0`) |
| R99 task clock | 2026-11-22T19:33:39Z | `R99/task_clock_seal.json` (27 projects/108 HK/324 deployments; `observed_prefixes=0`, `external_outcomes_opened=0`) |
| R119 first utilization download | 2026-11-23T08:21:50Z | `R119/outputs/ufcg_prepare_receipt.json` (12 projects/48 tasks eligible) |
| R119 prefix seal | 2026-11-23T09:06:44Z | `R119/outputs/prefix_seal.json` (`future_seen=false`, 72 task manifests: 48 UFCG + 24 Rnd6) |
| R119 one evaluation | after the seal | `R119/outputs/master.log`, `summary119.json` |

The provider archive is the Mendeley Data V2 archive
`10.17632/trvb5k4x5m.2`; the publisher archive SHA-256 is
`4994783a5e0cfa204273083060b4895ae4ba50ba1d24e99920fd0f68bc2cd976`
and the first-ever utilization download is recorded only after the R99 seals.

## Independent audit result

Run:

```bash
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 python -B \
  code/original_evidence/audit_ufcg_prospective.py \
  --root original_evidence/UFCG \
  --out logs/ufcg_prospective_audit.json
```

Result from the closeout run: **PARTIAL** (all executed checks PASS; model-state
hash values are BLOCKED because the task manifests are absent).

| Check | Status | Result |
|---|---|---|
| Hash chain | PASS | `run119.py` and `protocol.md` match the seal; seal file SHA `6a300c86...` and summary SHA `3359c6a2...` match `master.log`; prepare archive equals roster publisher SHA |
| Chronology | PASS | R64 → R78 → R99 roster → calendar → task clock → R119 prepare → prefix seal |
| Prefix seal | PASS | `future_seen=false`; 72 entries, exactly 48 `ufcg` + 24 `rnd6`; all keys are `task_meta.json`; no future path |
| Counts | PASS | 108 scheduled UFCG rows with 48 eligible; 24 Rnd6; 216 deployments (72 tasks × 3 budgets); 84 comparison rows |
| Once/zero-tuning | PASS | one `EVALUATION COMPLETE` line; future load is preceded by the task-manifest hash check; no optimizer in the future worker; R64/R78 seals state no future/dev exposure |

## BLOCKED: per-model state hashes

The R119 seal does not contain the per-model state hashes directly.  It hashes
each `outputs/prefix_tasks/<cohort>/<slug>/task_meta.json`; each task manifest
contains `source_sha`, `u50_sha`, `base_sha`, `base_tensor_sha`, `r64_sha` and
routed `state_sha` fields, and the future worker recomputes them before loading a
future carrier.  The `prefix_tasks/` directory and the `.pt`/`.npz` carriers
remained on the remote GPU VM; they are not in this archive.  Therefore the
state-hash *values* cannot be recomputed here and are marked
`BLOCKED_MISSING_TASK_META`.  No substitute hashes are generated.

## Boundary and caveats

- **Grade B, not Grade A.**  The R99/R119 seal chain is complete and chronological,
  and the downstream tables are archived, but the raw task manifests/weight
  carriers are remote.  Offline bit-exact forward re-execution is not possible
  from this package.
- **Rnd6 is a same-archive reserve, not an external acquisition.**  R78 records
  `strict_new_project_wide_n=0`: the six VMs had no traceable modeling use and no
  exact August overlap, but prior structural/legality checks across the full Rnd
  archive mean the strict qualification count is zero.  The six IDs are
  `491, 492, 494, 496, 497, 499`.
- **R119 prepare log** contains `WARN: rnd.zip not found on VM1; skipping Rnd 6-VM
  prep`.  The Rnd6 task table in the seal still reports 24/24 eligible, so the
  Rnd6 prep must have been executed separately; this package preserves the warning
  rather than silently removing it.
- The seal is an operational record, not a cryptographic proof that no other
  process read the future.  The code-order check and the single evaluation line
  are supporting evidence, not a formal non-interference proof.
- The archived R119/UFCG data and Rnd6 data were already exposed in the original
  project.  Nothing here is a new independent holdout or a new result.

## Files

- `R119/`: README, protocol, `run119.py`, `prepare_ufcg119.py`, transport, seal,
  prepare receipt, summary, deployment/future tables, case tables, logs.
- `R99/`: administrative roster, calendar, task clock, frozen tasks, sealed
  project/calendar lists, directory and verification records, pre-registration
  protocol notes (renamed to ASCII filenames for portability).
- `P0/`: original prospective evidence report, development freeze timeline,
  P0 verdict table, and the R44/R64/R78 seals.