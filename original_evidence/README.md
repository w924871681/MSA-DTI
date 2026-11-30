# Original experiment evidence for the R14 / R28 / R34 replay entry

This directory contains read-only copies of the original experiment sources and the
smallest real caches needed to trace response-profile generation and historical
calibration.  It is evidence, not a new experiment, and it does not replace the
frozen paper assets.

## Provenance

| Round | Original project | Copied here | External full archive |
|---|---|---|---|
| R14 | `E:/MSA-DTI/work/20261116_R14_机制一响应匹配实现` | source, protocol, 120 cache metadata JSON files, one complete cache NPZ (`E/vm1009_H1_K10`) | `vm_evidence.tar.gz`; SHA-256 recorded in `EXTERNAL_ARCHIVE_SHA256.txt` |
| R28 | `E:/MSA-DTI/work/20261117_R28_联合有限响应与完整前缀校准` | source, protocol, one E-case response set (19 candidates), calibration crossing case | `vm_results.tar.gz`; SHA-256 recorded in `EXTERNAL_ARCHIVE_SHA256.txt` |
| R34 | `E:/MSA-DTI/work/20261118_R34_成对质量差监督与关系联合估计` | source, protocol, `final_0..3.json`, shard-0 fit JSON/NPZ, selected tables | `vm_results.tar.gz`; SHA-256 recorded in `EXTERNAL_ARCHIVE_SHA256.txt` |

The provider archive used by the response replay is the original
`GWA-T-12 fastStorage.zip`:

```
E:/MSA-DTI/work/downloads/fastStorage.zip
SHA-256 11313f528a0cbcbe57e63162f8ae5a41a9c7e7c1a79872e294ff3c5bbaa2e671
```

It is not copied into this package; the replay accepts `--faststorage PATH` and
checks the archive fingerprint through `code/inputs.py` before reading a prefix.

## Reproduce the local diagnostics

From the package root:

```bash
KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 python -B \
  code/original_evidence/replay_original_evidence.py \
  --faststorage E:/MSA-DTI/work/downloads/fastStorage.zip \
  --out logs/original_evidence_replay.json
```

The run is CPU-only and reads no future target rows.  It reconstructs only the
support/validation prefix of the archived E case (`vm1009_H1_K10`) to check the
stored response polynomials.  Result from the closeout run:

| Check | Status | Independent result |
|---|---|---|
| R28 response profiles | PASS | 19 candidates; 1,351 prefix labels; polynomial max abs `0.0`; 17-D tail max abs `4.44e-16`; archived Q roundoff `1.10e-10`; choices unchanged |
| R28 calibration crossing | PASS | 18 archived interventions; roots and 18 gap/choice/MSE records reproduced |
| R14 response cache | PASS | archive SHA matches JSON; 19 architectures; `pre_q = sum(w*rq^2)` max abs `8.22e-11` (float32 storage) |
| R34 fit calibration | PASS | 4 families, 1,032 archived solutions; risk/regret/pair/objective max abs `4.44e-16`/`4.44e-16`/`1.42e-14`/`8.88e-16`; six final specs match shard-0 winners |

## What is replayed and what is blocked

Replayed from original assets:

- R28 archived response arrays (`source/ntk/end/joint/ntk_clips`).  Its
  `polynomial` and the last five 17-D features are recomputed from the archived
  arrays and labels reconstructed from the raw provider prefix.  This verifies the
  algebra of the stored profiles; it does not rerun the 50-step probe or the source
  Jacobian.
- R28's post-hoc single-coefficient calibration counterfactual.  The archived
  quadratic gap, its two crossing roots, every intervention's chosen candidate and
  its actual MSE are recomputed from the stored polynomials.
- R14's archived cache metadata and one complete array cache.  The cache SHA,
  architecture membership, kernel shapes/symmetry, masks and `pre_q` identity are
  checked.
- R34 shard-0 fit cache.  Every stored calibration solution is recomputed from the
  archived `quality`, `base`, `scales`, `choices` and `ABC`; `final_0` must be one
  of the archived winners for each family.

Blocked (kept explicit; no substituted or newly generated record is presented as
original):

- Full R28 probe regeneration from the original R27/R28 runner: the R27 VM state,
  complete prefix/spec caches and all R28 response cases are not in this package.
- Full R14 cache regeneration: only one of 120 NPZ caches and the 120 metadata
  records are local; the remaining NPZ files stay in `vm_evidence.tar.gz`.
- Full R34 solver replay: R33 calibration arrays and R30/R24 state receipts are
  external; only the shard-0 fit cache is replayed.
- No original target future is opened by this entry.  The archived R28 E case is
  already exposed evaluation data, not an independent holdout.

## Dependency notes

- `R28/src/ctx28.py` imports the frozen R27 context (`../r27_20261117/src`) and
  R01/R02 assets.  Those imports are intentionally not vendored here; the copied
  R28 source is the original file, and the replay entry does not execute the full
  runner.
- `R34/src/common34.py` imports `R28/src/learn28.py` plus `R33` calibration
  outputs.  The R28 source is copied; R33 is external and the full solver is
  therefore BLOCKED.
- `R14/src/common.py` imports the frozen original MSA-DTI context.  The copied
  R14 source and cache metadata preserve the original hashes; the full R14 runner
  is not re-executed.

All copied bytes are listed with SHA-256 in `EVIDENCE_INDEX.json`; the external
archive hashes are in `EXTERNAL_ARCHIVE_SHA256.txt`.