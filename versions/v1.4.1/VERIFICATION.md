# MSA-DTI v1.4.1 adaptation comparison

See [MENU.md](MENU.md) for the revision-specific scope. The following records refer to earlier runs.

# Earlier verification scope and numerical comparisons

The independent CPU evaluation below comes from the frozen v1.3.6 experiment archive. For the additional Section S5 replay, see [the paired comparison](paired_replay/README.md).

The published study is frozen. The secondary CPU run in [verification/](verification/) is a separate numerical check. It does not supply values to the publication replay.

## Execution boundary

- The archived study uses source checkpoints and a specific response and training stream. The independent run used Windows x86-64, Python 3.12.16, PyTorch 2.5.1+cpu, NumPy 2.2.6 and pandas 2.2.3. Four workers processed separate tasks with one PyTorch thread per worker. Input hashes and the source checkpoint digests were checked.
- On 360 one-step development deployments the current implementation independently selected from the frozen response features. The separate, previously archived CPU response stream differs on 30 of those decisions. This is distinct from the screening equivalence test.
- All 432 four-step selections used live directional probes and validation of the shortlist. The 72 one-step UFCG deployments used the archived choices. A separate prefix-only smoke test of live one-step selection covered one UFCG task at three budgets. Full live one-step response regeneration was not tested on all centers.
- Each task's selected models were fitted again and sealed before scoring its held-out inputs. All 864 deployments were rescored. Identical choices across budgets for the same task share a fit. Normalized risks use the recorded NTK-Q denominators. This run did not retrain the 66 source architectures or the baselines.
- See [per-deployment comparison](verification/comparison.csv) and [summary](verification/comparison.json). The independent evaluation checks numerical differences explicitly. No tolerances are used to turn a different selected architecture into a match.

## What changed in the independent check

Of 864 deployment records, 862 architecture IDs matched the publication. This includes 360/360 reselected development one-step choices, 430/432 live four-step choices and 72/72 UFCG one-step choices supplied as inputs. There were 503 distinct task–architecture fits. The comparison returned exit 2 for two architecture differences. Numeric agreement was not exact.

| Mean normalized risk | Archived | Independent CPU |
|---|---:|---:|
| Bitbrains E | 0.821766 | 0.821750 |
| Azure | 0.671373 | 0.671317 |
| Development cohorts equally weighted | 0.746570 | 0.746533 |
| UFCG | 0.829043 | 0.829043 |

At four decimal places the development mean is 0.7466 in the paper and 0.7465 in this rerun. Some task errors and displayed aggregate metrics also differ. The recorded-data replay continues to reproduce the original study values.

For Bitbrains `vm741_H4_K10`, medium and loose budgets, the CPU run selected A45 while the archived study selected A13. Both appeared in the independent shortlists. An additional sweep over all 19 candidates on the same CPU stream selected A45 on all three budgets. For the shortlisted models the validation MSEs matched the independent sweep exactly. The cause of the difference from the original stream has not been established. This check covers the identified task. It does not independently certify all Full-Val decisions.

[All-candidate verification for this task](verification/vm741_H4_K10_fullval.json) can be repeated after the model run with

```sh
python -B verify/fullval.py --out rerun/models --stage E --slug vm741_H4_K10
```

Omit `--slug` to check every four-step task of the requested cohort. Independent prediction artifacts and provider data stay local. The comparison files contain task keys and numerical summaries.

## Other checks

- `verify/test_probe_exact.py --all` checks 19 models. The maximum scaled error was 1.783e-7 against a 5e-5 threshold.
- [The archived operator regression](verification/selection_exactness.csv) covers 720 historical calibration settings. The emitted CSV matched the original test output. H4 in this file tests the historical operator only.
- `verify/rows.py` checked 80 rows in Tables 5, S4, S5, S6 and S11 and recounted the retained bank from 80 screening decisions. Each of the two win counts is compared with the threshold separately.
- The summary of the original Table 3 times was recomputed. No CPU or GPU timing replacement was made. No hidden-state S10(a) rerun is claimed.
- The isolated training workspace was generated and its 45 stages listed. Full Linux CUDA training and remeasurement have not been executed in this verification. The historical training reports in the foundation apply to their own baseline.
