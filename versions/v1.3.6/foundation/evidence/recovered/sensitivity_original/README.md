# Original history-pool sensitivity source

`run_supp_sensitivity.py` is an unchanged provenance copy of the 2026-11-24
sensitivity implementation. SHA-256:
`7da468497e93ffe6b2d469e1e39b7436f496df31cb7dad76f677f6b9ab72eeb0`.

Its loader iterates `sorted(cdir.glob(...))`. The historical-center list from
that order is the population supplied to NumPy's generator seeded 20261124.
The portable `code/full_retraining/sensitivity.py` retains this ordering and
aligns each donor's fitted calibration parameters by identity. Its full-pool,
single-limit and routing-population decisions are checked independently.

Original machine paths are retained as provenance. Use the public training
entry; this historical copy is not a recommended execution command.
