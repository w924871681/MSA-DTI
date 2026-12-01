# Original R118 timing source

`src/run118.py` is the unchanged recovered original source. SHA-256:
`87da7e88c44380bbe71d92c36f2d229717827eba16d04ccf311fb594b3ddfcc5`.

This historical file contains author-machine paths for provenance; it is not
the public entry. Use `code/retrain_paper.py` and its `timing` stage instead.

The original R118 loop reads R63 `us`/`uval` float32 arrays and promotes them
to float64 before head fitting. The public runtime regenerates these arrays
from the current input carriers via `causal_inputs.prefix_levels`, matching
the original R63 extractor. It does not load archived fitted heads or outputs.
Every timed final adaptation is checked against the newly fitted main state.
Current shared-machine timing is reported separately from historical timings.
