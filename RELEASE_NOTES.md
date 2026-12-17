# MSA-DTI v1.4.0

See the [final downloads](README.md#downloads) and the [SHA-256 manifest](manuscript/MSA-DTI_v1.4.0_SHA256SUMS.txt). The original v1.4.0 tag and its attachments remain available as published.

This revision contains the 16-page article and 12-page supplement, the journal LaTeX sources, the adopted experimental records and the code for response-guided selection and structure-preserving adaptation.

- The default adaptation enumerates 2,537 readout configurations per output. Paired verification covers 504 distinct fits across 864 deployments. The original timing experiment used 2,945 configurations.
- Section S5 includes the comparison of selection paths on 720 deployments. The standalone replay and the reproduction package contain the same script and input records.
- The supplementary tables run from S1 to S11. Table S10 reports routing fidelity and channel controls.

Check each download against the SHA-256 file. Extract the reproduction ZIP and run `python -B audit.py check`. The [reproduction guide](https://github.com/w924871681/MSA-DTI/blob/main/versions/v1.4.0/README.md) and [readout verification](https://github.com/w924871681/MSA-DTI/blob/main/versions/v1.4.0/MENU.md) describe the remaining steps. Fresh Bitbrains evaluation requires the original provider archive. The published records and timing measurements are preserved.
