# MSA-DTI v1.3.9

The article and supplement link to this release. It includes the final 20-page article, 11-page supplement, LaTeX sources and a single reproduction package with the frozen experimental records, code, checks and Section S5 paired replay.

- Use the reproduction ZIP for the full workflow. Start with `python -B audit.py check` in its extraction directory.
- Use the LaTeX ZIP for the two papers, sources and editable Figure 2.
- The standalone S5 ZIP replays the same 720 paired records included in the full package. Run `python -B paired_replay/replay.py` with NumPy 2.2.6.
- Compare each download against the SHA-256 manifest.

The article replay uses recorded outcomes and times. Independent CPU checks and full source retraining have separate instructions. The original Bitbrains trace must be obtained from the provider for fresh model runs.

[Reproduction guide](https://github.com/w924871681/MSA-DTI/blob/v1.3.9/versions/v1.3.9/README.md) · [Verification scope](https://github.com/w924871681/MSA-DTI/blob/v1.3.9/versions/v1.3.9/VERIFICATION.md)

## Repository maintenance

Legacy build transcripts and a host-specific transfer helper were removed from the active tree. Local profile paths in historical metadata were abbreviated. Older receipts describe their original snapshots. Use the included SHA256SUMS files for the current release. The published study records and method implementations are unchanged.
