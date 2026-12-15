# Current Figure 1–4 source files

The current final PDFs are `manuscript/latex/figures/fig1.pdf` through `fig4.pdf` at the package root. This directory preserves the matching supplied source bundle: two Python generators, four editable SVG files and four Draw.io files. `PROVENANCE.json` retains source identities.

The diagrams are conceptual. Their generators require Matplotlib and NumPy and use their existing font fallbacks. Export only to a separate directory; the frozen manuscript figures remain authoritative. This cleanup checks hashes and Python/XML syntax, but does not run a new method-diagram export or assert byte-identical regeneration.
