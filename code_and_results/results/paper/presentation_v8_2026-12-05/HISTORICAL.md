# Superseded presentation (December 5, 2026)

This directory holds the evidence presentation published at release commit `d6d04fc`. It covers results through the v8 public selection analysis and predates the v9 two-component, v10 ridge and v11 termwise comparisons. It is kept unchanged for provenance. It is not the current evidence entry point; start from [results/README.md](../../README.md).

The files were moved here from `results/paper/` in V12 without changing their bytes. Their internal manifests and the builder scripts (`scripts/build_paper_tables.py`, `scripts/plot_paper_method.py`, `scripts/plot_paper_results.py`, `scripts/build_paper_overview.py`) still use the original `results/paper/...` paths. `scripts/check_release.py` verifies these files at their new location by mapping that path prefix. Its `authors.md` records the affiliations supplied before December 6; the current record is [results/paper/AUTHORS.md](../AUTHORS.md).
