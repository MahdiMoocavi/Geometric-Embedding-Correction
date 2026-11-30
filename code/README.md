# Code directory

- `foundations.py`: item embedding generation, shared correction and matrix helpers, and the current empirical-correlation preparation mode.
- `content_blind_corrections.py`: the four content-blind conditions and their current comparisons.
- `content_aware_corrections.py`: the four content-aware conditions, eight-condition comparison, and artifact-control summaries.

All three scripts read tracked metadata from `data/metadata/` and write caches and generated files to `data/derived/`. Run them from the repository root as shown in the root README.

A dedicated out-of-sample `validation.py` is the next implementation step. It should be added with the respondent/item holdout design and agreed evaluation metrics, rather than as an empty placeholder.
