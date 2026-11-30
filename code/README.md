# Code directory

- `foundations.py`: item embedding generation, shared correction and matrix helpers, and the current empirical-correlation preparation mode.
- `content_blind_corrections.py`: the four content-blind conditions and their current comparisons.
- `content_aware_corrections.py`: the four content-aware conditions, eight-condition comparison, and artifact-control summaries.
- `validation.py`: metadata-only schema preflight for the response dataset. It does not calculate correlations or study metrics.

The pipeline scripts read tracked metadata from `data/metadata/`; the schema preflight reads data from `data/raw/`. Generated files go to `data/derived/`. Run them from the repository root as shown in the root README.

The full out-of-sample validation metrics remain the next implementation step. They should be added only after the response schema, response coding, respondent/item holdouts, and evaluation rules are confirmed.
