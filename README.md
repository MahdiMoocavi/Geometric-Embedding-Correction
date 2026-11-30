# Geometric Correction of IPIP-NEO-300 Item Embeddings

Can geometric corrections improve the recovery of expected negative relationships between reverse-keyed personality items in sentence-embedding space?

This project encodes the 300 IPIP-NEO-300 item statements with `all-mpnet-base-v2`, computes pairwise cosine similarities, and compares global corrections with methods that use the instrument's known Big Five domain and facet labels. The goal is to test whether the geometry of item-text embeddings can better reflect theoretically expected item relationships before any psychometric network estimation.

## Research question and rationale

Sentence embeddings may capture both item-specific semantics and shared features of questionnaire wording, such as register, syntax, and topic. A shared component can inflate similarity across items, including pairs whose scoring directions are reversed.

The project evaluates whether correcting this geometry improves the sign of similarity for reverse-keyed items within the same facet. This is a targeted evaluation of item-pair relationships, not a complete validation of an instrument or a replacement for response-based psychometrics.

## Current embedding-only results

The repository's current code documentation reports the following results on a systematic set of **696 within-facet reverse-keyed pairs**. Sign-accuracy is the proportion of pairs whose cosine similarity has the expected negative sign under the theoretical reverse-keying assumption.

| Condition | Uses domain/facet labels? | Reported sign-accuracy | Similarity-structure correlation vs. raw |
|---|---:|---:|---:|
| Raw embeddings | No | 0.0% | 1.00 |
| Global mean-centering | No | 27.4% | 0.78 |
| Drop-top / all-but-the-top | No | 26.7% | 0.68 |
| ZCA / full-rescale | No | 31.6% | 0.73 |
| Domain-centering (blanket) | Yes | 42.8% | 0.70 |
| Facet-centering (blanket) | Yes | 86.5% | 0.53 |
| Nested drop-top | Yes | 86.2% | 0.59 |
| **Nested full-rescale** | **Yes** | **90.5%** | **0.59** |

These are the results recorded in the project's source-code documentation; they have not been independently re-run as part of this repository review. The strongest reported sign-recovery result is the nested full-rescale condition. It should not be described as universally best on every metric: for example, domain-centering has a higher reported correlation with the raw similarity structure (0.70), but lower sign-accuracy (42.8%).

**Critical qualification:** the results in this table remain the earlier embedding-only comparison against a theoretical expectation. They have not been replaced by response-based results. Run the empirical validation workflow below before making claims about how well the methods recover observed item-response relationships.

## Why there are two method families

The four content-blind conditions use only the embedding geometry. The four content-aware conditions additionally use the item's known domain or facet. These are different method classes and should be compared as such.

| Condition | Method family | Operation |
|---|---|---|
| 1. Raw | Baseline | Uncorrected sentence embeddings |
| 2. Centered | Content-blind | Subtract the global item-embedding mean |
| 3. Drop-top | Content-blind | Mean-center, then remove the leading principal-component direction(s) |
| 4. ZCA / full-rescale | Content-blind | Mean-center, then regularized variance rescaling in the PCA basis |
| 5. Domain blanket | Content-aware | Center each item on its Big Five domain mean |
| 6. Facet blanket | Content-aware | Center each item on its facet mean |
| 7. Nested drop-top | Content-aware | Select the global, domain-centred, or facet-centred similarity according to each pair's scope, using drop-top as the base |
| 8. Nested full-rescale | Content-aware | The same scope-matched procedure, using ZCA / full-rescale as the base |

The exact operations and evaluation logic are specified in [geometric-correction-methodology.md](geometric-correction-methodology.md).

## Evaluation and artifact control

- `data/metadata/reverse_keyed_pairs.csv` contains 696 systematically enumerated within-facet pairs: each plus-keyed item is paired with each minus-keyed item in the same facet.
- `data/metadata/same_keyed_control_pairs.csv` contains 654 same-facet pairs with the same keying direction. This is included because group-centering can mechanically shift within-group similarities, independent of semantic information.
- For each condition, the content-aware script reports pair-weighted reverse-keyed and same-keyed means, their gap, and both assumed-sign rates. It also writes `data/derived/comparison_summary_artifact_control_by_facet.csv`, with per-facet means, gaps, and sign rates. The equal-weight mean of facet gaps prevents uneven pair counts from giving some facets more influence, but remains a descriptive control rather than an inferential adjustment.

The current implementation reports a group-size reference value of `-1/(k-1)` for a group of size `k` (for ten items, approximately -0.111). Treat this as a theoretical centering reference under the assumptions described in the code, not as a universal expected cosine similarity for arbitrary embedding data.

## Repository contents

| Location | Contents |
|---|---|
| `code/` | Embedding, correction, and empirical validation scripts. |
| `data/metadata/` | Item metadata, reverse-keyed evaluation pairs, and same-keyed control pairs. |
| `data/raw/` | The IPIP-300 response dataset and its source card. |
| `data/derived/` | Local embeddings, similarity matrices, empirical correlations, manifests, plots, and comparison tables. Generated files are ignored by Git. |
| `requirements.txt` | Python dependencies. |
| `geometric-correction-methodology.md` | Method definitions, evaluation logic, and limitations. |

## Setup

Python 3.10 or later is recommended.

```bash
pip install -r requirements.txt
```

The first embedding run downloads the `all-mpnet-base-v2` model through Sentence Transformers and therefore requires network access. The model produces 768-dimensional sentence embeddings.

## Run the pipeline

Run these commands from the repository directory:

```bash
# Step 1: generate and cache raw embeddings and the raw similarity matrix
python code/foundations.py --mode embeddings

# Step 2: evaluate the four content-blind conditions
python code/content_blind_corrections.py --plot

# Step 3: evaluate all eight conditions and the same-keyed artifact control
python code/content_aware_corrections.py --plot

# Step 4: compare embedding similarities with empirical item relationships
python code/validation.py
```

The foundations script creates its raw similarity heatmap by default. Use `--skip-plot` to suppress it. The two correction scripts accept `--plot` to save their comparison plots. Plots are written under `data/derived/`.

Generated files are written under `data/derived/`, separate from code and input data. Step 1 also writes `data/derived/embedding_manifest.json` with the ordered item-text fingerprint, resolved model revision when available, and Python/library versions. Cached embeddings are reused only when the manifest, item order, embedding shape, and raw similarity matrix agree; older caches without a manifest are recomputed. Use `--model-revision <commit-sha>` to request a specific model snapshot, or `--force` to recompute.

## Empirical validation

Run the full response-based comparison from the repository root:

```bash
python code/validation.py
```

By default, the script reads `data/raw/IPIP300-SCORES.parquet` and `data/derived/embeddings.csv`, and writes aggregate outputs under `data/derived/validation/`. Parquet input requires `pyarrow`. The script checks the 300 response columns and keeps only complete rows with integer item responses from 1 through 5.

The current dataset has no primary-language field. The script uses a primary/first/native-language field when one is present or explicitly supplied with `--language-column`; rows with a missing language value fall back to the country rule. When language information is unavailable, it uses the documented six-country allowlist in the script and writes aggregate counts for every observed country value. This country rule is a proxy for primary language, not a direct measure.

The primary empirical target is the Pearson correlation matrix of the raw `i1`–`i300` responses. The script also creates Spearman and reverse-keyed sensitivity matrices; keyed items use `6 - response`. It ignores the dataset's appended domain and facet score columns because the upstream preparation notebook appears to pass every item as non-reversed when those columns are calculated.

Outputs include sign accuracy at several empirical-correlation thresholds, magnitude errors, pairwise Pearson and Spearman association, ranking, structural recovery summaries, and five-fold item-disjoint calibration. Structural methods that use domain/facet labels are marked in the output. Calibration folds hold out whole items: both endpoints of each test pair are excluded from coefficient fitting, and cross-fold pairs are omitted. The correction methods are still computed using all item embeddings, so this evaluates held-out-item pair prediction rather than a transform trained on a separate item pool. The affine calibration is a supervised prediction baseline, not a learned embedding transform.

Pass multiple precomputed embedding files to compare models:

```bash
python code/validation.py --embedding mpnet=data/derived/embeddings.csv --embedding other=data/derived/embeddings_other.csv
```

If an explicitly documented primary-language field exists, select it with `--language-column field_name`. Use `--no-parameter-sensitivity` only when a faster run is needed; the default run includes ABTT component-count and ZCA alpha sensitivity conditions.

**Item order is essential.** Response column `i1` must correspond to the first item row in `data/metadata/item_metadata.csv`, through `i300` for the last row. Do not alphabetically sort the item columns. The dataset card and source links are preserved in `data/raw/README.md`.

## Scope and limitations

- One sentence-transformer model (`all-mpnet-base-v2`) and one 300-item personality inventory are currently evaluated.
- The correction scripts retain targeted reverse-keyed-pair summaries; use `validation.py` for the full empirical item-pair comparison.
- The content-aware methods depend on known Big Five domain and facet labels; they are not purely text-only corrections.
- The nested conditions splice pairwise similarities from multiple representations, so positive semidefiniteness is not guaranteed. Comparison summaries now report each matrix's minimum eigenvalue and count of materially negative eigenvalues; they do not alter the matrix. Check compatibility before using a nested matrix with a method that requires a valid Gram or correlation matrix.
- The reported results do not yet establish generalisation to other instruments, item pools, languages, or embedding models.
- The validation script reports Pearson as the primary five-point response target and Spearman as an ordinal sensitivity analysis. Polychoric correlation remains a possible later sensitivity analysis.
- The default validation run includes correction-parameter sensitivity and can compare multiple embedding models when their embedding files are supplied. Independent validation on additional item pools remains necessary before making broad claims about psychometric validity.

## Status

- [x] 300-item IPIP-NEO-300 embedding pipeline
- [x] Four content-blind correction conditions
- [x] Four content-aware correction conditions
- [x] Systematic 696-pair reverse-keyed evaluation set
- [x] 654-pair same-keyed artifact-control set
- [x] Eight-condition embedding-only comparison
- [x] Empirical validation script for sign, magnitude, ranking, and structural recovery
- [x] English-language/country inclusion audit and correction-parameter sensitivity runner
- [ ] Run the response-based validation on the current dataset and embeddings
- [ ] Run the analysis across multiple embedding models
- [ ] Independent validation on additional item pools
- [ ] Full research report
