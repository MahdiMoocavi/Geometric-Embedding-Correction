# Geometric Correction of IPIP-NEO-300 Item Embeddings

Can geometric corrections improve the recovery of expected negative relationships between reverse-keyed personality items in sentence-embedding space?

This project encodes the 300 IPIP-NEO-300 item statements with `all-mpnet-base-v2`, computes pairwise cosine similarities, and compares global corrections with methods that use the instrument's known Big Five domain and facet labels. The goal is to test whether the geometry of item-text embeddings can better reflect theoretically expected item relationships before any psychometric network estimation.

## Research question and rationale

Sentence embeddings may capture both item-specific semantics and shared features of questionnaire wording, such as register, syntax, and topic. A shared component can inflate similarity across items, including pairs whose scoring directions are reversed.

The project evaluates whether correcting this geometry improves the sign of similarity for reverse-keyed items within the same facet. This is a targeted evaluation of item-pair relationships, not a complete validation of an instrument or a replacement for response-based psychometrics.

## Earlier embedding-only results (theoretical sign target)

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

**How to interpret this table:** these are historical embedding-only results against a theoretical sign expectation. The first response-based evaluation below is the relevant comparison with observed item relationships.

## First response-based validation run

This first run compares the embedding similarities with the observed item-response relationships in the repository's prepared IPIP-NEO-300 dataset. The values below are descriptive results for one response sample and one embedding model.

**Sample and target.** The Parquet input is an upstream-prepared complete-case file, not the original survey download. It contains 145,388 rows, all with integer item responses from 1 to 5; the validation script found no additional item-response quality exclusions. The file has no respondent primary-language field, so the six-country rule was used for every inclusion decision: 125,463 respondents were included (86.3%) and 19,925 were excluded. The primary target is the Pearson correlation matrix of the un-reversed item responses. The separate keyed sensitivity matrices apply the standard (6 - response) recode to the 148 minus-keyed items; the appended domain and facet scores are not used.

The run used `all-mpnet-base-v2` (768 dimensions) on all 300 items and evaluated 44,850 unique item pairs. The generated embeddings have unit-length norms, so raw dot product and cosine results are effectively identical.

| Condition | Uses domain/facet labels? | Pair Pearson r | Pair Spearman ρ | MAE | Sign accuracy (abs empirical r > 0.10) | Balanced sign accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Raw cosine / dot product | No | 0.1686 | 0.1127 | 0.2265 | 62.8% | 50.0% |
| Mean-centered | No | **0.2233** | **0.1631** | 0.1448 | 56.5% | **56.4%** |
| Drop-top (default) | No | 0.1874 | 0.1215 | 0.1441 | 54.2% | 54.1% |
| ZCA / full-rescale | No | 0.2100 | 0.1339 | **0.1270** | 54.4% | 55.2% |
| Domain blanket | Yes | 0.0530 | -0.0080 | 0.1547 | 48.0% | 48.4% |
| Facet blanket | Yes | -0.0252 | -0.0275 | 0.1564 | 48.1% | 48.6% |
| Nested drop-top | Yes | -0.0355 | -0.0460 | 0.1595 | 45.6% | 47.2% |
| Nested full-rescale | Yes | -0.0747 | -0.0704 | 0.1388 | 44.7% | 47.6% |

Pair correlations measure how each method's similarity values track the empirical correlations across all unique pairs. Sign accuracy compares the signs of the method similarities and empirical correlations only for pairs with absolute empirical correlation greater than 0.10; this includes 48.4% of pairs. Balanced sign accuracy averages recall for positive and negative empirical correlations, so it reveals the raw baseline's class imbalance: raw cosine's 62.8% unbalanced accuracy is near chance when the two signs are balanced, while mean-centering improves the balanced score to 56.4%.

Mean-centering gives the strongest overall pair ranking and association with the raw Pearson target, while ZCA has the lowest magnitude error. No method leads on every metric. The content-aware and nested methods perform poorly across all pairs for this target; those methods also use the known domain or facet labels and should be interpreted as metadata-informed conditions.

In the item-disjoint five-fold calibration, each test fold held out 60 items and fitted calibration coefficients on pairs among the other 240 items; pairs crossing folds were omitted. Mean direct Spearman correlation across held-out folds was 0.104 for raw cosine and 0.159 for mean-centering (0.124 for drop-top and 0.133 for ZCA). This is an item-held-out pair prediction check, not validation of a transform learned on a separate item pool: the geometric corrections were computed using all 300 embeddings.

On the keyed Pearson sensitivity target, facet blanket had the highest all-pair Spearman correlation among the listed conditions (ρ = 0.170); it uses facet labels by construction. Treat this as a metadata-informed sensitivity result, not independent evidence that text-only geometry recovered facet structure.

These are descriptive point estimates. Item pairs share items, no confidence intervals or inferential tests are reported, and the run covers one inventory and one embedding model. The results do not establish statistical significance or generalization to other instruments.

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
- [x] Run the response-based validation on the current dataset and embeddings (first descriptive run complete)
- [ ] Run the analysis across multiple embedding models
- [ ] Independent validation on additional item pools
- [ ] Full research report
