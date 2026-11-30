# Empirical validation of IPIP-NEO-300 item embeddings

**Question:** Do geometric corrections to item-text embeddings improve their ability to recover relationships observed between questionnaire items in human response data?

Every primary method is compared with the same ground truth: the Pearson correlation matrix calculated from filtered respondent answers to the 300 items. The older reverse-keying check is retained only as historical context; it is not the main result.

## The study in one pass

1. **Embed the 300 item statements.** The foundations script reads item text in the order stored in data/metadata/item_metadata.csv and creates or reuses all-mpnet-base-v2 embeddings. A manifest records model and item-text details.
2. **Choose the response sample.** Keep respondents with complete integer answers from 1 to 5 on all 300 items. If primary-language information is present, keep English speakers. For missing or unavailable language information, use the country proxy: United States, United Kingdom, Canada, Australia, New Zealand, or Ireland. The script saves aggregate inclusion audits.
3. **Build the ground truth once.** For each item pair, calculate Pearson correlation across the included respondents' raw answers. The appended domain and facet scores are ignored. No reverse-key signs or item weights are applied to the primary target.
4. **Create eight comparable similarity matrices.** Use raw cosine as the baseline, then apply the seven corrections below. All eight matrices use the same item order.
5. **Compare every matrix with the same empirical target.** The main table has one row per method and scores all unique item pairs. Separate files hold sensitivity analyses, item-held-out results, structural summaries, and optional parameter checks.

Run the complete study from the repository root:

~~~bash
python code/validation.py
~~~

This single command creates embeddings if there is no valid cache, applies the response filters, builds the empirical correlations, computes all eight methods, and writes the results under data/derived/validation/. It does not save respondent-level records.

## The eight primary methods

| ID | Method | What happens to the embeddings | Uses domain/facet labels? |
|---|---|---|---:|
| 1 | Raw cosine | Use the original item vectors. | No |
| 2 | Mean-centered | Subtract the mean vector across all items. | No |
| 3 | Drop-top PC | Mean-center, remove the leading principal component, then calculate cosine. | No |
| 4 | ZCA, alpha 0.5 | Mean-center and softly rescale PCA directions by variance, then calculate cosine. | No |
| 5 | Domain-centered | Subtract each item's domain mean, then calculate cosine. | Yes |
| 6 | Facet-centered | Subtract each item's facet mean, then calculate cosine. | Yes |
| 7 | Nested drop-top | Between domains, use drop-top; within a domain, use domain-centered vectors; within a facet, use facet-centered vectors. | Yes |
| 8 | Nested ZCA | Use the same scope rule as method 7, with ZCA as the global base. | Yes |

Methods 1–4 use only embedding geometry. Methods 5–8 also use the known item labels. They are metadata-informed alternatives, not text-only corrections. Their main score is still compared with observed response correlations, not with a rule that every reverse-keyed pair must be negative.

Raw dot product is also reported in similarity_rule_sensitivity.csv as a separate baseline check; it is not an eighth correction. Dot product depends on vector length, while cosine removes vector length. In the earlier run, the embeddings were unit length, so these two raw baselines were effectively identical.

## How to read the scores

For every method, the script compares its upper-triangle similarities with the corresponding entries in the empirical Pearson matrix:

- **Pair Pearson r:** whether higher similarities tend to go with higher empirical correlations.
- **Pair Spearman rho:** whether the methods rank item pairs in the same order as the empirical correlations.
- **MAE and RMSE:** the average size of the difference between a similarity and the empirical correlation.
- **Sign accuracy:** whether positive and negative signs agree, among pairs with absolute empirical correlation above the chosen threshold. The default is |r| > 0.10.
- **Balanced sign accuracy:** the average of positive-sign recall and negative-sign recall. It shows when ordinary accuracy is inflated by having more pairs of one sign.
- **Sign coverage:** the fraction of all pairs strong enough to be included in thresholded sign accuracy.

The primary table is primary_method_summary.csv. It contains only the raw-Pearson target and the eight primary methods. This keeps the main answer easy to find. Other targets and checks are in separately named files.

## First descriptive results

A completed run of the refactored pipeline used the prepared response file, all-mpnet-base-v2, and the same primary target and eight matrix definitions. The file had no primary-language field, so the country proxy was used for all inclusion decisions: 125,463 of 145,388 complete-response rows were retained and 19,925 excluded. The run compared 44,850 unique item pairs. These are descriptive estimates for one sample and one model. [See the GitHub Actions run and its downloadable outputs](https://github.com/MahdiMoocavi/Geometric-Embedding-Correction/actions/runs/46509366871).

| Method | Pair Pearson r | Pair Spearman rho | MAE | Sign accuracy (|r| > .10) | Balanced sign accuracy |
|---|---:|---:|---:|---:|---:|
| Raw cosine | 0.1686 | 0.1127 | 0.2265 | 62.8% | 50.0% |
| Mean-centered | **0.2233** | **0.1631** | 0.1448 | 56.5% | **56.4%** |
| Drop-top PC | 0.1874 | 0.1215 | 0.1441 | 54.2% | 54.1% |
| ZCA, alpha 0.5 | 0.2100 | 0.1339 | **0.1270** | 54.4% | 55.2% |
| Domain-centered | 0.0530 | -0.0080 | 0.1547 | 48.0% | 48.4% |
| Facet-centered | -0.0252 | -0.0275 | 0.1564 | 48.1% | 48.6% |
| Nested drop-top | -0.0355 | -0.0460 | 0.1595 | 45.6% | 47.2% |
| Nested ZCA | -0.0747 | -0.0704 | 0.1388 | 44.7% | 47.6% |

The sign threshold covered 48.4% of pairs. Raw cosine's 62.8% ordinary sign accuracy fell to 50.0% when positive and negative signs were balanced. Mean-centering had the best pair association and ranking; ZCA had the lowest magnitude error. No method led on every measure, and the metadata-informed methods did not improve the all-pair comparison in this run.

The current item-held-out output fits each correction using only the training items, then scores pairs whose two items are held out. It is different from the earlier affine-calibration check; use item_disjoint_validation.csv from the linked run for the current held-out results, not the old calibration numbers.

## Scoring and response processing

The primary target uses raw item answers from 1 to 5. Each item's Pearson correlation is calculated across respondents; there is no separate multiplier, sign weight, or item weighting. A minus-keyed item is changed to 6 - response only when building the separate keyed sensitivity target. That recode flips its response direction while retaining the 1-to-5 range.

The validation script does not use the dataset's appended domain or facet total scores. It reads only i1 through i300, in numeric order. The first response column must match the first item in item_metadata.csv, and so on through i300; do not sort the item statements alphabetically.

For the English-sample filter, a known primary-language value takes priority: nonblank values must identify English. If that information is blank or unavailable, the script uses the six-country proxy above. A generic language field is not treated as primary language unless selected explicitly. This country rule is an imperfect proxy and is recorded in the filter audit.

## Secondary analyses

These checks answer related questions but do not replace the primary table:

- target_sensitivity_summary.csv compares the same methods with raw Spearman, keyed Pearson, and keyed Spearman targets.
- similarity_rule_sensitivity.csv reports raw dot product against the primary target.
- method_metrics_by_scope.csv reports the primary-target metrics separately for same-facet, same-domain, different-domain, opposite-keyed, and same-keyed pairs.
- item_disjoint_validation.csv uses five folds of items. In each fold, the transformation is fitted on the other items; only pairs whose two items are held out are scored. Respondents are the same in every fold, so this checks generalization across items, not across people or inventories.
- structural_recovery.csv measures how well similarities distinguish same-facet or same-domain pairs. Because methods 5–8 use those labels, their structural AUC is label-informed and descriptive, not independent validation.
- parameter_sensitivity.csv is written only when --parameter-sensitivity is requested. It checks other principal-component counts and ZCA strengths.
- Multiple embedding files can be compared with repeated --embedding NAME=PATH options.

Pair entries share items, so they are dependent. The current outputs are point estimates and do not report confidence intervals or significance tests. The project currently covers one inventory and one response sample; it does not establish generalization to other inventories, languages, or populations.

## Repository layout and commands

| Path | Purpose |
|---|---|
| code/foundations.py | Item order, embedding cache, shared math. |
| code/content_blind_corrections.py | Methods 1–4, using embedding geometry. |
| code/content_aware_corrections.py | Methods 5–8, using domain/facet labels. |
| code/validation.py | Sample filter, empirical target, all metrics and reports. |
| data/metadata/ | Item text, domain, facet, and keying labels. Legacy pair lists are not used by the primary pipeline. |
| data/raw/ | Response input and its source card; large or restricted files may remain local. |
| data/derived/ | Generated embeddings, correlations, matrices, audits, and reports. |
| geometric-correction-methodology.md | Compact method and evaluation specification. |

You can run each construction stage on its own:

~~~bash
python code/foundations.py
python code/content_blind_corrections.py
python code/content_aware_corrections.py
~~~

The complete empirical comparison is run by python code/validation.py. Parquet input requires pyarrow; creating embeddings requires Sentence Transformers and access to the model download. Install the project dependencies with:

~~~bash
pip install -r requirements.txt
~~~

By default, response data are read from data/raw/IPIP300-SCORES.parquet. Use --input to select another CSV or Parquet file, --language-column to name a verified primary-language field, and repeat --embedding NAME=PATH to compare saved embedding files. All generated results stay in data/derived/.
