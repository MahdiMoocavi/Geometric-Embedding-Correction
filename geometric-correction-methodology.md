# Empirical validation of geometric corrections

## 1. Research question

Do transformations of sentence embeddings improve recovery of relationships observed between IPIP-NEO-300 items in respondent data?

The primary comparison uses one empirical target for every method: the Pearson correlation between each pair of raw item responses in the filtered sample. Reverse-keying theory is not treated as ground truth.

## 2. Items and embeddings

The 300 item texts and their domain, facet, and keying labels are stored in data/metadata/item_metadata.csv. The order in that file defines the alignment: response column i1 corresponds to row 1, through i300 and row 300.

The default model is all-mpnet-base-v2. Its vectors are cached with a manifest containing the ordered item-text fingerprint, model revision when available, dimensions, and package versions. Cosine similarity is calculated after normalizing each vector.

For item vectors xᵢ and xⱼ, the raw baseline is:

sᵢⱼ = (xᵢ · xⱼ) / (||xᵢ|| ||xⱼ||)

Raw dot product is retained as a separate baseline check because it is sensitive to vector length. It is not one of the seven corrections.

## 3. Response sample and empirical target

The response input must contain i1 through i300. The script keeps rows with complete integer answers from 1 through 5 for every item. It does not use appended domain or facet score columns.

The English-sample rule is:

1. If a primary-language field is available, a nonblank value must identify English.
2. If primary language is blank or unavailable, use country as a proxy. The current allowlist is the United States, United Kingdom, Canada, Australia, New Zealand, and Ireland.
3. A generic field named language is not assumed to mean primary language unless selected explicitly.

Country and language inclusion counts are saved as aggregate audits. The country fallback is only a proxy for language and should be described that way.

For included respondents, the ground-truth matrix R is the Pearson correlation matrix across raw answers:

Rᵢⱼ = corr(y₁ᵢ, ..., yₙᵢ ; y₁ⱼ, ..., yₙⱼ)

No reverse-key multiplier, sign weight, or item weight is applied to this primary target. The alternative keyed target recodes each minus-keyed response as 6 − response; it is reported separately as a sensitivity analysis. Raw and keyed Spearman matrices are also secondary targets.

## 4. Eight primary similarity conditions

Methods 1–4 use embedding geometry only. Methods 5–8 also use known domain or facet labels.

| ID | Condition | Operation |
|---|---|---|
| 1 | Raw cosine | Cosine between the original vectors. |
| 2 | Mean-centered | Subtract the grand mean vector, then calculate cosine. |
| 3 | Drop-top PC | Mean-center, remove the leading principal component, then calculate cosine. Default component count: 1. |
| 4 | ZCA, alpha 0.5 | Mean-center and rescale PCA directions: Xc U diag((λ + ε)^(-α/2)) Uᵀ, with α = 0.5 and ε = 0.01 λmax. |
| 5 | Domain-centered | Subtract each item's domain mean from its embedding, then calculate cosine. |
| 6 | Facet-centered | Subtract each item's facet mean, then calculate cosine. |
| 7 | Nested drop-top | Use drop-top similarities between domains, domain-centered similarities within a domain, and facet-centered similarities within a facet. Group-centering is applied after drop-top. |
| 8 | Nested ZCA | Use the same pair-scope rule as method 7, with ZCA as the base representation. |

In nested methods, the output is assembled pair by pair. Because different pairs may come from different matrices, a nested output is not guaranteed to be positive semidefinite.

Methods 5–8 use labels to construct the similarity representation. Their primary evaluation is against observed item-response correlations, but they are not text-only methods. Structural AUC against the same domain/facet labels is label-informed and should be treated as descriptive.

## 5. Primary metrics

The script extracts the upper triangle of each matrix, excluding the diagonal. With 300 items, this gives 44,850 unique item pairs.

Each method is compared to the same raw-Pearson target using:

- **Pair Pearson r:** association between predicted similarities and empirical correlations.
- **Pair Spearman rho:** agreement in item-pair ranking.
- **MAE and RMSE:** difference in magnitude on the similarity and correlation scales.
- **Sign accuracy:** agreement of positive/negative signs for pairs above |Rᵢⱼ| > 0.10 by default.
- **Balanced sign accuracy:** mean of positive-sign recall and negative-sign recall.
- **Sign coverage:** share of all pairs above the threshold.

These are different views of performance. No one metric alone establishes that a method is best.

## 6. Item-held-out check

Five folds split items within each facet. For each fold, the correction is estimated from embeddings of the other 240 items and applied to the 60 held-out items. The script scores only pairs whose two items are held out in that fold.

For global methods, centering means and principal directions are estimated on training items. Domain and facet means for label-informed methods are also estimated from training items. The response sample and empirical target are unchanged across folds. This tests generalization to held-out items within the existing facets; it is not a respondent holdout or a test on new facets or inventories.

## 7. Secondary analyses

- **Target sensitivity:** compare methods with raw Spearman, keyed Pearson, and keyed Spearman targets. These results are kept separate from the primary table.
- **Pair scopes:** report metrics within the same facet, within the same domain but different facets, across domains, and by keying relation.
- **Structural recovery:** report AUC for distinguishing same-facet and same-domain pairs. This is potentially circular for methods using those labels.
- **Parameter sensitivity:** optional checks for 2 or 3 removed components and alternate ZCA strengths.
- **Model sensitivity:** pass multiple saved embedding files to validation.py.

Pair measurements share items and are dependent. The repository reports descriptive estimates and does not currently compute confidence intervals or significance tests.

## 8. Pipeline and outputs

Run python code/validation.py from the repository root. It creates or reuses the default embeddings, applies the response filters, computes the four content-blind and four metadata-informed conditions, and compares them with the empirical target.

The other scripts are stages that can be run independently:

1. foundations.py: item order, embeddings, and shared math.
2. content_blind_corrections.py: methods 1–4.
3. content_aware_corrections.py: methods 5–8.
4. validation.py: response processing, target calculation, all comparisons, and reports.

The main output is data/derived/validation/primary_method_summary.csv. Other files contain target sensitivities, pair scopes, item-held-out metrics, structural checks, raw dot-product comparison, matrices, and filter audits. No respondent-level records are written.
