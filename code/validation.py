"""Empirically validate geometric item-similarity corrections.

Run from the repository root:

    python code/validation.py
    python code/validation.py --embedding mpnet=data/derived/embeddings.csv

The script uses only the raw i1..i300 respondent answers. It does not use the
published domain/facet score columns because the upstream scoring notebook
appears to skip reverse-keying. The primary target is Pearson correlation
between raw item responses. A separately keyed target applies 6 - response
to minus-keyed items as a sensitivity analysis.

Only aggregate matrices, audit counts, and evaluation summaries are written.
No respondent-level rows or identifiers are written.

The out-of-sample result is an item-disjoint cross-validation of the optional
affine pair calibration: each held-out fold contains pairs whose two items
were excluded from coefficient fitting, while pairs crossing folds are
omitted. The correction methods themselves are computed using all item
embeddings, so this does not evaluate a transform fitted on a separate item
pool or generalization to entirely unseen facets. The calibration is a
supervised prediction baseline, not an embedding transformation.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from foundations import (
    cosine_similarity_matrix,
    drop_top_pcs,
    group_center,
    load_embeddings,
    load_item_metadata,
    splice_by_scope,
    zca_whiten,
)
from content_blind_corrections import compute_content_blind_similarities
from content_aware_corrections import compute_content_aware_similarities


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ITEM_COLUMNS = [f"i{i}" for i in range(1, 301)]
REVERSE_SCORE = 6.0

# Automatically use only fields whose names specifically indicate that they
# store a respondent's primary/first/native language. A generic "language"
# field may instead mean the language of survey administration; pass it
# explicitly with --language-column only after confirming its meaning.
PRIMARY_LANGUAGE_FIELD_NAMES = {
    "primary_language",
    "language_primary",
    "primary_lang",
    "first_language",
    "native_language",
    "mother_tongue",
    "l1",
}
ENGLISH_LANGUAGE_VALUES = {
    "english",
    "english-language",
    "en",
    "eng",
    "en-us",
    "en-gb",
    "en-ca",
    "en-au",
    "en-nz",
    "en-ie",
    "english-us",
    "english-gb",
    "english-ca",
    "english-au",
    "english-nz",
    "english-ie",
    "english-united-states",
    "english-united-kingdom",
    "english-canada",
    "english-australia",
    "english-new-zealand",
    "english-ireland",
}

# The current dataset has no primary-language field. This narrow fallback
# includes countries where English is a predominant first/home language.
# Aliases are normalized to lowercase letters and numbers before matching.
COUNTRY_ALIASES = {
    "United States": {
        "usa", "us", "united states", "united states of america",
        "united states america",
    },
    "United Kingdom": {
        "uk", "gb", "gbr", "united kingdom", "great britain",
        "united kingdom of great britain and northern ireland",
        "england", "scotland", "wales", "northern ireland",
    },
    "Canada": {"canada"},
    "Australia": {"australia"},
    "New Zealand": {"new zealand"},
    "Ireland": {"ireland", "republic of ireland"},
}
_NORMALIZED_COUNTRY_ALIASES = {
    re.sub(r"[^a-z0-9]+", "", alias.casefold()): canonical
    for canonical, aliases in COUNTRY_ALIASES.items()
    for alias in aliases
}


def _normalise_field_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).casefold()).strip("_")


def _normalise_category(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip().casefold()


def _country_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", _normalise_category(value))


def _canonical_country(value: object) -> str | None:
    return _NORMALIZED_COUNTRY_ALIASES.get(_country_key(value))


def _is_english_language(value: object) -> bool:
    key = re.sub(r"[\s_]+", "-", _normalise_category(value))
    key = re.sub(r"[()]", "", key).strip("-")
    return key in ENGLISH_LANGUAGE_VALUES


def _column_name(columns: list[str], requested: str) -> str | None:
    matches = [name for name in columns if name.casefold() == requested.casefold()]
    if len(matches) > 1:
        raise ValueError(f"More than one input column matches {requested!r}.")
    return matches[0] if matches else None


def _choose_language_column(
    columns: list[str], requested: str | None
) -> tuple[str | None, str | None]:
    if requested:
        match = _column_name(columns, requested)
        if match is None:
            raise ValueError(f"Requested language column {requested!r} is absent.")
        return match, "explicit"

    matches = [
        name for name in columns
        if _normalise_field_name(name) in PRIMARY_LANGUAGE_FIELD_NAMES
    ]
    if len(matches) > 1:
        raise ValueError(
            "Multiple primary-language fields were found. Select one with "
            "--language-column after confirming which field records primary language: "
            + ", ".join(matches)
        )
    if matches:
        return matches[0], "detected_primary_language_field"
    return None, None


def _input_columns(path: Path) -> list[str]:
    suffix = path.suffix.casefold()
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError(
                "Reading Parquet requires pyarrow. Install it with pip install pyarrow."
            ) from exc
        return list(pq.ParquetFile(path).schema_arrow.names)
    if suffix == ".csv":
        return list(pd.read_csv(path, nrows=0).columns)
    raise ValueError("Input must be a .parquet or .csv file.")


def _read_input(
    path: Path,
    country_column: str,
    language_column: str | None,
) -> tuple[pd.DataFrame, str | None, str | None, bool, str | None]:
    if not path.is_file():
        raise FileNotFoundError(f"Input dataset not found: {path}")

    columns = _input_columns(path)
    duplicates = sorted({name for name in columns if columns.count(name) > 1})
    if duplicates:
        raise ValueError(f"Input has duplicate columns: {duplicates}")

    missing = [name for name in ITEM_COLUMNS if name not in columns]
    if missing:
        raise ValueError(
            f"Input is missing {len(missing)} expected item columns; "
            f"examples: {missing[:10]}"
        )

    language_col, language_source = _choose_language_column(columns, language_column)
    country_col = _column_name(columns, country_column)
    generic_language_present = any(
        _normalise_field_name(name) == "language" for name in columns
    )
    if language_col is None and country_col is None:
        raise ValueError(
            "No explicit primary-language field or country field is available "
            "for the required English-sample filter."
        )

    selected = ITEM_COLUMNS.copy()
    for name in (country_col, language_col):
        if name and name not in selected:
            selected.append(name)

    if path.suffix.casefold() == ".parquet":
        frame = pd.read_parquet(path, columns=selected)
    else:
        frame = pd.read_csv(path, usecols=selected, low_memory=False)

    if language_col is not None and country_col is None:
        language_missing = frame[language_col].isna() | (
            frame[language_col].astype(str).str.strip() == ""
        )
        if language_missing.any():
            raise ValueError(
                f"{int(language_missing.sum())} rows have no value in {language_col!r}, "
                "and the dataset has no country field for the requested fallback."
            )

    return frame, country_col, language_col, generic_language_present, language_source


def _response_quality(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, dict[str, int]]:
    numeric = frame[ITEM_COLUMNS].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    finite = np.isfinite(values)
    missing_row = ~finite.all(axis=1)
    zero_row = (values == 0).any(axis=1)
    non_integer_value = finite & (np.abs(values - np.rint(values)) > 1e-8)
    non_integer_row = non_integer_value.any(axis=1)
    out_of_range_value = finite & ((values < 1) | (values > 5))
    out_of_range_row = out_of_range_value.any(axis=1)

    valid = ~(missing_row | zero_row | non_integer_row | out_of_range_row)
    audit = {
        "source_rows": int(len(frame)),
        "valid_complete_1_to_5_rows": int(valid.sum()),
        "excluded_invalid_rows": int((~valid).sum()),
        # These reason counts can overlap.
        "rows_with_missing_or_nonnumeric_item": int(missing_row.sum()),
        "rows_with_zero_item": int(zero_row.sum()),
        "rows_with_non_integer_item": int(non_integer_row.sum()),
        "rows_with_item_outside_1_to_5": int(out_of_range_row.sum()),
    }
    return numeric, valid, audit


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value)) or str(value).strip() == ""
    except (TypeError, ValueError):
        return False


def _sample_filter(
    valid_frame: pd.DataFrame,
    country_col: str | None,
    language_col: str | None,
) -> tuple[np.ndarray, list[str], pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    n = len(valid_frame)
    included = np.zeros(n, dtype=bool)
    reasons: list[str] = []
    country_rows: dict[str, dict[str, Any]] = {}
    language_rows: dict[str, dict[str, Any]] = {}

    countries = (
        valid_frame[country_col].tolist()
        if country_col is not None
        else [None] * n
    )
    languages = (
        valid_frame[language_col].tolist()
        if language_col is not None
        else [None] * n
    )

    for country, language in zip(countries, languages):
        country_label = "<missing>" if _is_missing(country) else str(country).strip()
        language_label = "<missing>" if _is_missing(language) else str(language).strip()

        country_entry = country_rows.setdefault(
            country_label,
            {
                "country_value": country_label,
                "valid_response_rows": 0,
                "included_via_primary_language": 0,
                "included_via_country_fallback": 0,
                "excluded_rows": 0,
                "canonical_country": _canonical_country(country),
            },
        )
        country_entry["valid_response_rows"] += 1

        if language_col is not None:
            language_entry = language_rows.setdefault(
                language_label,
                {
                    "language_value": language_label,
                    "valid_response_rows": 0,
                    "included_as_english_primary_language": 0,
                    "excluded_rows": 0,
                },
            )
            language_entry["valid_response_rows"] += 1

    for i, (country, language) in enumerate(zip(countries, languages)):
        if language_col is not None and not _is_missing(language):
            if _is_english_language(language):
                included[i] = True
                reasons.append("primary_language_english")
                country_rows[
                    "<missing>" if _is_missing(country) else str(country).strip()
                ]["included_via_primary_language"] += 1
                language_rows[str(language).strip()][
                    "included_as_english_primary_language"
                ] += 1
            else:
                reasons.append("primary_language_not_english_or_unrecognized")
                country_rows[
                    "<missing>" if _is_missing(country) else str(country).strip()
                ]["excluded_rows"] += 1
                language_rows[str(language).strip()]["excluded_rows"] += 1
        else:
            canonical = _canonical_country(country)
            if canonical is not None:
                included[i] = True
                reasons.append("country_english_primary_proxy")
                country_rows[
                    "<missing>" if _is_missing(country) else str(country).strip()
                ]["included_via_country_fallback"] += 1
                if language_col is not None:
                    language_rows["<missing>"]["excluded_rows"] += 0
            else:
                reasons.append("country_not_allowlisted_or_missing")
                country_rows[
                    "<missing>" if _is_missing(country) else str(country).strip()
                ]["excluded_rows"] += 1
                if language_col is not None:
                    language_rows["<missing>"]["excluded_rows"] += 1

    country_audit = pd.DataFrame(country_rows.values()).sort_values(
        "valid_response_rows", ascending=False
    )
    if language_col is not None:
        language_audit = pd.DataFrame(language_rows.values()).sort_values(
            "valid_response_rows", ascending=False
        )
    else:
        language_audit = pd.DataFrame(
            columns=[
                "language_value",
                "valid_response_rows",
                "included_as_english_primary_language",
                "excluded_rows",
            ]
        )

    counts = Counter(reasons)
    summary = {
        "language_column_used": language_col,
        "language_detection": (
            "no_explicit_primary_language_field"
            if language_col is None
            else "explicit_or_detected_primary_language_field"
        ),
        "country_column_used": country_col,
        "valid_response_rows_before_language_country_filter": int(n),
        "included_rows": int(included.sum()),
        "excluded_rows": int((~included).sum()),
        "included_by_reason": dict(counts),
        "country_aliases": {
            name: sorted(aliases) for name, aliases in COUNTRY_ALIASES.items()
        },
        "language_missing_rows_used_country_fallback": int(
            counts.get("country_english_primary_proxy", 0)
            if language_col is not None
            else 0
        ),
    }
    return included, reasons, country_audit, language_audit, summary


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ar = pd.Series(a).rank(method="average").to_numpy(dtype=float)
    br = pd.Series(b).rank(method="average").to_numpy(dtype=float)
    return _safe_corr(ar, br)


def _threshold_suffix(value: float) -> str:
    return f"{value:.2f}".replace(".", "_")


def _pair_metrics(
    empirical: np.ndarray,
    predicted: np.ndarray,
    sign_thresholds: list[float],
) -> dict[str, float | int]:
    empirical = np.asarray(empirical, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    finite = np.isfinite(empirical) & np.isfinite(predicted)
    y = empirical[finite]
    p = predicted[finite]

    result: dict[str, float | int] = {
        "n_pairs": int(len(y)),
        "pair_pearson_r": _safe_corr(y, p),
        "pair_spearman_rho": _spearman(y, p),
        "mean_absolute_error": float(np.mean(np.abs(p - y))) if len(y) else float("nan"),
        "root_mean_squared_error": float(np.sqrt(np.mean((p - y) ** 2))) if len(y) else float("nan"),
        "mean_error_predicted_minus_empirical": float(np.mean(p - y)) if len(y) else float("nan"),
    }

    for threshold in sign_thresholds:
        informative = np.abs(y) > threshold
        yt = np.sign(y[informative])
        pt = np.sign(p[informative])
        suffix = _threshold_suffix(threshold)
        if len(yt):
            accuracy = float(np.mean(yt == pt))
            positive = yt > 0
            negative = yt < 0
            recalls = []
            if positive.any():
                recalls.append(float(np.mean(pt[positive] > 0)))
            if negative.any():
                recalls.append(float(np.mean(pt[negative] < 0)))
            balanced = float(np.mean(recalls)) if len(recalls) == 2 else float("nan")
            positive_recall = float(np.mean(pt[positive] > 0)) if positive.any() else float("nan")
            negative_recall = float(np.mean(pt[negative] < 0)) if negative.any() else float("nan")
        else:
            accuracy = balanced = positive_recall = negative_recall = float("nan")

        result[f"sign_accuracy_r_abs_gt_{suffix}"] = accuracy
        result[f"balanced_sign_accuracy_r_abs_gt_{suffix}"] = balanced
        result[f"positive_sign_recall_r_abs_gt_{suffix}"] = positive_recall
        result[f"negative_sign_recall_r_abs_gt_{suffix}"] = negative_recall
        result[f"sign_coverage_r_abs_gt_{suffix}"] = (
            float(informative.mean()) if len(y) else float("nan")
        )
    return result


def _matrix_pair_values(matrix: np.ndarray, upper_i: np.ndarray, upper_j: np.ndarray) -> np.ndarray:
    return np.asarray(matrix, dtype=float)[upper_i, upper_j]


def _write_matrix(path: Path, items: list[str], matrix: np.ndarray) -> None:
    pd.DataFrame(matrix, index=items, columns=items).to_csv(path, index=True)


def _method_info(name: str) -> dict[str, Any]:
    metadata_informed = (
        name.startswith(("5_", "6_", "7_", "8_"))
        or "domain" in name
        or "facet" in name
        or "nested" in name
    )
    if "dot_product" in name:
        family = "dot_product"
    elif "zca" in name.casefold():
        family = "zca_whitening"
    elif "abtt" in name.casefold() or "droptop" in name.casefold():
        family = "principal_component_removal"
    elif "center" in name.casefold():
        family = "centering"
    elif name.startswith(("1_", "raw")):
        family = "raw_cosine"
    else:
        family = "content_aware_or_composite"
    return {
        "method_family": family,
        "uses_domain_or_facet_labels": bool(metadata_informed),
    }


def _build_similarity_conditions(
    embeddings: np.ndarray,
    items: list[str],
    domain_of: dict[str, str],
    facet_of: dict[str, str],
    include_parameter_sensitivity: bool,
) -> dict[str, np.ndarray]:
    conditions: dict[str, np.ndarray] = {
        "dot_product": embeddings @ embeddings.T,
    }

    blind = compute_content_blind_similarities(embeddings)
    conditions.update(blind)
    aware = compute_content_aware_similarities(
        embeddings,
        items,
        domain_of,
        facet_of,
        content_blind=blind,
    )
    conditions.update(aware)

    if include_parameter_sensitivity:
        for m in (1, 2, 3):
            transformed = drop_top_pcs(embeddings, m=m)
            base = cosine_similarity_matrix(transformed)
            by_domain = cosine_similarity_matrix(
                group_center(transformed, items, domain_of)
            )
            by_facet = cosine_similarity_matrix(
                group_center(transformed, items, facet_of)
            )
            nested = splice_by_scope(
                base, by_domain, by_facet, items, domain_of, facet_of
            )
            conditions[f"sensitivity_abtt_m{m}"] = base
            conditions[f"sensitivity_domain_abtt_m{m}"] = by_domain
            conditions[f"sensitivity_facet_abtt_m{m}"] = by_facet
            conditions[f"sensitivity_nested_abtt_m{m}"] = nested

        for alpha in (0.25, 0.50, 0.75, 1.00):
            transformed = zca_whiten(
                embeddings, alpha=alpha, eps_frac=0.01
            )
            base = cosine_similarity_matrix(transformed)
            by_domain = cosine_similarity_matrix(
                group_center(transformed, items, domain_of)
            )
            by_facet = cosine_similarity_matrix(
                group_center(transformed, items, facet_of)
            )
            nested = splice_by_scope(
                base, by_domain, by_facet, items, domain_of, facet_of
            )
            label = f"{alpha:.2f}".replace(".", "p")
            conditions[f"sensitivity_zca_alpha_{label}"] = base
            conditions[f"sensitivity_domain_zca_alpha_{label}"] = by_domain
            conditions[f"sensitivity_facet_zca_alpha_{label}"] = by_facet
            conditions[f"sensitivity_nested_zca_alpha_{label}"] = nested

    for name, matrix in conditions.items():
        if matrix.shape != (len(items), len(items)):
            raise ValueError(
                f"Condition {name!r} has shape {matrix.shape}; expected "
                f"{(len(items), len(items))}."
            )
        if not np.isfinite(matrix).all():
            raise ValueError(f"Condition {name!r} contains non-finite values.")
    return conditions


def _roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = pd.Series(scores).rank(method="average").to_numpy(dtype=float)
    positive_rank_sum = float(ranks[labels].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _evaluate_structural_recovery(
    model_name: str,
    conditions: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    upper_i: np.ndarray,
    upper_j: np.ndarray,
    same_facet: np.ndarray,
    same_domain: np.ndarray,
    same_domain_other_facet: np.ndarray,
    different_domain: np.ndarray,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    auc_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    structural_labels = {
        "same_facet_vs_all_other_pairs": same_facet,
        "same_domain_vs_other_domains": same_domain,
        "same_facet_vs_other_facets_within_domain": same_facet & same_domain,
    }
    group_masks = {
        "same_facet": same_facet,
        "same_domain_other_facet": same_domain_other_facet,
        "different_domain": different_domain,
    }

    for target_name, target_matrix in targets.items():
        empirical = _matrix_pair_values(target_matrix, upper_i, upper_j)
        for condition_name, matrix in conditions.items():
            predicted = _matrix_pair_values(matrix, upper_i, upper_j)
            info = _method_info(condition_name)
            for label_name, labels in structural_labels.items():
                if label_name == "same_facet_vs_other_facets_within_domain":
                    mask = same_facet | same_domain_other_facet
                    auc = _roc_auc(predicted[mask], same_facet[mask])
                    n_pairs = int(mask.sum())
                else:
                    auc = _roc_auc(predicted, labels)
                    n_pairs = int(len(labels))
                auc_rows.append({
                    "model": model_name,
                    "condition": condition_name,
                    "target": target_name,
                    "structure": label_name,
                    "auc": auc,
                    "n_pairs": n_pairs,
                    **info,
                })
            for group_name, mask in group_masks.items():
                group_rows.append({
                    "model": model_name,
                    "condition": condition_name,
                    "target": target_name,
                    "pair_group": group_name,
                    "n_pairs": int(mask.sum()),
                    "mean_method_similarity": float(np.mean(predicted[mask])) if mask.any() else float("nan"),
                    "mean_empirical_correlation": float(np.mean(empirical[mask])) if mask.any() else float("nan"),
                    **info,
                })

        for label_name, labels in structural_labels.items():
            if label_name == "same_facet_vs_other_facets_within_domain":
                mask = same_facet | same_domain_other_facet
                auc = _roc_auc(empirical[mask], same_facet[mask])
                n_pairs = int(mask.sum())
            else:
                auc = _roc_auc(empirical, labels)
                n_pairs = int(len(labels))
            auc_rows.append({
                "model": model_name,
                "condition": "empirical_ground_truth",
                "target": target_name,
                "structure": label_name,
                "auc": auc,
                "n_pairs": n_pairs,
                "method_family": "empirical_reference",
                "uses_domain_or_facet_labels": False,
            })
    return auc_rows, group_rows


def _cross_validated_calibration(
    model_name: str,
    conditions: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    upper_i: np.ndarray,
    upper_j: np.ndarray,
    folds: int,
    seed: int,
    sign_thresholds: list[float],
) -> list[dict[str, Any]]:
    n_items = int(upper_j.max()) + 1
    if folds < 2 or folds > n_items // 2:
        raise ValueError(
            "Item-disjoint cross-validation folds must be between 2 and half "
            "the number of items."
        )
    rng = np.random.default_rng(seed)
    assignment = np.empty(n_items, dtype=int)
    permutation = rng.permutation(n_items)
    assignment[permutation] = np.arange(n_items) % folds
    rows: list[dict[str, Any]] = []

    for target_name, target_matrix in targets.items():
        empirical = _matrix_pair_values(target_matrix, upper_i, upper_j)
        for condition_name, matrix in conditions.items():
            similarity = _matrix_pair_values(matrix, upper_i, upper_j)
            info = _method_info(condition_name)
            for fold in range(folds):
                held_out_items = assignment == fold
                training_items = ~held_out_items
                test = held_out_items[upper_i] & held_out_items[upper_j]
                train_candidates = training_items[upper_i] & training_items[upper_j]
                fit = train_candidates & np.isfinite(empirical) & np.isfinite(similarity)
                if fit.sum() < 2 or not test.any():
                    raise ValueError(
                        f"Fold {fold + 1} has too few finite training pairs or "
                        "no held-out item pairs."
                    )
                design = np.column_stack(
                    (np.ones(int(fit.sum())), similarity[fit])
                )
                coefficients, *_ = np.linalg.lstsq(
                    design, empirical[fit], rcond=None
                )
                calibrated = (
                    coefficients[0] + coefficients[1] * similarity[test]
                )
                cross_fold_pairs = ~(train_candidates | test)

                row: dict[str, Any] = {
                    "model": model_name,
                    "condition": condition_name,
                    "target": target_name,
                    "fold": fold + 1,
                    "training_items": int(training_items.sum()),
                    "held_out_items": int(held_out_items.sum()),
                    "training_pairs": int(fit.sum()),
                    "held_out_pairs": int(test.sum()),
                    "cross_fold_pairs_omitted": int(cross_fold_pairs.sum()),
                    "calibration_intercept": float(coefficients[0]),
                    "calibration_slope": float(coefficients[1]),
                    "calibration_type": "affine_item_disjoint_pair_prediction_baseline_not_embedding_transform",
                    **info,
                }
                for key, value in _pair_metrics(
                    empirical[test], similarity[test], sign_thresholds
                ).items():
                    row[f"direct_{key}"] = value
                for key, value in _pair_metrics(
                    empirical[test], calibrated, sign_thresholds
                ).items():
                    row[f"calibrated_{key}"] = value
                rows.append(row)
    return rows


def _parse_embedding_specs(specs: list[str] | None) -> list[tuple[str, Path]]:
    if not specs:
        return [("all-mpnet-base-v2", PROJECT_ROOT / "data" / "derived" / "embeddings.csv")]
    parsed: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for spec in specs:
        if "=" not in spec:
            raise ValueError(
                "Each --embedding must use NAME=PATH, for example "
                "--embedding mpnet=data/derived/embeddings.csv."
            )
        name, raw_path = spec.split("=", 1)
        name = name.strip()
        path = Path(raw_path.strip())
        if not name or not raw_path.strip():
            raise ValueError(f"Invalid --embedding value: {spec!r}")
        if name in seen:
            raise ValueError(f"Embedding name {name!r} was supplied more than once.")
        seen.add(name)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        parsed.append((name, path))
    return parsed


def _correlation_targets(
    response_values: pd.DataFrame,
    metadata: pd.DataFrame,
    included: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    selected = response_values.loc[included, ITEM_COLUMNS].astype(float).reset_index(drop=True)
    if len(selected) < 3:
        raise ValueError(
            f"Only {len(selected)} respondents remain after filtering; at least 3 are needed."
        )

    keyed = selected.copy()
    minus_mask = metadata["keyed"].astype(str).str.casefold().to_numpy() == "minus"
    minus_columns = [ITEM_COLUMNS[i] for i, is_minus in enumerate(minus_mask) if is_minus]
    if len(minus_columns) != 148:
        raise ValueError(
            f"Expected 148 minus-keyed items from the verified IPIP-NEO-300 key; "
            f"found {len(minus_columns)}."
        )
    keyed.loc[:, minus_columns] = REVERSE_SCORE - keyed.loc[:, minus_columns]

    targets = {
        "raw_pearson": selected.corr(method="pearson").to_numpy(dtype=float),
        "raw_spearman": selected.corr(method="spearman").to_numpy(dtype=float),
        "keyed_pearson": keyed.corr(method="pearson").to_numpy(dtype=float),
        "keyed_spearman": keyed.corr(method="spearman").to_numpy(dtype=float),
    }
    details = {
        "included_respondents": int(len(selected)),
        "item_count": int(selected.shape[1]),
        "minus_keyed_item_count": int(len(minus_columns)),
        "keyed_sensitivity_transform": "minus-keyed item response = 6 - raw response",
        "primary_empirical_target": "Pearson correlations of raw 1-to-5 item responses",
        "ordinal_sensitivity": "Spearman correlations of raw and keyed item responses",
        "published_domain_facet_score_columns_used": False,
    }
    return targets, details


def _metric_rows(
    model_name: str,
    conditions: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    upper_i: np.ndarray,
    upper_j: np.ndarray,
    scopes: dict[str, np.ndarray],
    sign_thresholds: list[float],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for target_name, target_matrix in targets.items():
        empirical = _matrix_pair_values(target_matrix, upper_i, upper_j)
        for condition_name, matrix in conditions.items():
            predicted = _matrix_pair_values(matrix, upper_i, upper_j)
            info = _method_info(condition_name)
            for scope_name, mask in scopes.items():
                row = {
                    "model": model_name,
                    "condition": condition_name,
                    "target": target_name,
                    "pair_scope": scope_name,
                    **info,
                    **_pair_metrics(empirical[mask], predicted[mask], sign_thresholds),
                }
                rows.append(row)
    return rows


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run_validation(
    input_path: Path,
    embedding_specs: list[tuple[str, Path]],
    output_dir: Path,
    country_column: str = "country",
    language_column: str | None = None,
    sign_thresholds: list[float] | None = None,
    folds: int = 5,
    seed: int = 20261130,
    include_parameter_sensitivity: bool = True,
) -> dict[str, Any]:
    thresholds = sign_thresholds or [0.0, 0.05, 0.10]
    if any(threshold < 0 for threshold in thresholds):
        raise ValueError("Sign thresholds must be non-negative.")
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = PROJECT_ROOT / "data" / "metadata" / "item_metadata.csv"
    metadata = load_item_metadata(str(metadata_path)).reset_index()
    items = metadata["item"].astype(str).tolist()
    if len(items) != 300 or len(set(items)) != 300:
        raise ValueError("Item metadata must contain 300 unique item texts.")
    if not set(metadata["keyed"].astype(str).str.casefold()).issubset({"plus", "minus"}):
        raise ValueError("Every item must be labelled plus or minus keyed.")

    frame, country_col, language_col_used, generic_language_present, language_source = _read_input(
        input_path, country_column, language_column
    )
    numeric, response_valid, response_audit = _response_quality(frame)
    valid_frame = frame.loc[response_valid].reset_index(drop=True)
    valid_numeric = numeric.loc[response_valid, ITEM_COLUMNS].reset_index(drop=True)
    included, reasons, country_audit, language_audit, filter_audit = _sample_filter(
        valid_frame, country_col, language_col_used
    )
    if not included.any():
        raise ValueError("No respondents remain after response-quality and English-sample filters.")

    country_audit.to_csv(output_dir / "country_filter_audit.csv", index=False)
    language_audit.to_csv(output_dir / "language_filter_audit.csv", index=False)

    targets, target_details = _correlation_targets(valid_numeric, metadata, included)
    for target_name, matrix in targets.items():
        _write_matrix(
            output_dir / f"empirical_item_correlations_{target_name}.csv",
            items,
            matrix,
        )

    upper_i, upper_j = np.triu_indices(len(items), k=1)
    domain_labels = metadata["domain"].astype(str).to_numpy()
    facet_labels = metadata["facet_code"].astype(str).to_numpy()
    keyed_labels = metadata["keyed"].astype(str).str.casefold().to_numpy()
    same_facet = facet_labels[upper_i] == facet_labels[upper_j]
    same_domain = domain_labels[upper_i] == domain_labels[upper_j]
    same_domain_other_facet = same_domain & ~same_facet
    different_domain = ~same_domain
    opposite_keying = keyed_labels[upper_i] != keyed_labels[upper_j]
    same_keying = ~opposite_keying
    scopes = {
        "all_unique_pairs": np.ones(len(upper_i), dtype=bool),
        "same_facet": same_facet,
        "same_domain_other_facet": same_domain_other_facet,
        "different_domain": different_domain,
        "opposite_keyed": opposite_keying,
        "same_keyed": same_keying,
    }

    all_metric_rows: list[dict[str, Any]] = []
    all_structure_auc_rows: list[dict[str, Any]] = []
    all_structure_group_rows: list[dict[str, Any]] = []
    all_calibration_rows: list[dict[str, Any]] = []
    model_audits: list[dict[str, Any]] = []

    domain_of = dict(zip(metadata["item"], metadata["domain"]))
    facet_of = dict(zip(metadata["item"], metadata["facet_code"]))

    for model_name, embedding_path in embedding_specs:
        if not embedding_path.is_file():
            raise FileNotFoundError(
                f"Embedding file not found: {embedding_path}. Run "
                "python code/foundations.py --mode embeddings first, or pass "
                "an existing CSV with --embedding NAME=PATH."
            )
        loaded_items, embeddings = load_embeddings(
            str(embedding_path), expected_items=items
        )
        if loaded_items != items:
            raise ValueError(f"Embedding item order does not match metadata for {model_name!r}.")

        conditions = _build_similarity_conditions(
            embeddings,
            items,
            domain_of,
            facet_of,
            include_parameter_sensitivity=include_parameter_sensitivity,
        )
        all_metric_rows.extend(
            _metric_rows(
                model_name,
                conditions,
                targets,
                upper_i,
                upper_j,
                scopes,
                thresholds,
            )
        )
        auc_rows, group_rows = _evaluate_structural_recovery(
            model_name,
            conditions,
            targets,
            upper_i,
            upper_j,
            same_facet,
            same_domain,
            same_domain_other_facet,
            different_domain,
        )
        all_structure_auc_rows.extend(auc_rows)
        all_structure_group_rows.extend(group_rows)
        all_calibration_rows.extend(
            _cross_validated_calibration(
                model_name,
                conditions,
                targets,
                upper_i,
                upper_j,
                folds,
                seed,
                thresholds,
            )
        )

        norms = np.linalg.norm(embeddings, axis=1)
        model_audits.append({
            "model": model_name,
            "embedding_file": embedding_path.name,
            "embedding_dimensions": int(embeddings.shape[1]),
            "item_count": int(embeddings.shape[0]),
            "minimum_embedding_norm": float(norms.min()),
            "maximum_embedding_norm": float(norms.max()),
            "condition_count": int(len(conditions)),
            "methods_using_domain_or_facet_labels": [
                name for name in conditions if _method_info(name)["uses_domain_or_facet_labels"]
            ],
        })

    pd.DataFrame(all_metric_rows).to_csv(output_dir / "method_metrics.csv", index=False)
    pd.DataFrame(all_structure_auc_rows).to_csv(
        output_dir / "structural_recovery_auc.csv", index=False
    )
    pd.DataFrame(all_structure_group_rows).to_csv(
        output_dir / "structural_recovery_group_means.csv", index=False
    )
    pd.DataFrame(all_calibration_rows).to_csv(
        output_dir / "out_of_sample_pair_calibration.csv", index=False
    )

    response_audit.update({
        "input_file": str(input_path),
        "valid_rows_after_response_quality": int(response_valid.sum()),
    })
    filter_audit.update({
        "language_column_used": language_col_used,
        "language_detection": language_source or "no_explicit_primary_language_field",
        "generic_language_field_present_but_not_assumed_primary": bool(
            generic_language_present and language_col_used is None
        ),
        "country_column_used": country_col,
        "filter_policy": (
            "Use a nonblank primary-language value when available; include only "
            "English. For blank or unavailable primary language, use the explicit "
            "six-country allowlist as a proxy."
        ),
        "respondents_included": int(included.sum()),
        "respondents_excluded_by_english_filter": int((~included).sum()),
        "decision_counts": dict(Counter(reasons)),
    })

    report = {
        "input_audit": response_audit,
        "english_sample_filter": filter_audit,
        "target_definitions": target_details,
        "item_mapping_assumption": (
            "i1 through i300 are read in numeric item order and aligned to the "
            "canonical row order in data/metadata/item_metadata.csv."
        ),
        "scoring_note": (
            "The dataset's added domain/facet score columns are ignored. Raw item "
            "responses are the primary target; the separately keyed sensitivity "
            "matrix uses 6 - response for the 148 minus-keyed items."
        ),
        "pair_evaluation": {
            "unique_unordered_item_pairs": int(len(upper_i)),
            "sign_thresholds": thresholds,
            "zero_or_near_zero_empirical_correlations": (
                "excluded from thresholded sign accuracy when abs(r) is not greater "
                "than the threshold; coverage is reported"
            ),
            "out_of_sample_design": (
                f"{folds}-fold item-disjoint split with seed {seed}; each held-out fold "
                "contains pairs whose two items are excluded from coefficient "
                "fitting. Training uses pairs whose two items are among the "
                "remaining items, and cross-fold pairs are omitted. Geometric "
                "corrections use all item embeddings, so this evaluates held-out-item "
                "pair calibration, not a transformation fitted on a separate item "
                "pool. The affine mapping is a supervised prediction baseline, "
                "not an embedding transformation."
            ),
            "ordinal_sensitivity": "Raw and keyed Spearman correlation targets are included.",
        },
        "models": model_audits,
        "outputs": [
            "country_filter_audit.csv",
            "language_filter_audit.csv",
            "empirical_item_correlations_raw_pearson.csv",
            "empirical_item_correlations_raw_spearman.csv",
            "empirical_item_correlations_keyed_pearson.csv",
            "empirical_item_correlations_keyed_spearman.csv",
            "method_metrics.csv",
            "structural_recovery_auc.csv",
            "structural_recovery_group_means.csv",
            "out_of_sample_pair_calibration.csv",
            "validation_report.json",
        ],
    }
    _write_json(output_dir / "validation_report.json", report)

    print(f"Source rows: {response_audit['source_rows']}")
    print(f"Valid 1-to-5 complete responses: {response_audit['valid_complete_1_to_5_rows']}")
    print(f"English-eligible respondents: {int(included.sum())}")
    print(f"Language field: {language_col_used or 'not present; country fallback used'}")
    print(f"Empirical item pairs: {len(upper_i)}")
    print(f"Models evaluated: {len(embedding_specs)}")
    print(f"Aggregate validation outputs: {output_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare embedding similarities with raw and key-aligned IPIP-300 "
            "item-response relationships."
        )
    )
    parser.add_argument(
        "--input",
        default="data/raw/IPIP300-SCORES.parquet",
        help="CSV or Parquet dataset with raw i1 through i300 response columns.",
    )
    parser.add_argument(
        "--embedding",
        action="append",
        default=None,
        metavar="NAME=PATH",
        help=(
            "Embedding CSV and label. Repeat for multiple models; defaults to "
            "all-mpnet-base-v2=data/derived/embeddings.csv."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="data/derived/validation",
        help="Directory for aggregate reports and correlation matrices.",
    )
    parser.add_argument(
        "--country-column",
        default="country",
        help="Country field used when primary-language information is missing.",
    )
    parser.add_argument(
        "--language-column",
        default=None,
        help=(
            "Explicit primary-language field. Otherwise, fields named primary_language, "
            "first_language, native_language, mother_tongue, language_primary, primary_lang, "
            "or l1 are detected automatically. A generic 'language' field is not assumed "
            "to mean primary language."
        ),
    )
    parser.add_argument(
        "--sign-thresholds",
        nargs="+",
        type=float,
        default=[0.0, 0.05, 0.10],
        help="Empirical |r| cutoffs for sign accuracy; all cutoffs and coverage are reported.",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=5,
        help="Number of held-out item-pair folds for affine calibration (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261130,
        help="Seed for reproducible pair-level fold assignment.",
    )
    parser.add_argument(
        "--no-parameter-sensitivity",
        action="store_true",
        help="Skip the ABTT m=1,2,3 and ZCA alpha=0.25,0.50,0.75,1.00 sensitivity grid.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir

    try:
        specs = _parse_embedding_specs(args.embedding)
        run_validation(
            input_path=input_path,
            embedding_specs=specs,
            output_dir=output_dir,
            country_column=args.country_column,
            language_column=args.language_column,
            sign_thresholds=args.sign_thresholds,
            folds=args.folds,
            seed=args.seed,
            include_parameter_sensitivity=not args.no_parameter_sensitivity,
        )
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
