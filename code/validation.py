"""Run the full response-based comparison for methods 1–8."""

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
    DEFAULT_EMBEDDING_MODEL,
    cosine_similarity_matrix,
    drop_top_pcs,
    ensure_embeddings,
    group_center,
    load_embeddings,
    load_item_metadata,
    save_similarity_csv,
    splice_by_scope,
    zca_whiten,
)
from content_blind_corrections import compute_content_blind_similarities
from content_aware_corrections import compute_content_aware_similarities


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ITEM_COLUMNS = [f"i{i}" for i in range(1, 301)]
REVERSE_SCORE = 6.0
METHOD_ORDER = [
    "1_raw_cosine",
    "2_mean_centered",
    "3_drop_top_pc",
    "4_zca_half_whitened",
    "5_domain_centered",
    "6_facet_centered",
    "7_nested_drop_top",
    "8_nested_zca",
]

PRIMARY_LANGUAGE_FIELD_NAMES = {
    "primary_language", "language_primary", "primary_lang", "first_language",
    "native_language", "mother_tongue", "l1",
}
ENGLISH_LANGUAGE_VALUES = {
    "english", "english-language", "en", "eng", "en-us", "en-gb", "en-ca",
    "en-au", "en-nz", "en-ie", "english-us", "english-gb", "english-ca",
    "english-au", "english-nz", "english-ie", "english-united-states",
    "english-united-kingdom", "english-canada", "english-australia",
    "english-new-zealand", "english-ireland",
}
COUNTRY_ALIASES = {
    "United States": {
        "usa", "us", "united states", "united states of america", "united states america",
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
_COUNTRY_LOOKUP = {
    re.sub(r"[^a-z0-9]+", "", alias.casefold()): country
    for country, aliases in COUNTRY_ALIASES.items()
    for alias in aliases
}
METHOD_INFO = {
    "1_raw_cosine": ("baseline", False),
    "2_mean_centered": ("global correction", False),
    "3_drop_top_pc": ("global correction", False),
    "4_zca_half_whitened": ("global correction", False),
    "5_domain_centered": ("domain-informed correction", True),
    "6_facet_centered": ("facet-informed correction", True),
    "7_nested_drop_top": ("nested correction", True),
    "8_nested_zca": ("nested correction", True),
}


def _normalise_field(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).casefold()).strip("_")


def _normalise_value(value: object) -> str:
    return "" if value is None or pd.isna(value) else str(value).strip().casefold()


def _country_name(value: object) -> str | None:
    key = re.sub(r"[^a-z0-9]+", "", _normalise_value(value))
    return _COUNTRY_LOOKUP.get(key)


def _is_english(value: object) -> bool:
    key = re.sub(r"[\s_]+", "-", _normalise_value(value))
    key = re.sub(r"[()]", "", key).strip("-")
    return key in ENGLISH_LANGUAGE_VALUES


def _find_column(columns: list[str], requested: str | None) -> str | None:
    if requested is None:
        return None
    found = [name for name in columns if name.casefold() == requested.casefold()]
    if len(found) > 1:
        raise ValueError(f"More than one column matches {requested!r}.")
    return found[0] if found else None


def _choose_language_column(
    columns: list[str], requested: str | None
) -> tuple[str | None, str | None]:
    if requested:
        found = _find_column(columns, requested)
        if found is None:
            raise ValueError(f"Language column {requested!r} is absent.")
        return found, "explicit"
    found = [
        name for name in columns
        if _normalise_field(name) in PRIMARY_LANGUAGE_FIELD_NAMES
    ]
    if len(found) > 1:
        raise ValueError(
            "Several primary-language fields were found. Select one with "
            "--language-column after checking its meaning."
        )
    return (found[0], "detected_primary_language") if found else (None, None)


def _read_dataset(
    path: Path, country_column: str, language_column: str | None
) -> tuple[pd.DataFrame, str | None, str | None, bool, str | None]:
    if not path.is_file():
        raise FileNotFoundError(f"Response dataset not found: {path}")
    if path.suffix.casefold() == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError("Parquet input needs pyarrow; install it with pip install pyarrow.") from exc
        columns = list(pq.ParquetFile(path).schema_arrow.names)
    elif path.suffix.casefold() == ".csv":
        columns = list(pd.read_csv(path, nrows=0).columns)
    else:
        raise ValueError("Response input must be a CSV or Parquet file.")

    duplicates = sorted({name for name in columns if columns.count(name) > 1})
    if duplicates:
        raise ValueError(f"Response data has duplicate columns: {duplicates}")
    missing = [name for name in ITEM_COLUMNS if name not in columns]
    if missing:
        raise ValueError(f"Response data is missing item columns, including {missing[:5]}.")

    language, language_source = _choose_language_column(columns, language_column)
    country = _find_column(columns, country_column)
    generic_language_present = any(_normalise_field(name) == "language" for name in columns)
    if language is None and country is None:
        raise ValueError("The data needs a primary-language field or a country field.")

    selected = ITEM_COLUMNS.copy()
    selected.extend(name for name in (country, language) if name and name not in selected)
    if path.suffix.casefold() == ".parquet":
        frame = pd.read_parquet(path, columns=selected)
    else:
        frame = pd.read_csv(path, usecols=selected, low_memory=False)

    if language and country is None:
        missing_language = frame[language].isna() | (frame[language].astype(str).str.strip() == "")
        if missing_language.any():
            raise ValueError(
                f"{int(missing_language.sum())} rows lack {language!r}, and no country "
                "column is available for the required fallback."
            )
    return frame, country, language, generic_language_present, language_source


def _check_responses(frame: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, dict[str, int]]:
    numeric = frame[ITEM_COLUMNS].apply(pd.to_numeric, errors="coerce")
    values = numeric.to_numpy(dtype=float)
    finite = np.isfinite(values)
    missing = ~finite.all(axis=1)
    zero = (values == 0).any(axis=1)
    noninteger = (finite & (np.abs(values - np.rint(values)) > 1e-8)).any(axis=1)
    out_of_range = (finite & ((values < 1) | (values > 5))).any(axis=1)
    valid = ~(missing | zero | noninteger | out_of_range)
    audit = {
        "source_rows": int(len(frame)),
        "valid_complete_integer_1_to_5_rows": int(valid.sum()),
        "excluded_invalid_response_rows": int((~valid).sum()),
        "rows_with_missing_or_nonnumeric_item": int(missing.sum()),
        "rows_with_zero_item": int(zero.sum()),
        "rows_with_noninteger_item": int(noninteger.sum()),
        "rows_with_item_outside_1_to_5": int(out_of_range.sum()),
    }
    return numeric, valid, audit


def _is_missing(value: object) -> bool:
    return value is None or pd.isna(value) or str(value).strip() == ""


def _filter_english_sample(
    valid_frame: pd.DataFrame, country_column: str | None, language_column: str | None
) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    included = np.zeros(len(valid_frame), dtype=bool)
    reasons: list[str] = []
    country_rows: dict[str, dict[str, Any]] = {}
    language_rows: dict[str, dict[str, Any]] = {}

    countries = valid_frame[country_column].tolist() if country_column else [None] * len(valid_frame)
    languages = valid_frame[language_column].tolist() if language_column else [None] * len(valid_frame)
    for country, language in zip(countries, languages):
        country_label = "<missing>" if _is_missing(country) else str(country).strip()
        language_label = "<missing>" if _is_missing(language) else str(language).strip()
        row = country_rows.setdefault(country_label, {
            "country_value": country_label,
            "valid_response_rows": 0,
            "included_via_primary_language": 0,
            "included_via_country_fallback": 0,
            "excluded_rows": 0,
            "allowlisted_country": _country_name(country) or "",
        })
        row["valid_response_rows"] += 1
        if language_column:
            lang_row = language_rows.setdefault(language_label, {
                "language_value": language_label,
                "valid_response_rows": 0,
                "included_as_english_primary_language": 0,
                "included_via_country_fallback": 0,
                "excluded_rows": 0,
            })
            lang_row["valid_response_rows"] += 1

    for i, (country, language) in enumerate(zip(countries, languages)):
        country_label = "<missing>" if _is_missing(country) else str(country).strip()
        language_label = "<missing>" if _is_missing(language) else str(language).strip()
        if language_column and not _is_missing(language):
            keep = _is_english(language)
            reason = "english_primary_language" if keep else "primary_language_not_english"
            if keep:
                country_rows[country_label]["included_via_primary_language"] += 1
                language_rows[language_label]["included_as_english_primary_language"] += 1
            else:
                country_rows[country_label]["excluded_rows"] += 1
                language_rows[language_label]["excluded_rows"] += 1
        else:
            keep = _country_name(country) is not None
            reason = "english_speaking_country_proxy" if keep else "country_not_allowlisted_or_missing"
            if keep:
                country_rows[country_label]["included_via_country_fallback"] += 1
            else:
                country_rows[country_label]["excluded_rows"] += 1
            if language_column:
                language_rows[language_label]["included_via_country_fallback"] += int(keep)
                language_rows[language_label]["excluded_rows"] += int(not keep)
        included[i] = keep
        reasons.append(reason)

    country_audit = pd.DataFrame(country_rows.values())
    language_audit = pd.DataFrame(
        language_rows.values(),
        columns=[
            "language_value",
            "valid_response_rows",
            "included_as_english_primary_language",
            "included_via_country_fallback",
            "excluded_rows",
        ],
    )
    if not country_audit.empty:
        country_audit = country_audit.sort_values("valid_response_rows", ascending=False)
    if not language_audit.empty:
        language_audit = language_audit.sort_values("valid_response_rows", ascending=False)
    summary = {
        "country_column_used": country_column,
        "primary_language_column_used": language_column,
        "valid_response_rows_before_english_filter": int(len(valid_frame)),
        "included_rows": int(included.sum()),
        "excluded_rows": int((~included).sum()),
        "included_by_reason": dict(Counter(reasons)),
        "country_fallback_allowlist": {key: sorted(value) for key, value in COUNTRY_ALIASES.items()},
        "missing_language_rows_included_by_country": int(
            Counter(reasons).get("english_speaking_country_proxy", 0)
        ),
    }
    return included, country_audit, language_audit, summary


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _rank(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average").to_numpy(dtype=float)


def _pair_metrics(
    empirical: np.ndarray, predicted: np.ndarray, sign_thresholds: list[float]
) -> dict[str, float | int]:
    empirical = np.asarray(empirical, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    valid = np.isfinite(empirical) & np.isfinite(predicted)
    truth, estimate = empirical[valid], predicted[valid]
    result: dict[str, float | int] = {
        "n_pairs": int(len(truth)),
        "pair_pearson_r": _corr(truth, estimate),
        "pair_spearman_rho": _corr(_rank(truth), _rank(estimate)) if len(truth) else float("nan"),
        "mae": float(np.mean(np.abs(estimate - truth))) if len(truth) else float("nan"),
        "rmse": float(np.sqrt(np.mean((estimate - truth) ** 2))) if len(truth) else float("nan"),
        "mean_error": float(np.mean(estimate - truth)) if len(truth) else float("nan"),
    }
    for threshold in sign_thresholds:
        informative = np.abs(truth) > threshold
        y, p = np.sign(truth[informative]), np.sign(estimate[informative])
        suffix = f"{threshold:.2f}".replace(".", "_")
        result[f"sign_accuracy_abs_r_gt_{suffix}"] = (
            float(np.mean(y == p)) if len(y) else float("nan")
        )
        positive, negative = y > 0, y < 0
        recalls = []
        if positive.any():
            recalls.append(float(np.mean(p[positive] > 0)))
        if negative.any():
            recalls.append(float(np.mean(p[negative] < 0)))
        result[f"balanced_sign_accuracy_abs_r_gt_{suffix}"] = (
            float(np.mean(recalls)) if len(recalls) == 2 else float("nan")
        )
        result[f"positive_recall_abs_r_gt_{suffix}"] = (
            float(np.mean(p[positive] > 0)) if positive.any() else float("nan")
        )
        result[f"negative_recall_abs_r_gt_{suffix}"] = (
            float(np.mean(p[negative] < 0)) if negative.any() else float("nan")
        )
        result[f"sign_coverage_abs_r_gt_{suffix}"] = (
            float(informative.mean()) if len(truth) else float("nan")
        )
    return result


def _write_matrix(path: Path, items: list[str], matrix: np.ndarray) -> None:
    pd.DataFrame(matrix, index=items, columns=items).to_csv(path)


def _correlation_targets(
    numeric_responses: pd.DataFrame, metadata: pd.DataFrame, included: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    selected = numeric_responses.loc[included, ITEM_COLUMNS].astype(float).reset_index(drop=True)
    if len(selected) < 3:
        raise ValueError("Fewer than three respondents remain after filtering.")

    keyed = selected.copy()
    minus_mask = metadata["keyed"].astype(str).str.casefold().to_numpy() == "minus"
    minus_columns = [ITEM_COLUMNS[i] for i, minus in enumerate(minus_mask) if minus]
    if len(minus_columns) != 148:
        raise ValueError(f"Expected 148 minus-keyed items; found {len(minus_columns)}.")
    keyed.loc[:, minus_columns] = REVERSE_SCORE - keyed.loc[:, minus_columns]

    targets = {
        "raw_pearson": selected.corr(method="pearson").to_numpy(dtype=float),
        "raw_spearman": selected.corr(method="spearman").to_numpy(dtype=float),
        "keyed_pearson": keyed.corr(method="pearson").to_numpy(dtype=float),
        "keyed_spearman": keyed.corr(method="spearman").to_numpy(dtype=float),
    }
    details = {
        "respondents": int(len(selected)),
        "items": int(selected.shape[1]),
        "primary_target": "Pearson correlation of unrecoded 1-to-5 item responses",
        "primary_target_scoring": "No reverse-key multiplier or item weights are applied.",
        "sensitivity_targets": (
            "Spearman correlations and correlations after minus-keyed items are recoded as 6 - response."
        ),
        "minus_keyed_items_recoded_for_sensitivity": int(len(minus_columns)),
        "published_total_or_facet_scores_used": False,
    }
    return targets, details


def _all_methods(
    embeddings: np.ndarray, items: list[str], metadata: pd.DataFrame
) -> dict[str, np.ndarray]:
    domain_of = metadata["domain"].to_dict()
    facet_of = metadata["facet_code"].to_dict()
    blind = compute_content_blind_similarities(embeddings)
    aware = compute_content_aware_similarities(
        embeddings, items, domain_of, facet_of, content_blind=blind
    )
    methods = {**blind, **aware}
    if list(methods) != METHOD_ORDER:
        methods = {name: methods[name] for name in METHOD_ORDER}
    for name, matrix in methods.items():
        if matrix.shape != (len(items), len(items)):
            raise ValueError(f"{name} returned an unexpected matrix shape.")
    return methods


def _evaluate_primary(
    model: str,
    methods: dict[str, np.ndarray],
    target: np.ndarray,
    sign_thresholds: list[float],
) -> list[dict[str, Any]]:
    i, j = np.triu_indices(target.shape[0], k=1)
    truth = target[i, j]
    rows = []
    for name in METHOD_ORDER:
        family, uses_labels = METHOD_INFO[name]
        row = {
            "model": model,
            "method": name,
            "method_family": family,
            "uses_domain_or_facet_labels": uses_labels,
            "target": "raw_pearson",
            "pair_scope": "all_unique_pairs",
            **_pair_metrics(truth, methods[name][i, j], sign_thresholds),
        }
        rows.append(row)
    return rows


def _evaluate_target_sensitivities(
    model: str,
    methods: dict[str, np.ndarray],
    targets: dict[str, np.ndarray],
    sign_thresholds: list[float],
) -> list[dict[str, Any]]:
    """Keep alternate empirical targets separate from the primary table."""
    rows = []
    i, j = np.triu_indices(next(iter(targets.values())).shape[0], k=1)
    for target_name in ("raw_spearman", "keyed_pearson", "keyed_spearman"):
        truth = targets[target_name][i, j]
        for method in METHOD_ORDER:
            family, uses_labels = METHOD_INFO[method]
            rows.append({
                "model": model,
                "method": method,
                "method_family": family,
                "uses_domain_or_facet_labels": uses_labels,
                "target": target_name,
                **_pair_metrics(truth, methods[method][i, j], sign_thresholds),
            })
    return rows


def _evaluate_scopes(
    model: str,
    methods: dict[str, np.ndarray],
    target: np.ndarray,
    metadata: pd.DataFrame,
    sign_thresholds: list[float],
) -> list[dict[str, Any]]:
    i, j = np.triu_indices(target.shape[0], k=1)
    domains = metadata["domain"].astype(str).to_numpy()
    facets = metadata["facet_code"].astype(str).to_numpy()
    keyed = metadata["keyed"].astype(str).str.casefold().to_numpy()
    same_domain = domains[i] == domains[j]
    same_facet = facets[i] == facets[j]
    opposite_key = keyed[i] != keyed[j]
    masks = {
        "all_unique_pairs": np.ones(len(i), dtype=bool),
        "same_facet": same_facet,
        "same_domain_other_facet": same_domain & ~same_facet,
        "different_domain": ~same_domain,
        "opposite_keyed": opposite_key,
        "same_keyed": ~opposite_key,
    }
    rows = []
    for name in METHOD_ORDER:
        family, uses_labels = METHOD_INFO[name]
        predicted = methods[name][i, j]
        for scope, mask in masks.items():
            rows.append({
                "model": model,
                "method": name,
                "method_family": family,
                "uses_domain_or_facet_labels": uses_labels,
                "target": "raw_pearson",
                "pair_scope": scope,
                **_pair_metrics(target[i, j][mask], predicted[mask], sign_thresholds),
            })
    return rows


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    valid = np.isfinite(scores)
    labels, scores = labels[valid], scores[valid]
    positives, negatives = int(labels.sum()), int((~labels).sum())
    if not positives or not negatives:
        return float("nan")
    ranks = _rank(scores)
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def _evaluate_structure(
    model: str, methods: dict[str, np.ndarray], metadata: pd.DataFrame
) -> list[dict[str, Any]]:
    i, j = np.triu_indices(len(metadata), k=1)
    domain = metadata["domain"].astype(str).to_numpy()
    facet = metadata["facet_code"].astype(str).to_numpy()
    labels = {
        "same_facet_vs_other_pairs": facet[i] == facet[j],
        "same_domain_vs_other_pairs": domain[i] == domain[j],
    }
    rows = []
    for method in METHOD_ORDER:
        family, uses_labels = METHOD_INFO[method]
        for outcome, truth in labels.items():
            rows.append({
                "model": model,
                "method": method,
                "method_family": family,
                "uses_domain_or_facet_labels": uses_labels,
                "structural_target": outcome,
                "auc": _auc(truth, methods[method][i, j]),
                "interpretation": (
                    "label-informed; descriptive only"
                    if uses_labels else "metadata-independent method"
                ),
            })
    return rows


def _fit_abtt(
    train: np.ndarray, test: np.ndarray, components: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0, keepdims=True)
    centered_train, centered_test = train - mean, test - mean
    _, _, right = np.linalg.svd(centered_train, full_matrices=False)
    axes = right[:components].T
    return (
        centered_train - (centered_train @ axes) @ axes.T,
        centered_test - (centered_test @ axes) @ axes.T,
    )


def _fit_zca(
    train: np.ndarray, test: np.ndarray, alpha: float = 0.5, eps_frac: float = 0.01
) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0, keepdims=True)
    centered_train, centered_test = train - mean, test - mean
    covariance = centered_train.T @ centered_train / max(1, len(train) - 1)
    values, axes = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values, axes = values[order], axes[:, order]
    eps = eps_frac * max(float(values[0]), 1e-12)
    scale = np.maximum(values + eps, 1e-12) ** (alpha / 2)
    return (centered_train @ axes / scale) @ axes.T, (centered_test @ axes / scale) @ axes.T


def _fit_group_center(
    train: np.ndarray,
    test: np.ndarray,
    train_items: list[str],
    test_items: list[str],
    group_of: dict[str, str],
) -> tuple[np.ndarray, np.ndarray]:
    train_groups = np.array([group_of[item] for item in train_items])
    test_groups = np.array([group_of[item] for item in test_items])
    means = {
        group: train[train_groups == group].mean(axis=0)
        for group in np.unique(train_groups)
    }
    missing = sorted(set(test_groups) - set(means))
    if missing:
        raise ValueError(f"Training fold has no examples for groups: {missing[:5]}.")
    return (
        train - np.array([means[group] for group in train_groups]),
        test - np.array([means[group] for group in test_groups]),
    )


def _fit_fold_methods(
    train: np.ndarray,
    test: np.ndarray,
    train_items: list[str],
    test_items: list[str],
    metadata: pd.DataFrame,
) -> dict[str, np.ndarray]:
    domain_of, facet_of = metadata["domain"].to_dict(), metadata["facet_code"].to_dict()
    result = {"1_raw_cosine": cosine_similarity_matrix(test)}
    mean = train.mean(axis=0, keepdims=True)
    result["2_mean_centered"] = cosine_similarity_matrix(test - mean)

    train_abtt, test_abtt = _fit_abtt(train, test)
    result["3_drop_top_pc"] = cosine_similarity_matrix(test_abtt)
    train_zca, test_zca = _fit_zca(train, test)
    result["4_zca_half_whitened"] = cosine_similarity_matrix(test_zca)

    _, test_domain = _fit_group_center(train, test, train_items, test_items, domain_of)
    result["5_domain_centered"] = cosine_similarity_matrix(test_domain)
    _, test_facet = _fit_group_center(train, test, train_items, test_items, facet_of)
    result["6_facet_centered"] = cosine_similarity_matrix(test_facet)

    _, test_domain_abtt = _fit_group_center(
        train_abtt, test_abtt, train_items, test_items, domain_of
    )
    _, test_facet_abtt = _fit_group_center(
        train_abtt, test_abtt, train_items, test_items, facet_of
    )
    result["7_nested_drop_top"] = splice_by_scope(
        cosine_similarity_matrix(test_abtt),
        cosine_similarity_matrix(test_domain_abtt),
        cosine_similarity_matrix(test_facet_abtt),
        test_items,
        domain_of,
        facet_of,
    )

    _, test_domain_zca = _fit_group_center(
        train_zca, test_zca, train_items, test_items, domain_of
    )
    _, test_facet_zca = _fit_group_center(
        train_zca, test_zca, train_items, test_items, facet_of
    )
    result["8_nested_zca"] = splice_by_scope(
        cosine_similarity_matrix(test_zca),
        cosine_similarity_matrix(test_domain_zca),
        cosine_similarity_matrix(test_facet_zca),
        test_items,
        domain_of,
        facet_of,
    )
    return result


def _item_folds(metadata: pd.DataFrame, folds: int, seed: int) -> np.ndarray:
    if folds < 2:
        raise ValueError("At least two item folds are required.")
    rng = np.random.default_rng(seed)
    assignment = np.full(len(metadata), -1, dtype=int)
    facets = metadata["facet_code"].astype(str).to_numpy()
    for facet in sorted(set(facets)):
        indices = np.flatnonzero(facets == facet)
        if len(indices) < folds:
            raise ValueError(f"Facet {facet!r} has fewer items than the {folds} folds.")
        rng.shuffle(indices)
        assignment[indices] = np.arange(len(indices)) % folds
    return assignment


def _evaluate_item_holdout(
    model: str,
    embeddings: np.ndarray,
    target: np.ndarray,
    metadata: pd.DataFrame,
    folds: int,
    seed: int,
    sign_thresholds: list[float],
) -> list[dict[str, Any]]:
    items = metadata.index.astype(str).tolist()
    assignment = _item_folds(metadata, folds, seed)
    rows = []
    for fold in range(folds):
        test_indices = np.flatnonzero(assignment == fold)
        train_indices = np.flatnonzero(assignment != fold)
        test_items = [items[i] for i in test_indices]
        train_items = [items[i] for i in train_indices]
        methods = _fit_fold_methods(
            embeddings[train_indices], embeddings[test_indices],
            train_items, test_items, metadata,
        )
        i, j = np.triu_indices(len(test_indices), k=1)
        truth = target[np.ix_(test_indices, test_indices)][i, j]
        for name in METHOD_ORDER:
            family, uses_labels = METHOD_INFO[name]
            rows.append({
                "model": model,
                "method": name,
                "method_family": family,
                "uses_domain_or_facet_labels": uses_labels,
                "fold": fold + 1,
                "training_items": int(len(train_indices)),
                "held_out_items": int(len(test_indices)),
                "held_out_item_pairs": int(len(i)),
                "target": "raw_pearson",
                "evaluation": "both pair items held out; transforms fit on training embeddings",
                **_pair_metrics(truth, methods[name][i, j], sign_thresholds),
            })
    return rows


def _parameter_methods(
    embeddings: np.ndarray, items: list[str], metadata: pd.DataFrame
) -> dict[str, np.ndarray]:
    """Build alternate PCA-count and ZCA-strength variants."""
    domain_of, facet_of = metadata["domain"].to_dict(), metadata["facet_code"].to_dict()
    variants: dict[str, np.ndarray] = {}
    for count in (2, 3):
        transformed = drop_top_pcs(embeddings, m=count)
        base = cosine_similarity_matrix(transformed)
        domain = cosine_similarity_matrix(group_center(transformed, items, domain_of))
        facet = cosine_similarity_matrix(group_center(transformed, items, facet_of))
        variants[f"drop_top_m{count}"] = base
        variants[f"nested_drop_top_m{count}"] = splice_by_scope(
            base, domain, facet, items, domain_of, facet_of
        )
    for alpha in (0.25, 0.75, 1.0):
        transformed = zca_whiten(embeddings, alpha=alpha)
        base = cosine_similarity_matrix(transformed)
        domain = cosine_similarity_matrix(group_center(transformed, items, domain_of))
        facet = cosine_similarity_matrix(group_center(transformed, items, facet_of))
        tag = f"{alpha:.2f}".replace(".", "_")
        variants[f"zca_alpha_{tag}"] = base
        variants[f"nested_zca_alpha_{tag}"] = splice_by_scope(
            base, domain, facet, items, domain_of, facet_of
        )
    return variants

def _safe_filename(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "model"


def _json_write(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_validation(
    input_path: Path,
    output_dir: Path,
    embedding_specs: list[tuple[str, Path]] | None = None,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    country_column: str = "country",
    language_column: str | None = None,
    sign_thresholds: list[float] | None = None,
    folds: int = 5,
    seed: int = 20261130,
    parameter_sensitivity: bool = False,
) -> dict[str, Any]:
    """Create one empirical target and compare every method against it."""
    thresholds = sign_thresholds or [0.10]
    if any(value < 0 for value in thresholds):
        raise ValueError("Sign thresholds must be nonnegative.")
    root = PROJECT_ROOT
    metadata = load_item_metadata(root / "data" / "metadata" / "item_metadata.csv")
    items = metadata.index.astype(str).tolist()
    if len(items) != 300:
        raise ValueError(f"Expected 300 item metadata rows; found {len(items)}.")

    frame, country, language, generic_language_present, language_source = _read_dataset(
        input_path, country_column, language_column
    )
    numeric, valid_responses, response_audit = _check_responses(frame)
    valid_frame = frame.loc[valid_responses].reset_index(drop=True)
    valid_numeric = numeric.loc[valid_responses, ITEM_COLUMNS].reset_index(drop=True)
    included, country_audit, language_audit, filter_audit = _filter_english_sample(
        valid_frame, country, language
    )
    if not included.any():
        raise ValueError("No complete respondents remain after the English-sample filter.")

    output_dir.mkdir(parents=True, exist_ok=True)
    country_audit.to_csv(output_dir / "country_filter_audit.csv", index=False)
    language_audit.to_csv(output_dir / "language_filter_audit.csv", index=False)
    targets, target_info = _correlation_targets(valid_numeric, metadata, included)
    for name, matrix in targets.items():
        _write_matrix(output_dir / f"empirical_correlations_{name}.csv", items, matrix)

    if embedding_specs is None:
        loaded_items, vectors = ensure_embeddings(root, model_name=model_name)
        if loaded_items != items:
            raise ValueError("Generated embedding order does not match item_metadata.csv.")
        models = [(model_name, vectors, root / "data" / "derived" / "embeddings.csv")]
    else:
        models = []
        for name, path in embedding_specs:
            loaded_items, vectors = load_embeddings(path, expected_items=items)
            models.append((name, vectors, path))

    primary_rows: list[dict[str, Any]] = []
    sensitivity_target_rows: list[dict[str, Any]] = []
    similarity_rule_rows: list[dict[str, Any]] = []
    scope_rows: list[dict[str, Any]] = []
    structure_rows: list[dict[str, Any]] = []
    holdout_rows: list[dict[str, Any]] = []
    sensitivity_rows: list[dict[str, Any]] = []
    model_audits = []
    matrix_dir = output_dir / "similarity_matrices"
    matrix_dir.mkdir(exist_ok=True)

    for name, vectors, source_path in models:
        methods = _all_methods(vectors, items, metadata)
        primary_rows.extend(_evaluate_primary(name, methods, targets["raw_pearson"], thresholds))
        pair_i, pair_j = np.triu_indices(len(items), k=1)
        dot_product = vectors @ vectors.T
        similarity_rule_rows.append({
            "model": name,
            "similarity_rule": "raw_dot_product",
            "target": "raw_pearson",
            "pair_scope": "all_unique_pairs",
            "embedding_norms_unit_length": bool(np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)),
            **_pair_metrics(
                targets["raw_pearson"][pair_i, pair_j],
                dot_product[pair_i, pair_j],
                thresholds,
            ),
        })
        save_similarity_csv(
            dot_product,
            matrix_dir / f"{_safe_filename(name)}_raw_dot_product.csv",
        )
        sensitivity_target_rows.extend(
            _evaluate_target_sensitivities(name, methods, targets, thresholds)
        )
        scope_rows.extend(_evaluate_scopes(
            name, methods, targets["raw_pearson"], metadata, thresholds
        ))
        structure_rows.extend(_evaluate_structure(name, methods, metadata))
        holdout_rows.extend(_evaluate_item_holdout(
            name, vectors, targets["raw_pearson"], metadata, folds, seed, thresholds
        ))
        for method, matrix in methods.items():
            save_similarity_csv(matrix, matrix_dir / f"{_safe_filename(name)}_{method}.csv")
        if parameter_sensitivity:
            variants = _parameter_methods(vectors, items, metadata)
            i, j = np.triu_indices(len(items), k=1)
            truth = targets["raw_pearson"][i, j]
            for method, matrix in variants.items():
                sensitivity_rows.append({
                    "model": name,
                    "method": method,
                    "target": "raw_pearson",
                    **_pair_metrics(truth, matrix[i, j], thresholds),
                })
        norms = np.linalg.norm(vectors, axis=1)
        model_audits.append({
            "model": name,
            "embedding_file": str(source_path),
            "items": int(vectors.shape[0]),
            "dimensions": int(vectors.shape[1]),
            "minimum_vector_norm": float(norms.min()),
            "maximum_vector_norm": float(norms.max()),
            "methods": METHOD_ORDER,
        })

    pd.DataFrame(primary_rows).to_csv(output_dir / "primary_method_summary.csv", index=False)
    pd.DataFrame(sensitivity_target_rows).to_csv(
        output_dir / "target_sensitivity_summary.csv", index=False
    )
    pd.DataFrame(similarity_rule_rows).to_csv(
        output_dir / "similarity_rule_sensitivity.csv", index=False
    )
    pd.DataFrame(scope_rows).to_csv(output_dir / "method_metrics_by_scope.csv", index=False)
    pd.DataFrame(structure_rows).to_csv(output_dir / "structural_recovery.csv", index=False)
    pd.DataFrame(holdout_rows).to_csv(output_dir / "item_disjoint_validation.csv", index=False)
    if parameter_sensitivity:
        pd.DataFrame(sensitivity_rows).to_csv(
            output_dir / "parameter_sensitivity.csv", index=False
        )

    response_audit.update({
        "input_file": str(input_path),
        "valid_rows_after_response_checks": int(valid_responses.sum()),
    })
    filter_audit.update({
        "generic_language_field_present_but_not_assumed_primary": bool(
            generic_language_present and language is None
        ),
        "country_column_used": country,
        "primary_language_column_used": language,
        "primary_language_column_source": language_source or "not available; country fallback used",
        "filter_rule": (
            "A nonblank primary-language value must be English. Missing or unavailable "
            "language uses the allowlisted country proxy."
        ),
    })
    report = {
        "study": (
            "Raw item-text embeddings and seven corrected versions are compared with "
            "the same empirical Pearson correlations from filtered respondent answers."
        ),
        "response_quality": response_audit,
        "english_sample": filter_audit,
        "correlation_targets": target_info,
        "similarity_rule_sensitivity": (
            "Raw dot product is reported separately from the eight primary conditions; "
            "it is a similarity rule, not an embedding correction."
        ),
        "item_alignment": (
            "Response i1..i300 are aligned in numeric order with item_metadata.csv."
        ),
        "primary_pair_count": int(len(items) * (len(items) - 1) // 2),
        "sign_accuracy_thresholds": thresholds,
        "item_disjoint_design": {
            "folds": folds,
            "seed": seed,
            "folding": "Items are split within facet; each transform is fit on other items only.",
            "scoring": "Only pairs whose two items are in the held-out fold are scored.",
            "interpretation": "Held-out-item generalization; response participants remain the same.",
        },
        "structural_metric_note": (
            "AUC tests whether similarities distinguish same-facet or same-domain pairs. "
            "For methods that use those labels, this is label-informed and descriptive."
        ),
        "method_definitions": {
            "1_raw_cosine": "Cosine similarity of uncorrected embeddings.",
            "2_mean_centered": "Subtract the grand mean embedding, then cosine similarity.",
            "3_drop_top_pc": "Mean-center, remove the leading principal component, then cosine similarity.",
            "4_zca_half_whitened": "Mean-center and rescale PCA directions with alpha=0.5, then cosine similarity.",
            "5_domain_centered": "Subtract each item's domain mean, then cosine similarity.",
            "6_facet_centered": "Subtract each item's facet mean, then cosine similarity.",
            "7_nested_drop_top": "Use drop-top globally, domain-centered within domains, and facet-centered within facets.",
            "8_nested_zca": "Use ZCA globally, domain-centered within domains, and facet-centered within facets.",
        },
        "models": model_audits,
        "outputs": [
            "primary_method_summary.csv",
            "target_sensitivity_summary.csv",
            "similarity_rule_sensitivity.csv",
            "method_metrics_by_scope.csv",
            "structural_recovery.csv",
            "item_disjoint_validation.csv",
            "empirical_correlations_raw_pearson.csv",
            "empirical_correlations_raw_spearman.csv",
            "empirical_correlations_keyed_pearson.csv",
            "empirical_correlations_keyed_spearman.csv",
            "country_filter_audit.csv",
            "language_filter_audit.csv",
            "similarity_matrices/",
            *(["parameter_sensitivity.csv"] if parameter_sensitivity else []),
        ],
    }
    _json_write(output_dir / "validation_report.json", report)

    best = sorted(primary_rows, key=lambda row: row["pair_spearman_rho"], reverse=True)
    print(f"Complete responses: {response_audit['valid_complete_integer_1_to_5_rows']}")
    print(f"English-eligible respondents: {filter_audit['included_rows']}")
    print(f"Empirical target: raw Pearson correlations across {report['primary_pair_count']:,} item pairs.")
    print("Top methods by pairwise rank correlation:")
    for row in best[:3]:
        print(f"  {row['method']}: Spearman rho={row['pair_spearman_rho']:.3f}, MAE={row['mae']:.3f}")
    print(f"All tables and matrices: {output_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare eight embedding matrices with one response-based target."
    )
    parser.add_argument("--input", type=Path, default=Path("data/raw/IPIP300-SCORES.parquet"))
    parser.add_argument("--embedding", action="append", metavar="NAME=PATH")
    parser.add_argument("--model-name", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--output-dir", type=Path, default=Path("data/derived/validation"))
    parser.add_argument("--country-column", default="country")
    parser.add_argument("--language-column")
    parser.add_argument(
        "--sign-thresholds", nargs="+", type=float, default=[0.10],
        help="Report sign recovery only where |empirical r| exceeds each cutoff.",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument(
        "--parameter-sensitivity", action="store_true",
        help="Write a separate table for alternate PCA counts and ZCA strengths.",
    )
    args = parser.parse_args()

    def resolve(path: Path) -> Path:
        return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    specs = None
    if args.embedding:
        specs = []
        for value in args.embedding:
            if "=" not in value:
                parser.error("--embedding must be NAME=PATH.")
            name, raw_path = value.split("=", 1)
            if not name or not raw_path:
                parser.error("--embedding must be NAME=PATH.")
            specs.append((name, resolve(Path(raw_path))))

    try:
        run_validation(
            input_path=resolve(args.input),
            output_dir=resolve(args.output_dir),
            embedding_specs=specs,
            model_name=args.model_name,
            country_column=args.country_column,
            language_column=args.language_column,
            sign_thresholds=args.sign_thresholds,
            folds=args.folds,
            seed=args.seed,
            parameter_sensitivity=args.parameter_sensitivity,
        )
    except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
