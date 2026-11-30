"""
foundations.py
==============

FILE 1 OF 3 in this pipeline. Read this one first.

    foundations.py                     <- you are here
    content_blind_corrections.py       <- imports from this file
    content_aware_corrections.py       <- imports from both of the above

WHAT PROBLEM IS THIS PROJECT SOLVING?
--------------------------------------
Sentence embeddings (dense numeric vectors produced by a transformer
language model, here `all-mpnet-base-v2`) are increasingly used to estimate
the structure of a psychometric questionnaire directly from item TEXT --
no participant response data required. The appeal is obvious: item wording
is available before a single person has taken the survey.

The problem: raw embeddings carry a geometric distortion that is invisible
if you only look at a handful of items, but systematic once you look at all
of them together. Every embedding blends two things: (1) content specific
to that item, and (2) a shared component common to ~every sentence in the
set -- register, syntax, "this is a self-report personality item" -- which
has nothing to do with the trait being measured. Component (2) inflates
cosine similarity between ANY two items regardless of content. The clearest
symptom: REVERSE-KEYED item pairs (e.g. "Get angry easily" / "Rarely get
irritated"), which should be strongly NEGATIVELY related, instead come out
positively or near-neutrally related in raw embedding space. That is not a
minor numerical quirk -- it silently corrupts any similarity matrix used as
the input to network estimation (e.g. EGA/GENIE-style psychometric network
methods), because those methods have no way to know the sign is wrong.

This project asks a direct, falsifiable question: can purely geometric
correction of the embeddings -- applied BEFORE any network estimation step,
and requiring nothing beyond the embeddings themselves (or, in the second
half of this project, the item's known trait/facet label) -- recover the
correct negative relationship between reverse-keyed items?

WHAT'S IN THIS FILE
--------------------
    1. The 300-item pool (IPIP-NEO-300, public domain)
    2. Computing raw embeddings + cosine similarity
    3. THE CORRECTION TOOLBOX -- every mathematical operation used by both
       downstream files. One implementation per formula, used everywhere,
       so there is nothing to accidentally let drift out of sync.
    4. Evaluation metrics -- how we decide whether a correction worked
    5. Validation against REAL human response data -- the actual ground
       truth this whole project is ultimately answerable to

TWO WAYS THIS FILE GETS RUN
-----------------------------
This file has two independent jobs that happen to share the same toolbox,
so they live in the same file rather than forcing you to track which of
two near-identical files to look in:

    python foundations.py --mode embeddings
        Encodes the 300 items with all-mpnet-base-v2 and saves embeddings.csv
        + a raw-similarity baseline. Run this on a machine with
        sentence-transformers installed.

    python foundations.py --mode empirical --input RESPONSES.parquet
        Computes the empirical item-to-item correlation matrix from real
        survey response data (raw Likert answers, one column per item).
        Deliberately independent of the embeddings -- run this wherever the
        response data actually lives (it may be a different machine; only
        the small resulting correlation matrix needs to travel, not the raw
        response data). Needs only pandas -- sentence-transformers is
        imported lazily inside compute_embeddings() and is never touched by
        this code path.

ITEM ORDER -- READ THIS BEFORE WRITING ANY NEW CODE AGAINST THIS PIPELINE
---------------------------------------------------------------------------
embeddings.csv row order, item_metadata.csv row order, and the i1...i300
column order in the real response dataset (`ecorbari/IPIP300-SCORES` on
Hugging Face) are ALL the same canonical IPIP-NEO-300 item numbering
(id 1 = "Worry about things.", id 300 = "Often make last-minute plans.").
This alignment was verified two independent ways: against a static GitHub
data mirror, and against the `five-factor-e` PyPI package that was actually
used to score the real response dataset -- zero keying mismatches on
299/300 cross-checked items. Never re-sort any of these by anything other
than the order they were written in. `i1, i10, i100, ...` alphabetical sort
is the textbook silent way this kind of alignment breaks; every function
below that touches item order enforces it explicitly rather than trusting
file or column order.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# SECTION 1 -- THE ITEM POOL
# =============================================================================
# CHANGE FROM PRIOR VERSION: item text used to live as a hardcoded Python
# list in this file (ITEM_STEMS) that happened to be byte-identical to a
# second, independently-maintained copy in the now-retired embedding01.py --
# two sources of truth for the same 300 strings, with no mechanism to catch
# the moment they drifted apart. There is now exactly one source: this
# module's SOLE input is item_metadata.csv (columns: item, domain,
# facet_num, facet_code, facet_name, keyed). Item text, domain, facet, and
# keying direction all come from the same file, in the same row order, so
# there is no second copy of the item pool anywhere in this codebase to
# audit or let drift.
#
# load_item_pool() below is the only function that reads item text for
# embedding computation; item_metadata.csv's row order IS the canonical
# IPIP-NEO-300 order (id 1 = "Worry about things.", id 300 = "Often make
# last-minute plans.") -- already verified against a GitHub data mirror and
# the five-factor-e PyPI package (zero keying mismatches on 299/300 items
# cross-checked; see load_item_metadata() below).

def load_item_pool(item_metadata_path: str) -> list[str]:
    """
    The single source of item text for the pipeline. Returns strings in the
    metadata file's row order, which defines canonical item order.
    """
    if not os.path.exists(item_metadata_path):
        raise FileNotFoundError(
            f"{item_metadata_path} not found -- item_metadata.csv is the only "
            f"source of item text for this pipeline."
        )
    frame = pd.read_csv(item_metadata_path)
    if "item" not in frame.columns:
        raise ValueError(f"{item_metadata_path} must contain an 'item' column.")
    if frame["item"].isna().any():
        raise ValueError(f"{item_metadata_path} contains blank item text.")
    items = frame["item"].astype(str).tolist()
    if not items or any(not item.strip() for item in items):
        raise ValueError(f"{item_metadata_path} contains an empty item pool or blank item text.")
    if len(items) != len(set(items)):
        raise ValueError(f"{item_metadata_path} contains duplicate item text.")
    return items



# =============================================================================
# SECTION 2 -- RAW EMBEDDINGS AND COSINE SIMILARITY
# =============================================================================

DEFAULT_EMBEDDING_MODEL = "all-mpnet-base-v2"


def _resolved_model_revision(model: object) -> str | None:
    """Best-effort read of the Hub commit recorded by Transformers after load."""
    modules = getattr(model, "_modules", {})
    for module in modules.values():
        config = getattr(getattr(module, "auto_model", None), "config", None)
        revision = getattr(config, "_commit_hash", None)
        if revision:
            return str(revision)
    return None


def compute_embeddings(
    texts: list[str],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    model_revision: str | None = None,
    metadata_out: dict[str, object] | None = None,
) -> np.ndarray:
    """
    Encode item text with Sentence Transformers. If metadata_out is supplied,
    record the requested and resolved model revisions so the run can be
    reproduced from its embedding_manifest.json.
    """
    from sentence_transformers import SentenceTransformer

    kwargs = {"revision": model_revision} if model_revision else {}
    model = SentenceTransformer(model_name, **kwargs)
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    if metadata_out is not None:
        metadata_out.update({
            "model_name": model_name,
            "requested_model_revision": model_revision,
            "resolved_model_revision": _resolved_model_revision(model),
        })
    return embeddings


def cosine_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """
    All pairwise cosine similarities: cos(theta) = (u . v) / (|u| |v|).

    IMPORTANT, because it has already caused confusion once in this project:
    cosine similarity ranges over [-1, +1], NOT [0, 1]. The [0, 1] restriction
    only holds for vectors with exclusively non-negative components (e.g.
    raw word counts). Dense transformer embeddings are real-valued in every
    dimension -- roughly half of every embedding's components are negative
    for all-mpnet-base-v2 -- so negative similarity is mathematically normal,
    not a bug, and is in fact the target outcome for reverse-keyed pairs
    once a correction is working.

    Returns
    -------
    np.ndarray, shape (n_items, n_items), symmetric, diagonal == 1.0.
    """
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-10, norms)
    normalized = embeddings / norms
    return np.dot(normalized, normalized.T)


def save_embeddings_csv(item_stems: list[str], embeddings: np.ndarray, filename: str) -> None:
    header = ["item"] + [f"dim_{i}" for i in range(embeddings.shape[1])]
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for item, emb in zip(item_stems, embeddings):
            writer.writerow([item] + emb.tolist())


def save_similarity_csv(similarity: np.ndarray, filename: str) -> None:
    """Bare matrix, no header/index -- item labels live in embeddings.csv /
    item_metadata.csv and are matched back on by row position, per the item
    order guarantee documented at the top of this file."""
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in similarity:
            writer.writerow(row.tolist())


def load_embeddings(
    embeddings_path: str, expected_items: list[str] | None = None
) -> tuple[list[str], np.ndarray]:
    """
    Load saved embeddings and validate row identity, numeric values, and
    optional canonical item order before any pairwise evaluation.
    """
    if not os.path.exists(embeddings_path):
        raise FileNotFoundError(
            f"{embeddings_path} not found. Run `python foundations.py --mode embeddings` "
            f"first -- later steps reuse this saved baseline."
        )
    frame = pd.read_csv(embeddings_path)
    if "item" not in frame.columns:
        raise ValueError(f"{embeddings_path} must contain an 'item' column.")
    if frame["item"].isna().any():
        raise ValueError(f"{embeddings_path} contains blank item labels.")
    items = frame["item"].astype(str).tolist()
    if not items or len(items) != len(set(items)):
        raise ValueError(f"{embeddings_path} has an empty or duplicated item list.")
    if expected_items is not None and items != list(expected_items):
        first_mismatch = next(
            (i for i, (actual, expected) in enumerate(zip(items, expected_items))
             if actual != expected),
            min(len(items), len(expected_items)),
        )
        raise ValueError(
            f"{embeddings_path} item labels/order do not match item_metadata.csv "
            f"(first mismatch at row {first_mismatch + 1}; "
            f"loaded {len(items)} items, expected {len(expected_items)})."
        )
    try:
        embeddings = frame.drop(columns=["item"]).to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{embeddings_path} contains non-numeric embedding values.") from exc
    if embeddings.ndim != 2 or embeddings.shape[0] != len(items) or embeddings.shape[1] == 0:
        raise ValueError(f"{embeddings_path} has an invalid embedding matrix shape: {embeddings.shape}.")
    if not np.isfinite(embeddings).all():
        raise ValueError(f"{embeddings_path} contains NaN or infinite embedding values.")
    return items, embeddings


def load_item_metadata(path: str) -> pd.DataFrame:
    """Load item labels and validate the fields required by the corrections."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found -- required for content-aware corrections.")
    frame = pd.read_csv(path)
    required = {"item", "domain", "facet_code", "keyed"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing required column(s): {', '.join(missing)}.")
    if frame[list(required)].isna().any().any():
        raise ValueError(f"{path} contains blank item, domain, facet, or keying metadata.")
    if frame["item"].duplicated().any():
        raise ValueError(f"{path} contains duplicate item text.")
    invalid_keys = sorted(set(frame["keyed"].astype(str)) - {"plus", "minus"})
    if invalid_keys:
        raise ValueError(f"{path} contains invalid keying labels: {invalid_keys}.")
    return frame.set_index("item")


def load_reverse_keyed_pairs(path: str) -> list[tuple[str, str]]:
    """696 systematic within-facet plus/minus item pairs. Every plus-keyed
    item paired against every minus-keyed item in the same one of the 30
    facets, derived directly from the verified keying above -- not hand-
    picked, and not the same 18-item pilot set used earlier in this project."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found -- required for sign-accuracy evaluation.")
    df = pd.read_csv(path)
    return list(zip(df["item_a"], df["item_b"]))


def load_same_keyed_control_pairs(path: str) -> list[tuple[str, str]]:
    """
    Same-facet pairs with the same keying direction, used as an artifact-control set.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found -- required for artifact-controlled evaluation.")
    frame = pd.read_csv(path)
    return list(zip(frame["item_a"], frame["item_b"]))


def validate_pair_items(
    pairs: list[tuple[str, str]], items: list[str], label: str
) -> None:
    """Fail clearly if an evaluation-pair file is stale, incomplete, or malformed."""
    item_set = set(items)
    missing = sorted({item for pair in pairs for item in pair} - item_set)
    if missing:
        raise ValueError(f"{label} contains item(s) absent from embeddings.csv: {missing[:5]}")
    self_pairs = [(a, b) for a, b in pairs if a == b]
    if self_pairs:
        raise ValueError(f"{label} contains self-pairs: {self_pairs[:3]}")
    normalized = [frozenset(pair) for pair in pairs]
    if len(normalized) != len(set(normalized)):
        raise ValueError(f"{label} contains duplicate pairs (ignoring pair order).")


def check_similarity_matrix(similarity: np.ndarray, label: str = "") -> None:
    """Check shape, symmetry, and finite values for a similarity matrix."""
    if similarity.ndim != 2:
        raise ValueError(f"[{label}] similarity matrix must be two-dimensional.")
    n_rows, n_cols = similarity.shape
    tag = f"[{label}] " if label else ""
    if n_rows != n_cols or n_rows == 0:
        raise ValueError(f"{tag}similarity matrix must be a non-empty square matrix: {similarity.shape}")
    if not np.allclose(similarity, similarity.T, atol=1e-6):
        raise ValueError(f"{tag}similarity matrix is not symmetric.")
    if not np.isfinite(similarity).all():
        raise ValueError(f"{tag}similarity matrix contains NaN or infinite values.")
    diag = np.diag(similarity)
    if not np.allclose(diag, 1.0, atol=1e-4):
        off = np.where(~np.isclose(diag, 1.0, atol=1e-4))[0]
        print(f"WARNING: {tag}{len(off)} item(s) have self-similarity != 1.0 "
              f"(likely a near-zero-norm vector after correction), indices: {off[:5]}...")


def positive_semidefinite_diagnostics(
    similarity: np.ndarray, relative_tolerance: float = 1e-8
) -> dict[str, float | int | bool]:
    """
    Report whether a symmetric similarity matrix is PSD within a scale-aware
    numerical tolerance. This reports diagnostics only; it never modifies
    the matrix or silently projects it onto the PSD cone.
    """
    check_similarity_matrix(similarity)
    eigenvalues = np.linalg.eigvalsh((similarity + similarity.T) / 2)
    scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    tolerance = relative_tolerance * scale
    below_tolerance = int(np.count_nonzero(eigenvalues < -tolerance))
    return {
        "minimum_eigenvalue": float(eigenvalues[0]),
        "negative_eigenvalue_count": below_tolerance,
        "psd_tolerance": float(tolerance),
        "is_psd_within_tolerance": below_tolerance == 0,
    }


def visualize_similarity_matrix(embeddings_path: str, similarity_path: str, output_path: str) -> str:
    """Render a similarity matrix as a heatmap for visual sanity-checking.
    Fixed color scale (vmin=-1, vmax=1) across every condition in this
    project so heatmaps are visually comparable to each other."""
    import matplotlib.pyplot as plt

    items = pd.read_csv(embeddings_path, usecols=["item"])["item"].tolist()
    similarity_df = pd.read_csv(similarity_path, header=None)
    similarity_df.index = items
    similarity_df.columns = items

    plt.figure(figsize=(24, 24))
    plt.imshow(similarity_df.values, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label="Cosine similarity")
    plt.xticks(range(len(items)), items, rotation=90, fontsize=6)
    plt.yticks(range(len(items)), items, fontsize=6)
    plt.title(f"Item-to-item cosine similarity\n({os.path.basename(similarity_path)})")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


# =============================================================================
# SECTION 3 -- THE CORRECTION TOOLBOX
# =============================================================================
# Every correction is specified in geometric-correction-methodology.md using
# this notation:  x_i = raw embedding of item i;  x_bar = mean of all x_i;
# delta_i = x_i - x_bar;  C = covariance of {delta_i} = V Lambda V^T.
# The functions below are the literal implementation of that notation --
# variable names match the doc on purpose, so the two can be read side by
# side.

def mean_center(embeddings: np.ndarray) -> np.ndarray:
    """
    Global mean-centering:  delta_i = x_i - x_bar

    Psychometric intuition
    -----------------------
    Every item embedding blends item-specific content with a component
    shared by ~every item in the pool -- generic questionnaire-item
    register, topic, syntax. That shared component is exactly what inflates
    similarity between any two items regardless of their actual content, and
    is the single most direct explanation for why reverse-keyed pairs come
    out positively related in raw embedding space. Subtracting the
    population mean from every item removes precisely this shared
    component, by construction -- x_bar IS the average of everything every
    item has in common.

    This is also the FIRST STEP of every other correction below (drop-top
    and ZCA both start from delta, never from raw x_i), and stands on its
    own as the simplest possible correction -- the natural baseline to beat.

    Parameters
    ----------
    embeddings : np.ndarray, shape (n_items, n_dims)

    Returns
    -------
    np.ndarray, shape (n_items, n_dims) -- delta, the mean-centered embeddings
    """
    return embeddings - embeddings.mean(axis=0, keepdims=True)


def eigendecompose(centered_embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Covariance eigendecomposition of already-mean-centered embeddings:
        C = (1/(n-1)) * delta^T @ delta = V Lambda V^T

    Eigenvalues returned in DESCENDING order (lambda_1 >= lambda_2 >= ...),
    matching the methodology doc's notation, so eigenvectors[:, 0] is the
    direction of greatest variance in the (already-centered) embedding
    cloud -- "PC1" in the usual PCA sense.

    Numerical note: with n=300 items and d=768 embedding dimensions, this
    covariance matrix has rank <= 299 (n-1, since it's built from
    mean-centered data). Eigenvalues beyond the true rank are numerically
    ~0, not exactly 0, due to floating point -- this matters for
    zca_whiten() below, which divides by these eigenvalues and must
    regularize accordingly.

    Returns
    -------
    (eigenvalues, eigenvectors) : (np.ndarray shape (d,), np.ndarray shape (d, d))
    """
    n = centered_embeddings.shape[0]
    cov = (centered_embeddings.T @ centered_embeddings) / (n - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)  # ascending order
    order = np.argsort(eigenvalues)[::-1]
    return eigenvalues[order], eigenvectors[:, order]


def drop_top_pcs(embeddings: np.ndarray, m: int = 1) -> np.ndarray:
    """
    All-but-the-top / "drop-top" (hard, global correction):
        g_i^DT = delta_i - sum_{l=1}^{m} (delta_i . v_l) v_l

    Psychometric intuition
    -----------------------
    A competing hypothesis to plain mean-centering: perhaps the shared
    "nuisance" signal isn't just a constant additive offset (the population
    mean), but is concentrated along a small number of specific DIRECTIONS
    of high variance in the embedding cloud. If so, deleting those top
    principal-component directions entirely -- rather than just recentering
    -- should remove more of the distortion. This is a real, competing
    hypothesis about where the distortion lives, not a strictly-stronger
    version of mean-centering.

    m (how many top components to remove) is the one free parameter, and
    should be chosen from the eigenvalue spectrum's elbow BEFORE looking at
    any evaluation metric -- picking m to maximize sign-accuracy on the
    evaluation set would be fitting the correction to the test.

    Empirical note from this project's actual data: the eigenvalue spectrum
    has no sharp elbow (PC1 explains only ~6% of variance), which is why
    drop-top and plain mean-centering perform almost identically here --
    the distortion in THIS dataset behaves like a mean-offset, not a
    concentrated top-direction anisotropy. m=1 remains the theory-motivated
    default (a single constant offset implies a single shared direction to
    remove); this file's __main__ can sweep m for sensitivity, but m should
    never be chosen post-hoc against the evaluation metric.

    Parameters
    ----------
    embeddings : np.ndarray, shape (n_items, n_dims)
    m : int, number of top principal components to remove entirely

    Returns
    -------
    np.ndarray, shape (n_items, n_dims) -- g^DT
    """
    delta = mean_center(embeddings)
    _, eigenvectors = eigendecompose(delta)
    top_v = eigenvectors[:, :m]              # (n_dims, m)
    projections = delta @ top_v              # (n_items, m)
    removed = projections @ top_v.T          # (n_items, n_dims)
    return delta - removed


def zca_whiten(embeddings: np.ndarray, alpha: float = 0.5, eps_frac: float = 0.01) -> np.ndarray:
    """
    Whitening / "full-rescale" (soft, global correction):
        g_i^FR = sum_l [(delta_i . v_l) / (lambda_l + eps)^(alpha/2)] v_l,
        eps = eps_frac * lambda_1

    Psychometric intuition
    -----------------------
    The competing hypothesis to drop-top: rather than the nuisance signal
    being concentrated in a few directions (which you'd delete), it's
    DISTRIBUTED across many directions with unequal variance (which you'd
    rescale). Every direction gets divided by its own (regularized)
    standard deviation, so no single direction of variation is allowed to
    dominate the similarity calculation -- a soft correction rather than
    drop-top's hard deletion.

    alpha=0.5 (this project's default) is a partial shrink; alpha=1.0
    recovers textbook ZCA whitening (every retained direction rescaled to
    unit variance). alpha is the parameter to sweep for sensitivity.

    Numerical note (the practically important part of this function):
    with n=300 items < d=768 dims, the covariance is rank-deficient
    (rank <= 299 -- see eigendecompose() above), so most eigenvalues are
    numerically ~0. Dividing by an unregularized near-zero eigenvalue
    would amplify pure sampling noise in that direction, not signal --
    `eps` puts a floor under every denominator, sized relative to the
    largest eigenvalue rather than as an arbitrary absolute constant.

    Parameters
    ----------
    embeddings : np.ndarray, shape (n_items, n_dims)
    alpha : float, rescaling exponent (0.5 default; 1.0 = full ZCA)
    eps_frac : float, regularization floor as a fraction of lambda_1

    Returns
    -------
    np.ndarray, shape (n_items, n_dims) -- g^FR
    """
    delta = mean_center(embeddings)
    eigenvalues, eigenvectors = eigendecompose(delta)
    eps = eps_frac * eigenvalues[0]
    scale = (eigenvalues + eps) ** (alpha / 2)
    scale = np.where(scale < 1e-12, 1e-12, scale)   # belt-and-suspenders floor
    coords = delta @ eigenvectors                    # coordinates in the eigenbasis
    rescaled = coords / scale                        # broadcast over the d eigen-directions
    return rescaled @ eigenvectors.T                 # back to the original embedding basis


def group_center(vectors: np.ndarray, items: list[str], group_of: dict[str, str]) -> np.ndarray:
    """
    Hierarchical (group) centering:
        h_i = g_i - mean_{j : group(j) = group(i)}(g_j)

    Psychometric intuition
    -----------------------
    This is where the second half of the project (content_aware_
    corrections.py) departs from everything above: instead of subtracting
    the GRAND mean across all 300 items (mean_center, above), subtract the
    mean of just the item's own group -- its Big Five domain, or its
    specific 30-way facet. This targets bias that is local to a construct
    rather than global to the whole item pool, at the cost of requiring the
    item's true label as an input to the correction itself. That is a
    meaningful methodological shift, not a free upgrade -- see
    content_aware_corrections.py's docstring for the full discussion of
    what this trades away (content-blindness) for what it buys (much
    higher sign-accuracy, empirically).

    A MECHANICAL EFFECT THIS FUNCTION INTRODUCES, AND WHY IT MATTERS
    --------------------------------------------------------------------
    Centering within a group of size k forces that group's residuals to
    sum to exactly zero -- pure arithmetic. For independent, equal-variance
    coordinates, this gives an expected pairwise correlation reference of
    -1/(k-1). Cosines between the residual vectors are normalized dot
    products, so their average is only expected to approach this reference
    under additional conditions such as high dimension and similar residual
    norms. For facets (k=10), the correlation reference is -1/9 = -0.111.
    A random-noise stress test can illustrate this effect, but the value is
    not an exact universal cosine floor. See mechanical_centering_floor().

    This means facet-level sign-accuracy numbers are NOT purely semantic:
    group centering changes all within-facet residuals, regardless of keying.
    The evaluation in content_aware_corrections.py compares reverse-keyed
    pairs with same-facet, same-keyed controls. The transformation is the
    same, but the two pair sets need not have identical similarity shifts;
    inspect per-facet contrasts and sign rates rather than treating one
    pooled gap as a complete artifact adjustment.

    `vectors` is whatever representation is being centered -- delta for the
    "blanket" conditions in this project, or g^DT / g^FR for the "nested"
    conditions -- the grouping logic is identical either way, only the
    input differs.

    Parameters
    ----------
    vectors : np.ndarray, shape (n_items, n_dims)
    items : list[str], item text in the SAME row order as `vectors`
    group_of : dict[str, str], item text -> group label (domain or facet code)

    Returns
    -------
    np.ndarray, shape (n_items, n_dims) -- h, group-centered
    """
    df = pd.DataFrame(vectors, index=items)
    groups = pd.Series([group_of[it] for it in items], index=items)
    group_means = df.groupby(groups).transform("mean")
    return (df - group_means).to_numpy()


def mechanical_centering_floor(group_size: int) -> float:
    """
    Return the theoretical pairwise correlation reference -1/(k-1) for
    independent, equal-variance coordinates after centering a group of size
    k. This follows from Cov(x_i - x_bar, x_j - x_bar) = -sigma^2/k and
    Var(x_i - x_bar) = sigma^2(1 - 1/k) for i != j.

    This correlation reference is not an exact expected cosine for arbitrary
    finite-dimensional embedding vectors: cosine normalizes each residual
    vector by its own norm. It may be a useful approximation when residual
    norms are similar and dimension is high. Use it as context, not as a
    universal floor or standalone result.
    """
    if group_size <= 1:
        raise ValueError("group_size must be >= 2 for a pairwise correlation reference.")
    return -1.0 / (group_size - 1)


def splice_by_scope(
    sim_global: np.ndarray,
    sim_domain: np.ndarray,
    sim_facet: np.ndarray,
    items: list[str],
    domain_of: dict[str, str],
    facet_of: dict[str, str],
) -> np.ndarray:
    """
    Combine three similarity matrices into one final matrix by choosing,
    per item PAIR, the representation matched to that pair's scope:
        between-domain (different Big Five domains)   -> sim_global
        within-domain, between-facet                  -> sim_domain
        within-facet (the finest scope)                -> sim_facet

    Psychometric intuition
    -----------------------
    This is the mechanism behind this project's "nested" conditions, and
    the reason they outperform blanket group-centering empirically, not
    just theoretically: each level of centering should remove exactly the
    shared bias visible AT that level, and no finer. Applying facet-level
    centering to a pair of items from entirely different domains would
    remove information those two items never shared bias on in the first
    place -- using facet-centering only where two items are actually in the
    same facet avoids that overcorrection, while still applying it exactly
    where the residual bias this project set out to fix (facet-local
    collapse of reverse-keyed pairs) actually lives.

    Returns
    -------
    np.ndarray, shape (n_items, n_items) -- the spliced similarity matrix
    """
    domains = np.array([domain_of[it] for it in items])
    facets = np.array([facet_of[it] for it in items])

    same_domain = domains[:, None] == domains[None, :]
    same_facet = facets[:, None] == facets[None, :]

    spliced = sim_global.copy()
    spliced[same_domain & ~same_facet] = sim_domain[same_domain & ~same_facet]
    spliced[same_facet] = sim_facet[same_facet]
    return spliced


# =============================================================================
# SECTION 4 -- MEASURING SUCCESS
# =============================================================================

def mean_offdiag_similarity(similarity_matrix: np.ndarray) -> float:
    """
    Average cosine similarity across every item pair (excluding each item
    with itself). This is a coarse, easy-to-misread number -- it captures
    whether the shared POSITIVE baseline has been removed, and nothing more.
    A correction can drive this to exactly zero while still getting every
    single reverse-keyed pair's sign wrong; see reverse_keyed_diagnostics()
    below for the metric that actually answers this project's question.
    """
    n = similarity_matrix.shape[0]
    mask = ~np.eye(n, dtype=bool)
    return float(similarity_matrix[mask].mean())


def structure_preservation(reference_similarity: np.ndarray, corrected_similarity: np.ndarray) -> float:
    """
    Pearson correlation between two similarity matrices (off-diagonal
    entries only) -- a check against a specific failure mode: a correction
    that "solves" reverse-keyed pairs by scrambling the ENTIRE similarity
    structure isn't a real win. High correlation with the reference (usually
    raw) = gentle reshaping; low = substantial reorganization. Neither value
    is automatically good or bad -- the nested conditions in this project
    deliberately trade some of this for sign-accuracy, and the interesting
    empirical question is exactly how much.
    """
    n = reference_similarity.shape[0]
    mask = ~np.eye(n, dtype=bool)
    return float(np.corrcoef(reference_similarity[mask], corrected_similarity[mask])[0, 1])


def reverse_keyed_diagnostics(
    similarity_matrix: np.ndarray,
    items: list[str],
    pairs: list[tuple[str, str]],
    empirical_signs: dict[tuple[str, str], float] | None = None,
) -> dict:
    """
    THE central metric of this project: for a list of reverse-keyed item
    pairs, does the corrected similarity actually come out with the
    expected sign?

    By default, "expected sign" is negative -- the theoretical assumption
    that a reverse-keyed pair should be strongly inversely related. If
    `empirical_signs` is supplied (built from real response data -- see
    Section 5 below), sign-accuracy is checked against the REAL sign of
    that pair's correlation instead. This distinction matters: some
    reverse-keyed pairs empirically correlate only weakly negative, or even
    slightly positive (imperfect item wording, acquiescence bias) --
    theoretical sign-accuracy can't tell "the correction got this pair's
    sign wrong" apart from "the theoretical assumption about this pair was
    wrong to begin with." Empirical sign-accuracy can.

    Also returns the mean similarity across every OTHER off-diagonal pair,
    as a control: this is what separates "the correction specifically fixed
    the pairs that matter" from "the correction just uniformly deflated
    every similarity in the matrix," which mean_offdiag_similarity() alone
    cannot distinguish.

    Returns
    -------
    dict with keys: n_pairs, mean_reverse_keyed_sim, reverse_keyed_sign_accuracy,
    mean_all_other_sim, missing_pairs
    """
    index = {item: i for i, item in enumerate(items)}
    pair_sims, expected_signs, missing = [], [], []
    for a, b in pairs:
        if a not in index or b not in index:
            missing.append((a, b))
            continue
        pair_sims.append(similarity_matrix[index[a], index[b]])
        if empirical_signs is not None:
            expected_signs.append(empirical_signs.get((a, b), empirical_signs.get((b, a), -1.0)))
        else:
            expected_signs.append(-1.0)
    pair_sims = np.array(pair_sims)
    expected_signs = np.array(expected_signs)

    n = similarity_matrix.shape[0]
    all_sims = similarity_matrix[~np.eye(n, dtype=bool)]
    matches = float((np.sign(pair_sims) == expected_signs).mean()) if len(pair_sims) else float("nan")

    return {
        "n_pairs": len(pair_sims),
        "mean_reverse_keyed_sim": float(pair_sims.mean()) if len(pair_sims) else float("nan"),
        "reverse_keyed_sign_accuracy": matches,
        "mean_all_other_sim": float(all_sims.mean()),
        "missing_pairs": missing,
    }


def build_comparison_summary(
    similarities: dict[str, np.ndarray],
    items: list[str],
    pairs: list[tuple[str, str]] | None = None,
    reference_name: str | None = None,
    empirical_signs: dict[tuple[str, str], float] | None = None,
) -> pd.DataFrame:
    """
    Shared comparison-table builder used by both content_blind_corrections.py
    and content_aware_corrections.py, so the metric definitions and table
    format are identical regardless of which conditions are being compared.
    """
    reference_name = reference_name or next(iter(similarities))
    reference_sim = similarities[reference_name]

    rows = []
    for name, sim in similarities.items():
        check_similarity_matrix(sim, label=name)
        row = {
            "condition": name,
            "mean_offdiag_sim": mean_offdiag_similarity(sim),
            "structure_corr_vs_reference": 1.0 if name == reference_name else structure_preservation(reference_sim, sim),
        }
        psd = positive_semidefinite_diagnostics(sim)
        row["minimum_eigenvalue"] = psd["minimum_eigenvalue"]
        row["negative_eigenvalue_count"] = psd["negative_eigenvalue_count"]
        row["psd_tolerance"] = psd["psd_tolerance"]
        row["is_psd_within_tolerance"] = psd["is_psd_within_tolerance"]
        if pairs:
            diag = reverse_keyed_diagnostics(sim, items, pairs, empirical_signs=empirical_signs)
            row["mean_reverse_keyed_sim"] = diag["mean_reverse_keyed_sim"]
            row["reverse_keyed_sign_accuracy"] = diag["reverse_keyed_sign_accuracy"]
            row["mean_all_other_sim"] = diag["mean_all_other_sim"]
        rows.append(row)

    return pd.DataFrame(rows).set_index("condition")


def plot_comparison(summary: pd.DataFrame, output_path: str) -> str:
    import matplotlib.pyplot as plt

    conditions = summary.index.tolist()
    has_pairs = "mean_reverse_keyed_sim" in summary.columns

    fig, axes = plt.subplots(1, 2 if has_pairs else 1, figsize=(12 if has_pairs else 5.5, 5))
    if not has_pairs:
        axes = [axes]

    axes[0].bar(conditions, summary["mean_offdiag_sim"], color="steelblue")
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Mean off-diagonal cosine similarity\n(all item pairs)")
    axes[0].set_ylabel("Cosine similarity")
    axes[0].set_xticks(range(len(conditions)))
    axes[0].set_xticklabels(conditions, rotation=45, ha="right", fontsize=8)

    if has_pairs:
        width = 0.38
        x = np.arange(len(conditions))
        axes[1].bar(x - width / 2, summary["mean_reverse_keyed_sim"], width,
                    label="reverse-keyed pairs", color="indianred")
        axes[1].bar(x + width / 2, summary["mean_all_other_sim"], width,
                    label="all other pairs", color="lightgray")
        axes[1].axhline(0, color="black", linewidth=0.8)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(conditions, rotation=45, ha="right", fontsize=8)
        axes[1].set_title("Reverse-keyed pairs vs. everything else")
        axes[1].set_ylabel("Cosine similarity")
        axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


# =============================================================================
# SECTION 5 -- VALIDATION AGAINST REAL HUMAN RESPONSE DATA
# =============================================================================
# Everything above evaluates corrections against a THEORETICAL assumption
# (reverse-keyed pairs should be negatively related). This section computes
# the actual ground truth: real correlations between real people's real
# answers to these exact 300 items, from ecorbari/IPIP300-SCORES on Hugging
# Face (145K+ participants). Embedding-only diagnostics are a proxy; this is
# the thing the proxy is a proxy FOR.

ITEM_RESPONSE_COLUMNS: list[str] = [f"i{i}" for i in range(1, 301)]  # canonical order, do not sort


def compute_empirical_correlation_matrix(item_responses: pd.DataFrame, min_valid_frac: float = 0.5) -> tuple[np.ndarray, int]:
    """
    Pearson correlation matrix over real Likert item responses.

    Why Pearson and not polychoric: polychoric correlation is the more
    textbook-correct choice for 5-point ordinal Likert data, but there is no
    mainstream, fast Python implementation for a 300x300 matrix (this is
    routine in R via `psych`/`polycor`). Pearson on 5-point Likert data is a
    standard, well-precedented simplification in practice; flagged here
    explicitly rather than silently -- a technical reviewer should be able
    to see this decision was made deliberately, not by default.

    Parameters
    ----------
    item_responses : pd.DataFrame, columns i1..i300 IN CANONICAL ORDER
    min_valid_frac : float, drop respondents missing more than this
        fraction of their 300 item responses before computing correlations

    Returns
    -------
    (correlation_matrix, n_respondents_used) : (np.ndarray (300, 300), int)
    """
    before = len(item_responses)
    item_responses = item_responses.dropna(thresh=int(min_valid_frac * item_responses.shape[1]))
    dropped = before - len(item_responses)
    if dropped:
        print(f"Dropped {dropped} respondent(s) with too many missing item responses.")

    print(f"Computing Pearson correlation over {len(item_responses)} respondents "
          f"x {item_responses.shape[1]} items...")
    corr = item_responses.corr(method="pearson").to_numpy()
    return corr, len(item_responses)


def load_empirical_correlation_matrix(path: str) -> np.ndarray:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Run `python foundations.py --mode empirical --input <file>` "
            f"wherever the real response data lives, then copy the resulting "
            f"empirical_correlation_matrix.csv into data/derived/."
        )
    return pd.read_csv(path, header=None).to_numpy()


def empirical_pair_diagnostics(empirical_matrix: np.ndarray, items: list[str], pairs: list[tuple[str, str]]) -> dict:
    """
    What does the ground truth itself say about the reverse-keyed pairs,
    independent of any embedding correction? Important context before
    trusting any sign-accuracy number: if a meaningful fraction of
    "reverse-keyed" pairs are NOT actually negatively correlated in real
    data, that is informative about the theoretical assumption itself, not
    only about how well a correction recovers it.
    """
    index = {item: i for i, item in enumerate(items)}
    vals = np.array([empirical_matrix[index[a], index[b]] for a, b in pairs if a in index and b in index])
    n = empirical_matrix.shape[0]
    all_vals = empirical_matrix[~np.eye(n, dtype=bool)]
    return {
        "n_pairs": len(vals),
        "mean_empirical_reverse_keyed_corr": float(vals.mean()),
        "frac_reverse_keyed_actually_negative": float((vals < 0).mean()),
        "mean_empirical_all_other_corr": float(all_vals.mean()),
    }


def build_empirical_sign_lookup(
    empirical_matrix: np.ndarray, items: list[str], pairs: list[tuple[str, str]]
) -> dict[tuple[str, str], float]:
    """Real sign per pair, for use as `empirical_signs` in
    reverse_keyed_diagnostics() -- replaces the blanket "-1" theoretical
    assumption with the actual empirical ground truth."""
    index = {item: i for i, item in enumerate(items)}
    signs: dict[tuple[str, str], float] = {}
    for a, b in pairs:
        if a not in index or b not in index:
            continue
        val = empirical_matrix[index[a], index[b]]
        signs[(a, b)] = float(np.sign(val)) if val != 0 else -1.0
    return signs


# =============================================================================
# SECTION 5b -- ENGLISH-SPEAKING-COUNTRY SAMPLE RESTRICTION
# =============================================================================
# Restricts the empirical validation sample to respondents from
# predominantly English-speaking countries, as a hard-fact proxy for native
# English fluency. ecorbari/IPIP300-SCORES has no first-language field --
# "country" (collected at survey time) is the only nationality/language-
# adjacent signal available, so this IS a proxy, not a direct measure, and
# should be reported as one: a UK respondent is not guaranteed to be a
# native English speaker, and a native English speaker resident in, say,
# India or the Philippines is excluded by this criterion. It's the best
# available hard-fact criterion given what the file actually contains.
#
# WHY THESE SIX COUNTRIES, SPECIFICALLY
# ------------------------------------------
# Restricted to Kachru's (1985) "Inner Circle": countries where English is
# the majority NATIVE language, not merely an official or administrative
# one. This deliberately excludes "Outer Circle" countries (e.g. India,
# Nigeria, Philippines, Singapore) where English is official/widely used in
# administration and education but is the first language of a minority of
# the population -- a principled, citable line, not a personal judgment
# call. Ireland is included even though it sits outside Kachru's original
# circle diagram, since English is unambiguously the majority home language
# there (Irish/Gaelic is the constitutional first official language, but
# not the majority home language).
#
#     United States, United Kingdom, Canada, Australia, New Zealand, Ireland
#
# STRING MATCHING IS NOT A SINGLE EXACT STRING -- HERE'S WHY
# ----------------------------------------------------------------
# The raw "country" field is free text, not an ISO code. Direct inspection
# of this dataset (rows 0-99 and rows 90,000-90,099 -- ~0.14% of the full
# 145K, sampled from opposite ends of the file to catch any drift in
# labeling convention over the data-collection period) found "USA" and
# "UK" used as abbreviations, while every other country observed in that
# sample ("Canada", "Australia", "New Zealand", "Ireland", "Denmark",
# "Singapore", ...) appears as a full name. Matching below therefore uses a
# documented alias list per country (normalized to lowercase, stripped
# whitespace) rather than one exact string per country.
#
# Because only a small fraction of the 145K rows were directly inspected,
# filter_to_english_speaking_countries() ALWAYS prints the full
# value_counts() of the country column before filtering. This is not
# optional -- it is how any spelling variant NOT in the alias list below
# becomes visible (e.g. if some other batch of the data used "U.S." or
# "England" instead), rather than that respondent being silently and
# incorrectly dropped as non-English-speaking.

ENGLISH_SPEAKING_COUNTRY_ALIASES: dict[str, set[str]] = {
    "United States": {"usa", "us", "united states", "united states of america", "u.s.a.", "u.s."},
    "United Kingdom": {"uk", "gb", "united kingdom", "great britain", "u.k.", "england", "scotland", "wales"},
    "Canada": {"canada"},
    "Australia": {"australia"},
    "New Zealand": {"new zealand"},
    "Ireland": {"ireland"},
}

_ALL_ENGLISH_ALIASES: set[str] = {
    alias for aliases in ENGLISH_SPEAKING_COUNTRY_ALIASES.values() for alias in aliases
}


def is_english_speaking_country(country_value: object) -> bool:
    """
    True if `country_value` matches one of the Kachru Inner Circle alias
    sets above, after lowercasing and stripping whitespace. Missing or
    non-string values return False (excluded) -- a conservative default,
    since an unknown country should never be assumed English-speaking.
    """
    if not isinstance(country_value, str):
        return False
    return country_value.strip().lower() in _ALL_ENGLISH_ALIASES


def filter_to_english_speaking_countries(
    df: pd.DataFrame, country_column: str = "country"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Restrict `df` to rows from Kachru Inner Circle countries. Always prints
    the country value_counts() before AND after filtering -- see the
    Section 5b module docstring above for why that print is load-bearing,
    not decorative, for a proxy filter on an unverified free-text field.

    Returns
    -------
    (kept, dropped) : (pd.DataFrame, pd.DataFrame), both including the
    country column, so `dropped` can be spot-checked for any missed alias.
    """
    if country_column not in df.columns:
        raise ValueError(
            f"'{country_column}' column not found -- cannot apply the English-speaking-country "
            f"filter. Pass the correct column via country_column=, or --no-country-filter to skip."
        )

    print(f"\nCountry value counts BEFORE filtering "
          f"(top 20 of {df[country_column].nunique()} distinct values):")
    print(df[country_column].value_counts().head(20).to_string())

    mask = df[country_column].apply(is_english_speaking_country)
    kept, dropped = df[mask].copy(), df[~mask].copy()

    print(f"\nEnglish-speaking-country filter "
          f"(Kachru Inner Circle: {', '.join(ENGLISH_SPEAKING_COUNTRY_ALIASES)}):")
    print(f"  kept:    {len(kept):>7} respondents")
    print(f"  dropped: {len(dropped):>7} respondents ({len(dropped) / len(df):.1%})")
    print(f"\nRetained-sample country breakdown:")
    print(kept[country_column].value_counts().to_string())

    return kept, dropped


# =============================================================================
# ENTRY POINT
# =============================================================================

def _item_text_sha256(items: list[str]) -> str:
    payload = json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in ("sentence-transformers", "transformers", "torch", "numpy", "pandas"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _embedding_cache_status(
    embeddings_path: str,
    similarity_path: str,
    manifest_path: str,
    item_stems: list[str],
    model_name: str,
    model_revision: str | None,
) -> tuple[bool, str]:
    """Reuse a cache only when its manifest, item order, and raw matrix agree."""
    if not all(os.path.exists(path) for path in (embeddings_path, similarity_path, manifest_path)):
        return False, "embeddings, raw similarities, or the run manifest is missing"
    try:
        with open(manifest_path, encoding="utf-8") as f:
            manifest = json.load(f)
        if manifest.get("item_text_sha256") != _item_text_sha256(item_stems):
            return False, "the cached item-text fingerprint does not match item_metadata.csv"
        if manifest.get("model_name") != model_name:
            return False, "the cached model name does not match the requested model"
        if model_revision and model_revision not in (
            manifest.get("requested_model_revision"),
            manifest.get("resolved_model_revision"),
        ):
            return False, "the requested model revision does not match the cached revision"
        _, embeddings = load_embeddings(embeddings_path, expected_items=item_stems)
        raw_similarity = pd.read_csv(similarity_path, header=None).to_numpy(dtype=np.float64)
        check_similarity_matrix(raw_similarity, label="cached_1_raw")
        if raw_similarity.shape != (len(item_stems), len(item_stems)):
            return False, "the cached raw similarity matrix has the wrong shape"
        if not np.allclose(
            raw_similarity, cosine_similarity_matrix(embeddings), atol=1e-7, rtol=1e-7
        ):
            return False, "the cached raw matrix does not match the cached embeddings"
        if manifest.get("embedding_shape") != list(embeddings.shape):
            return False, "the cached embedding shape does not match its manifest"
    except Exception as exc:
        return False, f"the cache could not be validated ({type(exc).__name__}: {exc})"
    return True, "validated"


def _write_embedding_manifest(
    manifest_path: str,
    item_stems: list[str],
    embeddings: np.ndarray,
    model_metadata: dict[str, object],
) -> None:
    manifest = {
        "schema_version": 1,
        **model_metadata,
        "item_count": len(item_stems),
        "embedding_shape": list(embeddings.shape),
        "item_text_sha256": _item_text_sha256(item_stems),
        "python_version": platform.python_version(),
        "package_versions": _package_versions(),
        "encode_kwargs": {"normalize_embeddings": False},
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _run_embeddings_mode(
    base_dir: str,
    force: bool,
    plot: bool,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    model_revision: str | None = None,
) -> None:
    project_root = Path(base_dir)
    metadata_path = project_root / "data" / "metadata" / "item_metadata.csv"
    derived_dir = project_root / "data" / "derived"
    derived_dir.mkdir(parents=True, exist_ok=True)
    embeddings_path = derived_dir / "embeddings.csv"
    similarity_path = derived_dir / "similarity_matrix_1_raw.csv"
    manifest_path = derived_dir / "embedding_manifest.json"
    item_stems = load_item_pool(str(metadata_path))

    cache_is_current = False
    if not force:
        cache_is_current, reason = _embedding_cache_status(
            embeddings_path, similarity_path, manifest_path,
            item_stems, model_name, model_revision,
        )
        if cache_is_current:
            print(f"Validated cached embeddings and raw similarities using {manifest_path}.")
        else:
            print(f"Cache not reused: {reason}. Recomputing embeddings.")

    if not cache_is_current:
        model_metadata: dict[str, object] = {}
        embeddings = compute_embeddings(
            item_stems, model_name=model_name,
            model_revision=model_revision, metadata_out=model_metadata,
        )
        similarity = cosine_similarity_matrix(embeddings)
        check_similarity_matrix(similarity, label="1_raw")
        save_embeddings_csv(item_stems, embeddings, embeddings_path)
        save_similarity_csv(similarity, similarity_path)
        _write_embedding_manifest(manifest_path, item_stems, embeddings, model_metadata)
        print(f"Embeddings shape: {embeddings.shape}")
        print(f"Saved -> {embeddings_path}")
        print(f"Saved -> {similarity_path}")
        print(f"Saved run provenance -> {manifest_path}")
        if not model_metadata.get("resolved_model_revision"):
            print("WARNING: the model's resolved Hub commit was not exposed by this Sentence Transformers version. "
                  "Pass --model-revision with a commit SHA for a fully pinned rerun.")

    if plot:
        heatmap_path = str(derived_dir / "heatmap_1_raw.png")
        visualize_similarity_matrix(embeddings_path, similarity_path, heatmap_path)
        print(f"Saved -> {heatmap_path}")


def _run_empirical_mode(
    base_dir: str,
    input_path: str,
    output_name: str,
    country_column: str = "country",
    apply_country_filter: bool = True,
) -> None:
    derived_dir = Path(base_dir) / "data" / "derived"
    derived_dir.mkdir(parents=True, exist_ok=True)
    read_columns = list(ITEM_RESPONSE_COLUMNS)
    if apply_country_filter:
        read_columns = read_columns + [country_column]

    if input_path.endswith(".parquet"):
        df = pd.read_parquet(input_path, columns=read_columns)
    else:
        df = pd.read_csv(input_path, usecols=read_columns)
    missing = [c for c in ITEM_RESPONSE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing {len(missing)} expected item column(s), e.g. {missing[:5]}.")

    if apply_country_filter:
        df, dropped = filter_to_english_speaking_countries(df, country_column=country_column)
        dropped_log_path = str(derived_dir / "empirical_excluded_non_english_speaking.csv")
        dropped[[country_column]].to_csv(dropped_log_path, index=False)
        print(f"Saved excluded-respondent country log -> {dropped_log_path}")
    else:
        print("\n(--no-country-filter passed: sample NOT restricted by country. "
              "Do not report this run's numbers as the English-speaking-only result.)")

    df = df[ITEM_RESPONSE_COLUMNS]  # drop country column, enforce canonical numeric order

    corr, n_used = compute_empirical_correlation_matrix(df)
    output_file = Path(output_name)
    output_path = output_file if output_file.is_absolute() else derived_dir / output_file
    pd.DataFrame(corr).to_csv(output_path, index=False, header=False)

    print(f"\nSaved {corr.shape[0]}x{corr.shape[1]} empirical correlation matrix -> {output_path}")
    print(f"(based on N={n_used} respondents; English-speaking-country filter "
          f"{'APPLIED' if apply_country_filter else 'NOT applied'})")
    off_diag = corr[~np.eye(corr.shape[0], dtype=bool)]
    print(f"Mean off-diagonal empirical correlation: {off_diag.mean():+.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Foundations: raw embeddings, correction toolbox, and empirical validation."
    )
    parser.add_argument("--mode", choices=["embeddings", "empirical"], default="embeddings")
    parser.add_argument("--force", action="store_true", help="[embeddings mode] recompute even if cached.")
    parser.add_argument("--skip-plot", action="store_true", help="[embeddings mode] skip the heatmap.")
    parser.add_argument("--model-name", default=DEFAULT_EMBEDDING_MODEL,
                        help="[embeddings mode] Sentence Transformers model identifier.")
    parser.add_argument("--model-revision", default=None,
                        help="[embeddings mode] optional Hub revision or commit SHA; prefer a commit SHA for repeatability.")
    parser.add_argument("--input", type=str, default=None,
                         help="[empirical mode] path to response data (.parquet or .csv) with i1..i300 columns.")
    parser.add_argument("--output", type=str, default="empirical_correlation_matrix.csv",
                         help="[empirical mode] output filename.")
    parser.add_argument("--country-column", type=str, default="country",
                         help="[empirical mode] column holding respondent country (default: 'country').")
    parser.add_argument("--no-country-filter", action="store_true",
                         help="[empirical mode] skip the English-speaking-country restriction "
                              "(Kachru Inner Circle). Off by default -- filtering is the intended run.")
    args = parser.parse_args()

    base_dir = str(Path(__file__).resolve().parent.parent)

    if args.mode == "embeddings":
        _run_embeddings_mode(
            base_dir, force=args.force, plot=not args.skip_plot,
            model_name=args.model_name, model_revision=args.model_revision,
        )
    else:
        if not args.input:
            parser.error("--mode empirical requires --input <path to response data>")
        _run_empirical_mode(
            base_dir, args.input, args.output,
            country_column=args.country_column,
            apply_country_filter=not args.no_country_filter,
        )


if __name__ == "__main__":
    main()
