"""Shared item, embedding, and correction helpers for the study pipeline.

Run validation.py for the complete response-based comparison.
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

# SECTION 1 -- THE ITEM POOL

def load_item_pool(item_metadata_path: str) -> list[str]:
    """Load item text in canonical metadata order."""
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

# SECTION 2 -- RAW EMBEDDINGS AND COSINE SIMILARITY

DEFAULT_EMBEDDING_MODEL = "all-mpnet-base-v2"

def _resolved_model_revision(model: object) -> str | None:
    """Read the resolved model revision when available."""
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
    """Encode item text and record model provenance."""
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
    """Return all pairwise cosine similarities."""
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
    """Save a headerless similarity matrix."""
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for row in similarity:
            writer.writerow(row.tolist())

def load_embeddings(
    embeddings_path: str, expected_items: list[str] | None = None
) -> tuple[list[str], np.ndarray]:
    """Load embeddings and validate canonical item order."""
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
    """Load and validate item labels and keying metadata."""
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
    """Load the predefined reverse-keyed item pairs."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found -- required for sign-accuracy evaluation.")
    df = pd.read_csv(path)
    return list(zip(df["item_a"], df["item_b"]))

def load_same_keyed_control_pairs(path: str) -> list[tuple[str, str]]:
    """Load the predefined same-keyed control pairs."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found -- required for artifact-controlled evaluation.")
    frame = pd.read_csv(path)
    return list(zip(frame["item_a"], frame["item_b"]))

def validate_pair_items(
    pairs: list[tuple[str, str]], items: list[str], label: str
) -> None:
    """Check pair references and duplicates."""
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
    """Check matrix shape, symmetry, and finite values."""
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
    """Report PSD status without changing the matrix."""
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
    """Save a fixed-scale similarity heatmap."""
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

# SECTION 3 -- THE CORRECTION TOOLBOX

def mean_center(embeddings: np.ndarray) -> np.ndarray:
    """Subtract the global item-embedding mean."""
    return embeddings - embeddings.mean(axis=0, keepdims=True)

def eigendecompose(centered_embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute covariance eigenvalues and eigenvectors."""
    n = centered_embeddings.shape[0]
    cov = (centered_embeddings.T @ centered_embeddings) / (n - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)  # ascending order
    order = np.argsort(eigenvalues)[::-1]
    return eigenvalues[order], eigenvectors[:, order]

def drop_top_pcs(embeddings: np.ndarray, m: int = 1) -> np.ndarray:
    """Remove the leading centered principal components."""
    delta = mean_center(embeddings)
    _, eigenvectors = eigendecompose(delta)
    top_v = eigenvectors[:, :m]              # (n_dims, m)
    projections = delta @ top_v              # (n_items, m)
    removed = projections @ top_v.T          # (n_items, n_dims)
    return delta - removed

def zca_whiten(embeddings: np.ndarray, alpha: float = 0.5, eps_frac: float = 0.01) -> np.ndarray:
    """Rescale centered directions by their variance."""
    delta = mean_center(embeddings)
    eigenvalues, eigenvectors = eigendecompose(delta)
    eps = eps_frac * eigenvalues[0]
    scale = (eigenvalues + eps) ** (alpha / 2)
    scale = np.where(scale < 1e-12, 1e-12, scale)   # belt-and-suspenders floor
    coords = delta @ eigenvectors                    # coordinates in the eigenbasis
    rescaled = coords / scale                        # broadcast over the d eigen-directions
    return rescaled @ eigenvectors.T                 # back to the original embedding basis

def group_center(vectors: np.ndarray, items: list[str], group_of: dict[str, str]) -> np.ndarray:
    """Subtract each group mean from its vectors."""
    df = pd.DataFrame(vectors, index=items)
    groups = pd.Series([group_of[it] for it in items], index=items)
    group_means = df.groupby(groups).transform("mean")
    return (df - group_means).to_numpy()

def mechanical_centering_floor(group_size: int) -> float:
    """Return the centering reference for a group size."""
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
    """Use facet, domain, or global similarity for each pair."""
    domains = np.array([domain_of[it] for it in items])
    facets = np.array([facet_of[it] for it in items])

    same_domain = domains[:, None] == domains[None, :]
    same_facet = facets[:, None] == facets[None, :]

    spliced = sim_global.copy()
    spliced[same_domain & ~same_facet] = sim_domain[same_domain & ~same_facet]
    spliced[same_facet] = sim_facet[same_facet]
    return spliced

# Embedding cache and command-line entry point.

# ENTRY POINT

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
    """Check cached files against the manifest."""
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

def ensure_embeddings(
    project_root: str | Path | None = None,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    model_revision: str | None = None,
    force: bool = False,
) -> tuple[list[str], np.ndarray]:
    """Document ensure_embeddings briefly."""
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parent.parent
    _run_embeddings_mode(
        str(root),
        force=force,
        plot=False,
        model_name=model_name,
        model_revision=model_revision,
    )
    metadata_path = root / "data" / "metadata" / "item_metadata.csv"
    items = load_item_pool(str(metadata_path))
    return load_embeddings(
        str(root / "data" / "derived" / "embeddings.csv"),
        expected_items=items,
    )

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create or reuse the canonical item embeddings."
    )
    parser.add_argument("--force", action="store_true", help="Recompute the embedding cache.")
    parser.add_argument("--skip-plot", action="store_true", help="Skip the raw-similarity heatmap.")
    parser.add_argument("--model-name", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--model-revision", default=None)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    _run_embeddings_mode(
        str(root),
        force=args.force,
        plot=not args.skip_plot,
        model_name=args.model_name,
        model_revision=args.model_revision,
    )

if __name__ == "__main__":
    main()
