"""Shared item, embedding, and correction utilities for the validation pipeline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_EMBEDDING_MODEL = "all-mpnet-base-v2"


def load_item_pool(path: str | Path) -> list[str]:
    """Load unique item text in the study's fixed order."""
    frame = pd.read_csv(path)
    if "item" not in frame or frame["item"].isna().any():
        raise ValueError(f"{path} must contain nonblank item text.")
    items = frame["item"].astype(str).tolist()
    if not items or any(not item.strip() for item in items) or len(set(items)) != len(items):
        raise ValueError(f"{path} has blank or duplicate item text.")
    return items


def compute_embeddings(
    texts: list[str],
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    model_revision: str | None = None,
    metadata_out: dict[str, object] | None = None,
) -> np.ndarray:
    """Encode item text and record the resolved model revision."""
    from sentence_transformers import SentenceTransformer

    kwargs = {"revision": model_revision} if model_revision else {}
    model = SentenceTransformer(model_name, **kwargs)
    vectors = model.encode(
        texts, convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=True
    )
    if metadata_out is not None:
        revision = None
        for module in getattr(model, "_modules", {}).values():
            config = getattr(getattr(module, "auto_model", None), "config", None)
            revision = getattr(config, "_commit_hash", None)
            if revision:
                break
        metadata_out.update({
            "model_name": model_name,
            "requested_model_revision": model_revision,
            "resolved_model_revision": revision,
        })
    return np.asarray(vectors, dtype=np.float64)


def cosine_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """Return cosine similarity for every item pair."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Cosine similarity is undefined for a zero vector.")
    unit = vectors / norms
    return unit @ unit.T


def save_embeddings_csv(items: list[str], vectors: np.ndarray, path: str | Path) -> None:
    """Save item labels beside their embedding rows."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["item", *[f"dim_{i}" for i in range(vectors.shape[1])]])
        writer.writerows([item, *row] for item, row in zip(items, vectors))


def save_similarity_csv(matrix: np.ndarray, path: str | Path) -> None:
    """Save a headerless square similarity matrix."""
    np.savetxt(path, matrix, delimiter=",")


def load_embeddings(
    path: str | Path, expected_items: list[str] | None = None
) -> tuple[list[str], np.ndarray]:
    """Load embeddings and check their labels and values."""
    frame = pd.read_csv(path)
    if "item" not in frame or frame["item"].isna().any():
        raise ValueError(f"{path} must contain an item column.")
    items = frame["item"].astype(str).tolist()
    if len(set(items)) != len(items):
        raise ValueError(f"{path} contains duplicate items.")
    if expected_items is not None and items != expected_items:
        raise ValueError(f"{path} item order does not match item_metadata.csv.")
    try:
        vectors = frame.drop(columns="item").to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path} contains nonnumeric embedding values.") from exc
    if vectors.ndim != 2 or vectors.shape[0] != len(items) or vectors.shape[1] == 0:
        raise ValueError(f"{path} has an invalid embedding shape: {vectors.shape}.")
    if not np.isfinite(vectors).all():
        raise ValueError(f"{path} contains NaN or infinite values.")
    return items, vectors


def load_item_metadata(path: str | Path) -> pd.DataFrame:
    """Load the item labels used by the metadata-aware methods."""
    frame = pd.read_csv(path)
    required = {"item", "domain", "facet_code", "keyed"}
    if missing := sorted(required - set(frame.columns)):
        raise ValueError(f"{path} is missing: {', '.join(missing)}.")
    if frame[list(required)].isna().any().any() or frame["item"].duplicated().any():
        raise ValueError(f"{path} contains blank metadata or duplicate items.")
    if not set(frame["keyed"].astype(str).str.casefold()).issubset({"plus", "minus"}):
        raise ValueError(f"{path} has keying labels other than 'plus' or 'minus'.")
    return frame.set_index("item")


def check_similarity_matrix(matrix: np.ndarray, label: str = "") -> None:
    """Check that a similarity matrix is finite, square, and symmetric."""
    tag = f"{label}: " if label else ""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] == 0:
        raise ValueError(f"{tag}expected a nonempty square matrix.")
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, atol=1e-7):
        raise ValueError(f"{tag}matrix must be finite and symmetric.")


def mean_center(vectors: np.ndarray) -> np.ndarray:
    """Subtract the mean embedding across items."""
    return vectors - vectors.mean(axis=0, keepdims=True)


def _eigendecompose(centered: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    covariance = centered.T @ centered / max(1, centered.shape[0] - 1)
    values, axes = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    return values[order], axes[:, order]


def drop_top_pcs(vectors: np.ndarray, m: int = 1) -> np.ndarray:
    """Center embeddings and remove the first m principal directions."""
    if m < 1 or m >= min(vectors.shape):
        raise ValueError("m must be at least 1 and smaller than both matrix dimensions.")
    centered = mean_center(vectors)
    _, axes = _eigendecompose(centered)
    top = axes[:, :m]
    return centered - (centered @ top) @ top.T


def zca_whiten(vectors: np.ndarray, alpha: float = 0.5, eps_frac: float = 0.01) -> np.ndarray:
    """Center embeddings and softly rescale PCA directions by variance."""
    if alpha < 0 or eps_frac <= 0:
        raise ValueError("alpha must be nonnegative and eps_frac must be positive.")
    centered = mean_center(vectors)
    values, axes = _eigendecompose(centered)
    eps = eps_frac * max(float(values[0]), 1e-12)
    coordinates = centered @ axes
    return (coordinates / np.maximum(values + eps, 1e-12) ** (alpha / 2)) @ axes.T


def group_center(
    vectors: np.ndarray, items: list[str], group_of: dict[str, str]
) -> np.ndarray:
    """Subtract each item's group mean."""
    groups = pd.Series([group_of[item] for item in items])
    means = pd.DataFrame(vectors).groupby(groups).transform("mean").to_numpy()
    return vectors - means


def splice_by_scope(
    global_matrix: np.ndarray,
    domain_matrix: np.ndarray,
    facet_matrix: np.ndarray,
    items: list[str],
    domain_of: dict[str, str],
    facet_of: dict[str, str],
) -> np.ndarray:
    """Use the matching representation for each pair's domain/facet scope."""
    domains = np.array([domain_of[item] for item in items])
    facets = np.array([facet_of[item] for item in items])
    same_domain = domains[:, None] == domains[None, :]
    same_facet = facets[:, None] == facets[None, :]
    result = global_matrix.copy()
    result[same_domain & ~same_facet] = domain_matrix[same_domain & ~same_facet]
    result[same_facet] = facet_matrix[same_facet]
    return result


def _item_fingerprint(items: list[str]) -> str:
    payload = json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _package_versions() -> dict[str, str]:
    versions = {}
    for name in ("sentence-transformers", "transformers", "torch", "numpy", "pandas"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return versions


def _cache_is_current(
    embeddings_path: Path,
    similarity_path: Path,
    manifest_path: Path,
    items: list[str],
    model_name: str,
    model_revision: str | None,
) -> bool:
    """Reuse the cache only when its inputs and raw cosine matrix agree."""
    if not all(path.is_file() for path in (embeddings_path, similarity_path, manifest_path)):
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("item_text_sha256") != _item_fingerprint(items):
            return False
        if manifest.get("model_name") != model_name:
            return False
        if model_revision and model_revision not in (
            manifest.get("requested_model_revision"), manifest.get("resolved_model_revision")
        ):
            return False
        _, vectors = load_embeddings(embeddings_path, items)
        raw = pd.read_csv(similarity_path, header=None).to_numpy(dtype=float)
        return (
            raw.shape == (len(items), len(items))
            and np.allclose(raw, cosine_similarity_matrix(vectors), atol=1e-7, rtol=1e-7)
            and manifest.get("embedding_shape") == list(vectors.shape)
        )
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def ensure_embeddings(
    project_root: str | Path | None = None,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    model_revision: str | None = None,
    force: bool = False,
) -> tuple[list[str], np.ndarray]:
    """Create or reuse the canonical embedding file."""
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parent.parent
    metadata = root / "data" / "metadata" / "item_metadata.csv"
    derived = root / "data" / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    embedding_path = derived / "embeddings.csv"
    similarity_path = derived / "similarity_matrix_1_raw.csv"
    manifest_path = derived / "embedding_manifest.json"
    items = load_item_pool(metadata)

    if force or not _cache_is_current(
        embedding_path, similarity_path, manifest_path, items, model_name, model_revision
    ):
        model_data: dict[str, object] = {}
        vectors = compute_embeddings(items, model_name, model_revision, model_data)
        raw = cosine_similarity_matrix(vectors)
        save_embeddings_csv(items, vectors, embedding_path)
        save_similarity_csv(raw, similarity_path)
        manifest = {
            **model_data,
            "item_count": len(items),
            "embedding_shape": list(vectors.shape),
            "item_text_sha256": _item_fingerprint(items),
            "python_version": platform.python_version(),
            "package_versions": _package_versions(),
            "encode_kwargs": {"normalize_embeddings": False},
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Created {len(items)} embeddings with {model_name}.")
    else:
        print(f"Reusing validated embeddings from {embedding_path}.")

    return load_embeddings(embedding_path, expected_items=items)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create or reuse item embeddings.")
    parser.add_argument("--force", action="store_true", help="Recompute the embeddings.")
    parser.add_argument("--model-name", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--model-revision")
    args = parser.parse_args()
    ensure_embeddings(model_name=args.model_name, model_revision=args.model_revision, force=args.force)


if __name__ == "__main__":
    main()
