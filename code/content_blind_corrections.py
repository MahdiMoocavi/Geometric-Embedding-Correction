"""Build methods 1–4 from embedding geometry alone."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from foundations import (
    cosine_similarity_matrix,
    drop_top_pcs,
    ensure_embeddings,
    mean_center,
    save_similarity_csv,
    zca_whiten,
)

METHOD_NAMES = (
    "1_raw_cosine",
    "2_mean_centered",
    "3_drop_top_pc",
    "4_zca_half_whitened",
)


def compute_content_blind_similarities(
    embeddings: np.ndarray,
    drop_top_m: int = 1,
    zca_alpha: float = 0.5,
    zca_eps_frac: float = 0.01,
) -> dict[str, np.ndarray]:
    """Return raw cosine and three global corrections."""
    vectors = {
        METHOD_NAMES[0]: embeddings,
        METHOD_NAMES[1]: mean_center(embeddings),
        METHOD_NAMES[2]: drop_top_pcs(embeddings, m=drop_top_m),
        METHOD_NAMES[3]: zca_whiten(
            embeddings, alpha=zca_alpha, eps_frac=zca_eps_frac
        ),
    }
    return {name: cosine_similarity_matrix(value) for name, value in vectors.items()}


def run(project_root: str | Path | None = None) -> dict[str, np.ndarray]:
    """Create and save methods 1–4 for the full pipeline."""
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parent.parent
    items, embeddings = ensure_embeddings(root)
    output = root / "data" / "derived"
    output.mkdir(parents=True, exist_ok=True)

    matrices = compute_content_blind_similarities(embeddings)
    for name, matrix in matrices.items():
        save_similarity_csv(matrix, output / f"similarity_matrix_{name}.csv")
    print(f"Saved {len(matrices)} content-blind matrices to {output}.")
    return matrices


def main() -> None:
    parser = argparse.ArgumentParser(description="Create embedding-only methods 1–4.")
    parser.add_argument("--project-root", type=Path)
    args = parser.parse_args()
    run(args.project_root)


if __name__ == "__main__":
    main()
