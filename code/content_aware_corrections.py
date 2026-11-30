"""Build methods 5–8 using known domain and facet labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from foundations import (
    cosine_similarity_matrix,
    drop_top_pcs,
    ensure_embeddings,
    group_center,
    load_item_metadata,
    save_similarity_csv,
    splice_by_scope,
    zca_whiten,
)
from content_blind_corrections import compute_content_blind_similarities

METHOD_NAMES = (
    "5_domain_centered",
    "6_facet_centered",
    "7_nested_drop_top",
    "8_nested_zca",
)


def compute_content_aware_similarities(
    embeddings: np.ndarray,
    items: list[str],
    domain_of: dict[str, str],
    facet_of: dict[str, str],
    content_blind: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Return four label-informed matrices; methods 7–8 switch by pair scope."""
    blind = content_blind or compute_content_blind_similarities(embeddings)
    abtt = drop_top_pcs(embeddings, m=1)
    zca = zca_whiten(embeddings, alpha=0.5, eps_frac=0.01)

    domain = cosine_similarity_matrix(group_center(embeddings, items, domain_of))
    facet = cosine_similarity_matrix(group_center(embeddings, items, facet_of))
    nested_abtt = splice_by_scope(
        blind["3_drop_top_pc"],
        cosine_similarity_matrix(group_center(abtt, items, domain_of)),
        cosine_similarity_matrix(group_center(abtt, items, facet_of)),
        items,
        domain_of,
        facet_of,
    )
    nested_zca = splice_by_scope(
        blind["4_zca_half_whitened"],
        cosine_similarity_matrix(group_center(zca, items, domain_of)),
        cosine_similarity_matrix(group_center(zca, items, facet_of)),
        items,
        domain_of,
        facet_of,
    )
    return {
        METHOD_NAMES[0]: domain,
        METHOD_NAMES[1]: facet,
        METHOD_NAMES[2]: nested_abtt,
        METHOD_NAMES[3]: nested_zca,
    }


def run(project_root: str | Path | None = None) -> dict[str, np.ndarray]:
    """Create and save methods 5–8 for the full pipeline."""
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parent.parent
    items, embeddings = ensure_embeddings(root)
    metadata = load_item_metadata(root / "data" / "metadata" / "item_metadata.csv")
    if metadata.index.tolist() != items:
        raise ValueError("Item metadata order does not match the embedding order.")

    domain_of = metadata["domain"].to_dict()
    facet_of = metadata["facet_code"].to_dict()
    blind = compute_content_blind_similarities(embeddings)
    matrices = compute_content_aware_similarities(
        embeddings, items, domain_of, facet_of, content_blind=blind
    )
    output = root / "data" / "derived"
    output.mkdir(parents=True, exist_ok=True)
    for name, matrix in matrices.items():
        save_similarity_csv(matrix, output / f"similarity_matrix_{name}.csv")
    print(f"Saved {len(matrices)} metadata-informed matrices to {output}.")
    return matrices


def main() -> None:
    parser = argparse.ArgumentParser(description="Create label-informed methods 5–8.")
    parser.add_argument("--project-root", type=Path)
    args = parser.parse_args()
    run(args.project_root)


if __name__ == "__main__":
    main()
