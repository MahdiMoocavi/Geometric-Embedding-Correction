# Data directory

## metadata/

The tracked CSV files here define the canonical IPIP-NEO-300 item order, item domain/facet/keying metadata, the 696 reverse-keyed evaluation pairs, and the 654 same-keyed artifact-control pairs. These are project inputs.

## raw/

`IPIP300-SCORES.parquet` is the response dataset added to the repository. The accompanying `README.md` preserves the dataset card supplied with that file, including its declared MIT license and source links.

## derived/

Embedding caches, similarity matrices, empirical correlation matrices, manifests, plots, and comparison tables are generated here. These files are reproducible outputs and are ignored by Git by default.

The scripts rely on the `i1`–`i300` columns being in the canonical order specified by `metadata/item_metadata.csv`. The actual Parquet schema and response coding should be confirmed before interpreting empirical results.
