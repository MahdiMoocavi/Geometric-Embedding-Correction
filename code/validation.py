"""Preflight the response dataset schema before empirical analysis.

This command does not compute correlations or validation metrics. It checks
whether the source has the expected item columns and writes a metadata-only
JSON report so the analysis protocol can be confirmed before processing data.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

EXPECTED_ITEM_COLUMNS = [f"i{i}" for i in range(1, 301)]
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _schema_for(path: Path) -> tuple[list[str], dict[str, str], int | None, dict[str, bool] | None]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError(
                "Reading Parquet requires pyarrow. Install it with pip install pyarrow."
            ) from exc
        parquet = pq.ParquetFile(path)
        schema = parquet.schema_arrow
        names = schema.names
        field_types = {field.name: str(field.type) for field in schema}
        numeric = {
            name: pa.types.is_integer(schema.field(name).type)
            or pa.types.is_floating(schema.field(name).type)
            for name in EXPECTED_ITEM_COLUMNS if name in names
        }
        return names, field_types, parquet.metadata.num_rows, numeric

    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            names = next(csv.reader(handle), [])
        return names, {}, None, None

    raise ValueError("Input must be a .parquet or .csv file.")


def audit_dataset(input_path: Path) -> dict[str, Any]:
    if not input_path.is_file():
        raise FileNotFoundError(f"Input dataset not found: {input_path}")

    columns, field_types, row_count, numeric = _schema_for(input_path)
    duplicates = sorted({name for name in columns if columns.count(name) > 1})
    missing = [name for name in EXPECTED_ITEM_COLUMNS if name not in columns]
    nonnumeric = sorted(name for name, is_numeric in (numeric or {}).items() if not is_numeric)

    return {
        "input_file": str(input_path),
        "format": input_path.suffix.lower().lstrip("."),
        "row_count": row_count,
        "column_count": len(columns),
        "expected_item_column_count": len(EXPECTED_ITEM_COLUMNS),
        "present_item_column_count": len(EXPECTED_ITEM_COLUMNS) - len(missing),
        "missing_item_columns": missing,
        "duplicate_columns": duplicates,
        "country_column_present": "country" in columns,
        "parquet_item_columns_numeric": numeric,
        "nonnumeric_parquet_item_columns": nonnumeric,
        "parquet_schema": field_types,
        "ready_for_correlation_preparation": not missing and not duplicates and not nonnumeric,
        "not_checked": [
            "Whether i1 through i300 map to the canonical item texts in the intended order.",
            "Whether values are raw item responses or have already been reverse-scored.",
            "Response scale, consent, and dataset-use terms.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check response-data columns and write a metadata-only schema audit."
    )
    parser.add_argument(
        "--input",
        default="data/raw/IPIP300-SCORES.parquet",
        help="CSV or Parquet response dataset; defaults to data/raw/IPIP300-SCORES.parquet.",
    )
    parser.add_argument(
        "--output",
        default="data/derived/input_schema_audit.json",
        help="JSON report path; defaults to data/derived/input_schema_audit.json.",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path
    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    report = audit_dataset(input_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Schema audit saved to {output_path}")
    print(f"Items present: {report['present_item_column_count']}/300")
    print(f"Country column present: {report['country_column_present']}")
    if report["missing_item_columns"]:
        print(f"Missing item columns: {report['missing_item_columns'][:10]}")
    if report["duplicate_columns"]:
        print(f"Duplicate columns: {report['duplicate_columns']}")
    if report["nonnumeric_parquet_item_columns"]:
        print(f"Non-numeric Parquet item columns: {report['nonnumeric_parquet_item_columns']}")
    if not report["ready_for_correlation_preparation"]:
        raise SystemExit(2)
    print("Schema preflight passed. This does not verify item mapping or response coding.")


if __name__ == "__main__":
    main()
