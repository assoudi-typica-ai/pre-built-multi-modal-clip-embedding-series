"""
HuggingFace → Oracle 26ai dataset importer.

Infers the Oracle table DDL from the HuggingFace dataset schema,
adds ID (primary key) and VECTOR columns automatically,
annotates the Oracle table with dataset card metadata,
and inserts all rows via a single executemany call.

Usage (backward-compatible — defaults to the CLIP demo dataset):
    python clip_demo_import_dataset.py

Generic usage:
    python clip_demo_import_dataset.py \\
        --dataset tahaman/DamageCarDataset \\
        --table damage_car_table \\
        --vector-dim 512

Preview DDL without touching the database:
    python clip_demo_import_dataset.py \\
        --dataset tahaman/DamageCarDataset \\
        --table damage_car_table \\
        --dry-run

Prerequisites:
    - Oracle 26ai running in Docker with demo_vec user created (run clip_demo_setup.sql)
    - Python 3.10+ with: pip install oracledb datasets pillow
"""

import argparse
import io
import json
import re

import oracledb
from datasets import load_dataset
from huggingface_hub import dataset_info as hf_hub_info
from datasets.features import Audio as HFAudio
from datasets.features import ClassLabel
from datasets.features import Image as HFImage
from datasets.features import Sequence, Value

# ── Connection settings ───────────────────────────────────────────────────────
DB_HOST    = "localhost"
DB_PORT    = 1521
DB_SERVICE = "FREEPDB1"
DB_USER    = "demo_vec"
DB_PASS    = "demo_vec"
# ─────────────────────────────────────────────────────────────────────────────

_VALUE_TYPE_MAP = {
    "string":  "VARCHAR2(4000)",   # overridden per-column by _analyze_string_cols
    "int8":    "NUMBER", "int16":  "NUMBER", "int32": "NUMBER", "int64": "NUMBER",
    "uint8":   "NUMBER", "uint16": "NUMBER", "uint32": "NUMBER", "uint64": "NUMBER",
    "float32": "BINARY_FLOAT",
    "float64": "BINARY_DOUBLE",
    "bool":    "NUMBER(1)",
}


# ── Schema inference ──────────────────────────────────────────────────────────

def _col_name(name: str) -> str:
    """Sanitize a HuggingFace column name for use as an Oracle identifier."""
    safe = re.sub(r"[^A-Za-z0-9_$#]", "_", name)
    return ("col_" + safe if safe and safe[0].isdigit() else safe)[:128]


def _feature_to_oracle(feature) -> tuple[str, callable]:
    """Return (oracle_type_string, transform_fn) for a HuggingFace feature."""
    if isinstance(feature, HFImage):
        return "BLOB", _img_to_bytes

    if isinstance(feature, HFAudio):
        return "BLOB", lambda x: x.get("bytes") if x else None

    if isinstance(feature, ClassLabel):
        names = feature.names
        return (
            "VARCHAR2(255)",
            lambda x, n=names: n[x] if x is not None and 0 <= x < len(n) else None,
        )

    if isinstance(feature, Value):
        oracle_type = _VALUE_TYPE_MAP.get(feature.dtype, "VARCHAR2(4000)")
        if feature.dtype == "string":
            fn = lambda x: str(x) if x is not None else None
        elif feature.dtype in ("float32", "float64"):
            fn = lambda x: float(x) if x is not None else None
        elif feature.dtype == "bool":
            fn = lambda x: (1 if x else 0) if x is not None else None
        else:
            fn = lambda x: int(x) if x is not None else None
        return oracle_type, fn

    if isinstance(feature, Sequence):
        return "CLOB", lambda x: json.dumps(x) if x is not None else None

    return "CLOB", lambda x: str(x) if x is not None else None


def _analyze_string_cols(ds, features: dict) -> dict[str, str]:
    """Scan every Value('string') column and return the tightest VARCHAR2(n) or CLOB."""
    result = {}
    for col, feat in features.items():
        if not (isinstance(feat, Value) and feat.dtype == "string"):
            continue
        max_len = 0
        for split in ds.values():
            for row in split:
                v = row.get(col)
                if v:
                    max_len = max(max_len, len(str(v)))
                if max_len > 4000:
                    break
            if max_len > 4000:
                break
        if max_len <= 255:
            result[col] = "VARCHAR2(255)"
        elif max_len <= 4000:
            result[col] = "VARCHAR2(4000)"
        else:
            result[col] = "CLOB"
    return result


def _img_to_bytes(pil_img) -> bytes | None:
    if pil_img is None:
        return None
    buf = io.BytesIO()
    fmt = getattr(pil_img, "format", None) or "JPEG"
    pil_img.save(buf, format=fmt)
    return buf.getvalue()


# ── SQL generation ────────────────────────────────────────────────────────────

def build_ddl(
    table_name: str, features: dict, vector_dim: int | None,
    type_overrides: dict | None = None,
) -> str:
    overrides = type_overrides or {}
    lines = ["  id                     NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY"]
    for hf_col, feature in features.items():
        col = _col_name(hf_col)
        oracle_type = overrides.get(hf_col) or _feature_to_oracle(feature)[0]
        lines.append(f"  {col:<23} {oracle_type}")
    dim = str(vector_dim) if vector_dim else "*"
    lines.append(f"  {'embedding':<23} VECTOR({dim}, FLOAT32)")
    return "CREATE TABLE {} (\n{}\n)".format(table_name, ",\n".join(lines))


def _fetch_hub_metadata(dataset_name: str) -> dict[str, str]:
    """Fetch dataset card attributes from the HuggingFace Hub (tags-based).

    Returns a dict of annotation_name → value for fields visible on the
    dataset card: modalities, formats, size category, libraries, license.
    Silently returns {} on any network or auth failure.
    """
    try:
        meta = hf_hub_info(dataset_name)
    except Exception:
        return {}

    tags = meta.tags or []
    result = {}

    def _collect(prefix: str) -> str:
        vals = [t[len(prefix):] for t in tags if t.startswith(prefix)]
        return ", ".join(vals) if vals else ""

    if v := _collect("modality:"):
        result["hf_modalities"] = v
    if v := _collect("format:"):
        result["hf_formats"] = v
    if v := _collect("size_categories:"):
        result["hf_size_category"] = v
    if v := _collect("library:"):
        result["hf_libraries"] = v

    # License can appear as tag "license:apache-2.0" or in card_data
    if v := _collect("license:"):
        result["hf_license"] = v
    elif cd := getattr(meta, "card_data", None):
        if lic := getattr(cd, "license", None):
            result["hf_license"] = str(lic)

    # Task categories
    if v := _collect("task_categories:"):
        result["hf_task_categories"] = v

    return result


def build_annotation_sql(
    table_name: str, dataset_name: str, info, num_rows: int,
    hub_meta: dict | None = None,
) -> str | None:
    """Return ALTER TABLE ... ANNOTATIONS (...) SQL, or None if nothing to annotate."""

    def _q(s) -> str:
        return str(s).replace("'", "''")[:1000]

    # Oracle annotation syntax: ADD unquoted_name 'value'
    parts = [f"ADD hf_dataset '{_q(dataset_name)}'"]
    parts.append(f"ADD hf_num_rows '{num_rows}'")
    if getattr(info, "description", None):
        parts.append(f"ADD hf_description '{_q(info.description)}'")
    if getattr(info, "homepage", None):
        parts.append(f"ADD hf_homepage '{_q(info.homepage)}'")

    # Rich card metadata from the Hub (modalities, formats, size, libraries, license)
    for ann_name, ann_val in (hub_meta or {}).items():
        parts.append(f"ADD {ann_name} '{_q(ann_val)}'")

    clause = ",\n    ".join(parts)
    return f"ALTER TABLE {table_name} ANNOTATIONS (\n    {clause}\n)"


def build_insert_sql(table_name: str, columns: list[str]) -> str:
    return (
        f"INSERT INTO {table_name} ({', '.join(columns)}, embedding)"
        f" VALUES ({', '.join(':' + c for c in columns)}, NULL)"
    )


# ── Data utilities ────────────────────────────────────────────────────────────

def build_batch(ds, features: dict) -> list[dict]:
    hf_cols    = list(features.keys())
    ora_cols   = [_col_name(c) for c in hf_cols]
    transforms = {hf: _feature_to_oracle(feat)[1] for hf, feat in features.items()}
    batch = []
    for split in ds.values():
        for row in split:
            batch.append(
                {ora: transforms[hf](row.get(hf)) for ora, hf in zip(ora_cols, hf_cols)}
            )
    return batch


def print_schema(
    table_name: str, features: dict, vector_dim: int | None,
    type_overrides: dict | None = None,
):
    overrides = type_overrides or {}
    dim = str(vector_dim) if vector_dim else "*"
    print(f"\nInferred schema — {table_name}")
    print(f"  {'Column':<24} {'HF Feature':<22} Oracle Type")
    print(f"  {'-'*24} {'-'*22} {'-'*22}")
    print(f"  {'id':<24} {'(identity)':<22} NUMBER PK")
    for hf_col, feature in features.items():
        oracle_type = overrides.get(hf_col) or _feature_to_oracle(feature)[0]
        print(f"  {_col_name(hf_col):<24} {type(feature).__name__:<22} {oracle_type}")
    print(f"  {'embedding':<24} {'(generated)':<22} VECTOR({dim}, FLOAT32)\n")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Import a HuggingFace dataset into an Oracle 26ai table."
    )
    parser.add_argument(
        "--dataset", default="tahaman/DamageCarDataset",
        help="HuggingFace dataset path (default: tahaman/DamageCarDataset)",
    )
    parser.add_argument(
        "--table", default="damage_car_table",
        help="Oracle table name to create and populate (default: damage_car_table)",
    )
    parser.add_argument(
        "--vector-dim", type=int,
        help="VECTOR column dimension (e.g. 512 for CLIP). Omit for VECTOR(*, FLOAT32)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print generated DDL and SQL without touching the database",
    )
    args = parser.parse_args()

    # 1. Load dataset ─────────────────────────────────────────────────────────
    print(f"Loading {args.dataset} …")
    ds       = load_dataset(args.dataset)
    first    = ds[list(ds.keys())[0]]
    features = first.features
    info     = first.info
    num_rows = sum(len(s) for s in ds.values())
    print(f"  Splits : {list(ds.keys())}")
    print(f"  Rows   : {num_rows}")

    # 2. Generate SQL ─────────────────────────────────────────────────────────
    str_overrides = _analyze_string_cols(ds, features)
    print_schema(args.table, features, args.vector_dim, str_overrides)

    print("Fetching dataset card metadata from Hub …")
    hub_meta = _fetch_hub_metadata(args.dataset)
    if hub_meta:
        print(f"  Found : {', '.join(hub_meta.keys())}")

    ora_cols   = [_col_name(c) for c in features.keys()]
    ddl        = build_ddl(args.table, features, args.vector_dim, str_overrides)
    ann_sql    = build_annotation_sql(args.table, args.dataset, info, num_rows, hub_meta)
    insert_sql = build_insert_sql(args.table, ora_cols)

    if args.dry_run:
        print("-- CREATE TABLE")
        print(ddl + ";\n")
        if ann_sql:
            print("-- ANNOTATE TABLE")
            print(ann_sql + ";\n")
        print("-- INSERT (generated bind variables)")
        print(insert_sql + ";")
        print("\n[dry-run] Nothing written to the database.")
        return

    # 3. Create table and annotate ────────────────────────────────────────────
    print(f"Connecting to {DB_USER}@{DB_HOST}:{DB_PORT}/{DB_SERVICE} …")
    conn = oracledb.connect(
        user=DB_USER, password=DB_PASS,
        dsn=f"{DB_HOST}:{DB_PORT}/{DB_SERVICE}",
    )
    cur = conn.cursor()

    cur.execute(f"DROP TABLE IF EXISTS {args.table} PURGE")
    print(f"Creating table {args.table} …")
    cur.execute(ddl)

    if ann_sql:
        print("Annotating table with dataset card metadata …")
        cur.execute(ann_sql)

    # 4. Import rows ──────────────────────────────────────────────────────────
    print(f"Building batch ({num_rows} rows) …")
    batch = build_batch(ds, features)

    print("Inserting rows …")
    cur.executemany(insert_sql, batch)
    conn.commit()

    # 5. Verify ───────────────────────────────────────────────────────────────
    cur.execute(f"SELECT COUNT(1) FROM {args.table}")
    count = cur.fetchone()[0]
    print(f"\nDone — {count}/{num_rows} rows in {args.table}.")
    print("Column 'embedding' is NULL — run clip_demo_vectorize.sql to generate vectors.")

    cur.close()
    conn.close()


if __name__ == "__main__":
    main()
