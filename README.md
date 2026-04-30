# Oracle 26ai Pre-built ONNX Models — CLIP Vector Search Series

Working code for the **Oracle 26ai Pre-built ONNX Models** blog series on [assoudi.blog](https://assoudi.blog). Each part in the series has its own SQL and Python files; they build on each other in sequence.

**Use case:** Insurance claims similarity search — matching car damage photographs and descriptions by visual and semantic similarity using Oracle's pre-built CLIP ONNX models.

---

## Series overview

| Part | Topic | Key Oracle feature | Status |
|---|---|---|---|
| **Part 1** | HuggingFace dataset import | `VECTOR` column, `BLOB`, Oracle annotations | This post |
| Part 2 | ONNX model load + image embeddings | `DBMS_VECTOR.LOAD_ONNX_MODEL`, `VECTOR_EMBEDDING()` | Coming soon |
| Part 3 | Gradio UI + multimodal search | `VECTOR_DISTANCE()`, cross-modal retrieval | Coming soon |

---

## Part 1 — Data Foundation

**Blog post:** [HuggingFace Datasets in Oracle 26ai: Jump-Starting CLIP Vector Search Experiments](https://assoudi.blog/posts/hf-clip-data-sourcing-oracle-26ai/)

### What Part 1 does

Imports `tahaman/DamageCarDataset` (150 car damage images + text descriptions) from HuggingFace into an Oracle 26ai table. The table schema is inferred automatically from the HuggingFace dataset features — no SQL DDL written by hand. The table is annotated with dataset card metadata from the HuggingFace Hub so the Oracle schema is self-documenting.

**End state after Part 1:** A 150-row Oracle table with `BLOB` (images), `VARCHAR2` (descriptions), and an empty `VECTOR` column ready for embedding generation in Part 2.

### Prerequisites

| Requirement | Details |
|---|---|
| Oracle 26ai Free | Running in Docker — see [lab setup guide](https://assoudi.blog/posts/building-local-oracle-database-26ai-free-lab/) |
| Python | 3.10+ |
| Dependencies | `pip install -r requirements.txt` |
| Oracle SYS password | `docker inspect oracle-26ai-free --format '{{range .Config.Env}}{{println .}}{{end}}' \| grep ORACLE_PWD` |

### Quick start

**Step 1 — Create the database user and ONNX directory:**

```bash
docker exec -i oracle-26ai-free \
  sqlplus sys/<YOUR_SYS_PASSWORD>@//localhost/FREEPDB1 as sysdba \
  < sql/clip_demo_setup.sql
```

Expected:
```
User created.
Grant succeeded.
Directory created.
Grant succeeded.
```

**Step 2 — Install Python dependencies:**

```bash
pip install -r requirements.txt
```

**Step 3 — Preview the inferred Oracle schema (dry run):**

```bash
python python/clip_demo_import_dataset.py --dry-run
```

Expected:
```
Inferred schema — damage_car_table
  Column                   HF Feature             Oracle Type
  ------------------------ ---------------------- ----------------------
  id                       (identity)             NUMBER PK
  image_id                 Value                  NUMBER
  label                    Value                  VARCHAR2(255)
  image                    Image                  BLOB
  description              Value                  VARCHAR2(4000)
  embedding                (generated)            VECTOR(*, FLOAT32)
```

**Step 4 — Import the dataset:**

```bash
python python/clip_demo_import_dataset.py
```

Expected:
```
Loading tahaman/DamageCarDataset ...
  Splits : ['train', 'test']
  Rows   : 150

Inferred schema — damage_car_table
  ...

Fetching dataset card metadata from Hub ...
  Found : hf_modalities, hf_formats, hf_size_category, hf_libraries, hf_license

Connecting to demo_vec@localhost:1521/FREEPDB1 ...
Creating table damage_car_table ...
Annotating table with dataset card metadata ...
Building batch (150 rows) ...
Inserting rows ...

Done — 150/150 rows in damage_car_table.
Column 'embedding' is NULL — run clip_demo_vectorize.sql to generate vectors.
```

**Step 5 — Verify:**

```sql
-- Connect as demo_vec
-- Check row count and embedding status
SELECT COUNT(1) AS total, COUNT(embedding) AS vectorized
FROM damage_car_table;
-- Expected: TOTAL=150, VECTORIZED=0 (embeddings generated in Part 2)

-- Check dataset metadata annotations
SELECT annotation_name, annotation_value
FROM user_annotations_usage
WHERE object_name = 'DAMAGE_CAR_TABLE'
ORDER BY annotation_name;
```

### Generic usage

The importer works with any HuggingFace dataset, not just DamageCarDataset:

```bash
# Any image/text dataset
python python/clip_demo_import_dataset.py \
    --dataset <hf-org>/<dataset-name> \
    --table <oracle-table-name> \
    --vector-dim 512

# Preview DDL without touching the database
python python/clip_demo_import_dataset.py \
    --dataset <hf-org>/<dataset-name> \
    --dry-run
```

---

## Files

### `sql/clip_demo_setup.sql` — Part 1
Creates the `demo_vec` schema user, grants required privileges including `CREATE MINING MODEL` (needed in Part 2), and creates the `ONNX_TMP` Oracle `DIRECTORY` object pointing to `/tmp` inside the container.

Run as: **SYS**

Key detail: `DIRECTORY` objects must be created as SYS. Running this as `demo_vec` fails silently and causes a misleading file-not-found error in Part 2 when `LOAD_ONNX_MODEL` tries to read the `.onnx` file.

---

### `python/clip_demo_import_dataset.py` — Part 1
Downloads a HuggingFace dataset and imports it into Oracle 26ai. Schema-aware: inspects `ds.features` at runtime to infer Oracle column types and generate `CREATE TABLE` DDL automatically. Annotates the Oracle table with dataset card metadata from the HuggingFace Hub.

Run as: any user with Python access

Key functions:
- `_analyze_string_cols()` — scans actual string values to pick `VARCHAR2(255)`, `VARCHAR2(4000)`, or `CLOB` per column rather than defaulting everything to `CLOB`
- `_fetch_hub_metadata()` — pulls modalities, formats, size category, libraries, and license from Hub tags
- `build_annotation_sql()` — generates `ALTER TABLE ... ANNOTATIONS (ADD ...)` DDL; note Oracle annotation names must be unquoted identifiers with the `ADD` keyword

---

### `sql/clip_demo_vectorize.sql` — Part 2 (coming soon)
Loads the Oracle pre-built CLIP ONNX image encoder (`CLIP_VIT_BASE_PATCH32_IMG`) via `DBMS_VECTOR.LOAD_ONNX_MODEL` and generates 512-dim embeddings for all rows in a single `UPDATE`. Included here for reference; covered in the Part 2 blog post.

Run as: **demo_vec**

---

## Troubleshooting

### `ORA-01017: invalid credential or not authorized`
Wrong SYS password. Retrieve it:
```bash
docker inspect oracle-26ai-free --format '{{range .Config.Env}}{{println .}}{{end}}' | grep ORACLE_PWD
```

### `ORA-11548: missing or invalid annotation name`
Oracle annotation names must be unquoted identifiers with the `ADD` keyword:
```sql
-- Correct
ALTER TABLE t ANNOTATIONS (ADD hf_dataset 'value');

-- Wrong — raises ORA-11548
ALTER TABLE t ANNOTATIONS (SET 'hf_dataset' 'value');
```

### `ModuleNotFoundError: No module named 'oracledb'`
Package installed in the wrong Python interpreter. Confirm:
```bash
python -m pip show oracledb
```
The `python` reported must be the same interpreter used to run the script. Reinstall with `python -m pip install -r requirements.txt`.

### HuggingFace symlink warning on Windows
This is a warning, not an error. To silence:
```bash
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
python python/clip_demo_import_dataset.py
```
Or enable Windows Developer Mode.

---

## References

- **Dataset:** [tahaman/DamageCarDataset](https://huggingface.co/datasets/tahaman/DamageCarDataset)
- **Oracle ML AI Models catalog:** [OCI Object Storage](https://adwc4pm.objectstorage.us-ashburn-1.oci.customer-oci.com/p/fU1V-voY2VBhhqMPjhCC57Up77ROK9u6GN_j3-uGi_EzIdHm9XDn-RfnZS5bV0cN/n/adwc4pm/b/OML-ai-models/o/Oracle%20Machine%20Learning%20AI%20models.htm)
- **Lab setup (series post #1):** [Building a Local Oracle 26ai Free Lab with Docker](https://assoudi.blog/posts/building-local-oracle-database-26ai-free-lab/)

---

## License

MIT
