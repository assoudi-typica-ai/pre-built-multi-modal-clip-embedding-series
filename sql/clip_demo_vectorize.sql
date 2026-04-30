-- ────────────────────────────────────────────────────────────────────────────
-- Oracle 26ai CLIP ONNX Vector Search: Table Creation, Model Loading, Vectorization
-- Run as demo_vec user against FREEPDB1
-- ────────────────────────────────────────────────────────────────────────────

-- ────────────────────────────────────────────────────────────────────────────
-- STEP 1: Create the damage_car_table schema
-- ────────────────────────────────────────────────────────────────────────────

-- Step 1.1: Create table with VECTOR(512, FLOAT32) column
DROP TABLE damage_car_table PURGE;

CREATE TABLE damage_car_table (
   id          NUMBER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
   image_id    NUMBER,
   label       VARCHAR2(100),
   image       BLOB,
   description CLOB,
   embedding   VECTOR(512, FLOAT32)
);

-- Step 1.3: Verify the table was created and data will be inserted
SELECT COUNT(1) AS current_row_count FROM damage_car_table;

-- Expected: 0 (no rows yet — Python script will insert 150 rows)

-- ────────────────────────────────────────────────────────────────────────────
-- STEP 2: Load the CLIP ONNX model into Oracle
-- ────────────────────────────────────────────────────────────────────────────

-- Step 2.1: Load the pre-built CLIP ONNX model
-- The model file must already be at /tmp/clip_vit_base_patch32_img.onnx
-- (copied via: docker cp clip_vit_base_patch32_img.onnx oracle-26ai-free:/tmp/)
BEGIN
   DBMS_VECTOR.LOAD_ONNX_MODEL(
      DIRECTORY  => 'ONNX_TMP',
      FILE_NAME  => 'clip_vit_base_patch32_img.onnx',
      MODEL_NAME => 'CLIP_VIT_BASE_PATCH32_IMG',
      METADATA   =>
                JSON(
                    '{
                        "function": "embedding",
                        "embeddingOutput": "embedding",
                        "input": {
                          "input": [
                            "DATA"
                          ]
                        }
                      }'
                    )
      );
END;
/

-- Step 2.2: Verify the model was imported and registered
SELECT model_name,
       algorithm,
       mining_function
  FROM user_mining_models
 WHERE model_name = 'CLIP_VIT_BASE_PATCH32_IMG';

-- Expected output:
-- MODEL_NAME                  ALGORITHM    MINING_FUNCTION
-- CLIP_VIT_BASE_PATCH32_IMG   ONNX         EMBEDDING

-- ────────────────────────────────────────────────────────────────────────────
-- STEP 3: Generate embeddings and query by similarity
-- ────────────────────────────────────────────────────────────────────────────

-- Step 3.1: Generate embeddings for all images using VECTOR_EMBEDDING()
-- This runs the CLIP model on every BLOB in the image column
-- and writes the resulting 512-dim FLOAT32 vectors to the embedding column
UPDATE damage_car_table
   SET
   embedding = VECTOR_EMBEDDING(CLIP_VIT_BASE_PATCH32_IMG
      USING image AS DATA
   );

COMMIT;

-- Step 3.2: Verify one embedding was generated
SELECT VECTOR_EMBEDDING(CLIP_VIT_BASE_PATCH32_IMG USING image AS DATA) AS embedding
FROM damage_car_table
WHERE ROWNUM = 1;

-- Expected: A 512-element vector of FLOAT32 values

-- Step 3.3: Query similar images using VECTOR_DISTANCE()
-- Find the three images most visually similar to row id=1
SELECT
    t1.label AS ref_img_label,
    t1.description AS ref_img_desc,
    t2.image_id AS sim_img_id,
    t2.label AS sim_img_label,
    t2.description AS sim_img_desc,
    ROUND(VECTOR_DISTANCE(t2.embedding, t1.embedding), 3) AS distance
FROM   damage_car_table t1
JOIN   damage_car_table t2
       ON t2.id <> t1.id
WHERE  t1.id = 1
ORDER  BY distance
FETCH FIRST 3 ROWS ONLY;

-- Expected: Three rows showing the most similar images by CLIP embedding distance
-- Change t1.id = 1 to any other row ID to get different results
