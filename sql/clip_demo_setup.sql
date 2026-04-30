-- ────────────────────────────────────────────────────────────────────────────
-- Oracle 26ai Vector Search Setup
-- Creates the demo_vec user and ONNX directory for CLIP model loading
-- Run as SYS against FREEPDB1
-- ────────────────────────────────────────────────────────────────────────────

DROP USER demo_vec CASCADE;

CREATE USER demo_vec IDENTIFIED BY demo_vec
  DEFAULT TABLESPACE USERS
  TEMPORARY TABLESPACE TEMP
  QUOTA UNLIMITED ON USERS;

GRANT CREATE SESSION,
      CREATE TABLE,
      CREATE SEQUENCE,
      CREATE VIEW,
      CREATE MINING MODEL
      TO demo_vec;

GRANT DB_DEVELOPER_ROLE TO demo_vec;

-- Create the ONNX_TMP directory object pointing to /tmp inside the container
-- This is the bridge between the filesystem and the Oracle engine for ONNX model loading
CREATE OR REPLACE DIRECTORY ONNX_TMP AS '/tmp';
GRANT READ, WRITE ON DIRECTORY ONNX_TMP TO demo_vec;

COMMIT;
