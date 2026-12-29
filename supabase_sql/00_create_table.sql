-- QA embeddings: BAAI/bge-small-zh-v1.5 (512 dimensions)
BEGIN;
SET LOCAL standard_conforming_strings = on;
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;

CREATE TABLE IF NOT EXISTS public.qa_512 (
    id integer PRIMARY KEY,
    question text NOT NULL,
    answer text NOT NULL,
    embedding extensions.vector(512) NOT NULL
);

ALTER TABLE public.qa_512 ENABLE ROW LEVEL SECURITY;

COMMIT;
