SELECT count(*) AS total_rows,
       min(extensions.vector_dims(embedding)) AS min_dimensions,
       max(extensions.vector_dims(embedding)) AS max_dimensions
FROM public.qa_512;
