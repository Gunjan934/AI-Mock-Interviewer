# `ml_data/` — Phase 4 Dataset Notes

This directory is used for **genuine, labelled** datasets for Phase 4 (ML-based answer evaluation).

## Default dataset used for experiments (when available)

- **Dataset:** Mohler ASAG (Hugging Face: `nkazi/MohlerASAG`, config `raw`, split `open_ended`)
- **Original work:** Mohler, Bunescu, Mihalcea (2011), *Learning to Grade Short Answer Questions using Semantic Similarity Measures and Dependency Graph Alignments*
- **Source:** https://huggingface.co/datasets/nkazi/MohlerASAG
- **License:** CC BY 4.0 (as published on the Hugging Face dataset card; verify before redistribution/use)
- **Expected local file (default):** `ml_data/mohler_asag_raw_open_ended.jsonl`
- **Records:** 2,273 open-ended student answers (each with question, instructor answer, student answer, and human scores)
- **Target used by this project:** `score_avg` (0–5) mapped to ordinal quality labels (see `docs/PHASE4_ML_EVALUATION.md` and `app/ml/config.py`). Original numeric scores are preserved.

## Data handling rules

- Do **not** commit private candidate answers, secrets, or unverified artifacts.
- Do **not** automatically treat production candidate answers as labelled training data.
- Do **not** fabricate labels or experimental results.
- Large/raw dataset files may be gitignored by project policy; document provenance and reproduction steps.

## Reproducing dataset download

If network access is available, the dataset can be obtained from the public Hugging Face source above (e.g. via the datasets server/parquet export) and saved as JSONL with one record per line containing at least: `id`, `question`, `instructor_answer`, `student_answer`, `score_grader_1`, `score_grader_2`, `score_avg`.

See `docs/PHASE4_ML_EVALUATION.md` for validation, preprocessing, splitting, and training commands.
