# Archived previous evaluator implementations

This directory preserves the **old** answer-evaluation implementations that were
removed from the active application when the fresh TF-IDF + LinearSVC evaluator
was introduced. They are kept **for reference only** and are intentionally not
imported by the running Flask application, the new training scripts, or the
active test suite.

## What is archived and why

| Archived path | What it was |
| --- | --- |
| `scripts/train_answer_evaluator.py` | Old trainer that compared Logistic Regression, Linear SVM and Random Forest and selected a "best" model. |
| `scripts/evaluate_answer_evaluator.py` | Old evaluator for the `answer_evaluator/best_model.joblib` artifact. |
| `scripts/train_ann_evaluator.py` | Old Keras/ANN evaluator training script (Stage 5). |
| `scripts/predict_ann_answer.py` | Old standalone ANN prediction script. |
| `ml_artifacts/answer_evaluator/` | Old trained model artifact, metadata and comparison report. |
| `ml_artifacts/ann_evaluator/` | Old ANN model, TF-IDF vectorizer, label encoder, metrics and plots. |
| `ml_artifacts/_train.log` | Old training log. |
| `app/ml/config.py`, `dataset_loader.py`, `train.py`, `evaluate.py`, `model_registry.py`, `predictor.py`, `__init__.py` | Old ML evaluator modules. Replaced by a clean reimplementation at the same import paths. |
| `tests/test_ml_training.py` | Original test for the old three-model comparison trainer (replaced in place by a test for the fresh LinearSVC trainer). |

## Problems with the old implementation

1. The old `split_dataset` heuristic (`n_groups >= len(df) * 0.05`) failed on the
   real Mohler dataset (81 groups vs. a required 109), so it silently fell back
   to a **row-level stratified split**. All 81 question groups then appeared in
   train, validation **and** test — severe question-level data leakage.
2. It trained and compared three model families, which made the "primary"
   classifier ambiguous and added complexity unrelated to the requested
   TF-IDF + LinearSVC design.
3. The ANN experiment was standalone but kept model artifacts in the active
   `ml_artifacts/` tree.

## Not archived (deliberately kept active)

- `app/nlp/preprocessing.py`, `app/nlp/similarity.py`, and
  `app/ml/preprocessing.py` (compatibility shim) — shared NLP helpers.
- `ml_data/mohler_asag_raw_open_ended.jsonl` — the genuine labelled dataset.
- `app/services/evaluation_service.py` — baseline/AI/RAG orchestration.
- The baseline evaluator, AI (NVIDIA) evaluator, RAG, Flask routes, models and
  all historical evaluation records in MySQL.

Do not use anything in this directory for new training or inference.
