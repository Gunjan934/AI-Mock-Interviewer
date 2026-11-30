"""ML answer-quality evaluation (fresh TF-IDF + LinearSVC implementation).

This package contains a small, deliberately straightforward evaluator:

* :mod:`app.ml.dataset_loader` - load/validate the Mohler dataset and build
  question-group-disjoint train/validation/test splits.
* :mod:`app.ml.train` - offline training and evaluation of a single TF-IDF +
  LinearSVC pipeline, plus artifact generation.
* :mod:`app.ml.model_registry` / :mod:`app.ml.predictor` - runtime loading and
  inference for the saved pipeline.

It is separate from the deterministic ``baseline_v1`` evaluator and the NVIDIA
backed ``ai_v1`` evaluator. The previous implementations (including the ANN
experiment) live in ``archive/previous_evaluators/`` and are not imported here.
"""
