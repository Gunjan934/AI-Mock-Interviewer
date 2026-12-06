"""Train a simple ANN that predicts answer quality (TF-IDF -> Dense network).

Notebook-style script: run from the project folder with

    python scripts/train_ann_evaluator.py

It only trains and evaluates the model. It does NOT touch Flask, MySQL or the
existing sklearn evaluator. All artifacts go to ml_artifacts/ann_evaluator/.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # save plots to files instead of showing a window
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.ml.config import DEFAULT_DATASET_PATH  # noqa: E402
from app.ml.dataset_loader import load_and_prepare_dataset  # noqa: E402
from app.nlp import build_model_text  # noqa: E402

ARTIFACT_DIR = PROJECT_ROOT / "ml_artifacts" / "ann_evaluator"
RANDOM_STATE = 42

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)

# ---------------------------------------------------------------------------
# 1. LOAD DATASET (Pandas through the existing validated loader)
# ---------------------------------------------------------------------------
print("=" * 72)
print("STEP 1 — LOAD AND VALIDATE DATASET")
print("=" * 72)
df, dataset_stats = load_and_prepare_dataset(DEFAULT_DATASET_PATH)
print("rows:", len(df))
print("columns:", list(df.columns))
print("label counts:\n", df["label"].value_counts().to_string())
print("question groups:", df["question_group"].nunique())

# ---------------------------------------------------------------------------
# 2. ENCODE TARGET LABELS (LabelEncoder -> integers 0..num_classes-1)
# ---------------------------------------------------------------------------
print("\n" + "=" * 72)
print("STEP 2 — ENCODE LABELS")
print("=" * 72)
encoder = LabelEncoder()
y = encoder.fit_transform(df["label"])
class_names = list(encoder.classes_)
num_classes = len(class_names)
print("classes (encoder order):", class_names)
print("num_classes:", num_classes)

# ---------------------------------------------------------------------------
# 3. GROUP-AWARE SPLIT (same question never appears in two splits)
# ---------------------------------------------------------------------------
print("\n" + "=" * 72)
print("STEP 3 — GROUP-AWARE TRAIN / VALIDATION / TEST SPLIT")
print("=" * 72)
# StratifiedGroupKFold keeps groups intact while trying to keep class ratios.
splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
folds = list(splitter.split(df["text"], y, groups=df["question_group"]))

test_idx = folds[0][1]
val_idx = folds[1][1]
all_idx = np.arange(len(df))
train_idx = np.setdiff1d(all_idx, np.concatenate([test_idx, val_idx]))

# Fail loudly if any question group leaks between splits.
def groups_of(indices):
    return set(df["question_group"].iloc[indices])

assert groups_of(train_idx).isdisjoint(groups_of(test_idx))
assert groups_of(train_idx).isdisjoint(groups_of(val_idx))
assert groups_of(val_idx).isdisjoint(groups_of(test_idx))

train_df = df.iloc[train_idx].reset_index(drop=True)
val_df = df.iloc[val_idx].reset_index(drop=True)
test_df = df.iloc[test_idx].reset_index(drop=True)
y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

split_info = {
    "strategy": "StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)",
    "sizes": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
    "group_overlap": {
        "train_test": len(groups_of(train_idx) & groups_of(test_idx)),
        "train_val": len(groups_of(train_idx) & groups_of(val_idx)),
        "val_test": len(groups_of(val_idx) & groups_of(test_idx)),
    },
    "class_counts": {
        "train": {name: int((y_train == i).sum()) for i, name in enumerate(class_names)},
        "validation": {name: int((y_val == i).sum()) for i, name in enumerate(class_names)},
        "test": {name: int((y_test == i).sum()) for i, name in enumerate(class_names)},
    },
}
print(json.dumps(split_info, indent=2))

# ---------------------------------------------------------------------------
# 4. TF-IDF FEATURES — fit ONLY on the training split
# ---------------------------------------------------------------------------
print("\n" + "=" * 72)
print("STEP 4 — TF-IDF VECTORISATION (fit on training data only)")
print("=" * 72)
tfidf_config = {
    "max_features": 5000,     # ~1.3k training rows: keep vocabulary manageable
    "ngram_range": (1, 2),    # single words + two-word phrases
    "min_df": 2,              # ignore terms seen only once (noise)
    "max_df": 0.9,            # ignore terms in >90% of documents
    "sublinear_tf": True,     # dampen very frequent term counts
}
tfidf = TfidfVectorizer(**tfidf_config)
X_train = tfidf.fit_transform(train_df["text"]).toarray()
X_val = tfidf.transform(val_df["text"]).toarray()
X_test = tfidf.transform(test_df["text"]).toarray()
print("TF-IDF config:", tfidf_config)
print("X_train:", X_train.shape, "| X_val:", X_val.shape, "| X_test:", X_test.shape)

# ---------------------------------------------------------------------------
# 5. CLASS WEIGHTS — computed from TRAINING labels only
# ---------------------------------------------------------------------------
print("\n" + "=" * 72)
print("STEP 5 — CLASS WEIGHTS FOR IMBALANCE")
print("=" * 72)
weights = compute_class_weight(
    class_weight="balanced", classes=np.arange(num_classes), y=y_train
)
class_weight = {i: float(w) for i, w in enumerate(weights)}
print("class weights:", {class_names[i]: round(w, 2) for i, w in class_weight.items()})

# ---------------------------------------------------------------------------
# 6. BUILD THE ANN (simple Sequential model)
# ---------------------------------------------------------------------------
print("\n" + "=" * 72)
print("STEP 6 — BUILD ANN")
print("=" * 72)
# Input layer: one feature per TF-IDF term.
# Dense(128, relu): learns combinations of weighted terms; ReLU keeps gradients simple.
# Dropout(0.3): randomly drops 30% of units to reduce overfitting on ~2k rows.
# Dense(64, relu): smaller second layer compresses the signal.
# Dropout(0.2): lighter regularisation before the output.
# Dense(num_classes, softmax): one probability per quality label (sums to 1).
model = keras.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(num_classes, activation="softmax"),
])

# Sparse crossentropy matches integer labels; softmax gives class probabilities.
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

# ---------------------------------------------------------------------------
# 7. TRAIN WITH EARLY STOPPING
# ---------------------------------------------------------------------------
print("\n" + "=" * 72)
print("STEP 7 — TRAIN")
print("=" * 72)
early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True
)
history = model.fit(
    X_train,
    y_train,
    epochs=30,
    batch_size=32,
    validation_data=(X_val, y_val),
    class_weight=class_weight,
    callbacks=[early_stopping],
    verbose=1,
)
print("epochs actually run:", len(history.history["loss"]))
print("last epoch  train acc/loss:", round(history.history["accuracy"][-1], 4),
      round(history.history["loss"][-1], 4))
print("last epoch    val acc/loss:", round(history.history["val_accuracy"][-1], 4),
      round(history.history["val_loss"][-1], 4))

# Plot training history.
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].plot(history.history["accuracy"], label="Training accuracy")
axes[0].plot(history.history["val_accuracy"], label="Validation accuracy")
axes[0].set_title("Accuracy: training vs validation")
axes[0].set_xlabel("Epoch"); axes[0].legend()

axes[1].plot(history.history["loss"], label="Training loss")
axes[1].plot(history.history["val_loss"], label="Validation loss")
axes[1].set_title("Loss: training vs validation")
axes[1].set_xlabel("Epoch"); axes[1].legend()
fig.tight_layout()
history_plot = ARTIFACT_DIR / "training_history.png"
fig.savefig(history_plot, dpi=120); plt.close(fig)
print("saved plot:", history_plot)

# ---------------------------------------------------------------------------
# 8. EVALUATE ON UNSEEN TEST DATA
# ---------------------------------------------------------------------------
print("\n" + "=" * 72)
print("STEP 8 — EVALUATE ON TEST SET")
print("=" * 72)
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
y_prob = model.predict(X_test, verbose=0)
y_pred = y_prob.argmax(axis=1)

metrics = {
    "test_loss": float(test_loss),
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision_macro": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
    "recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
    "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
    "f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
    "classification_report": classification_report(
        y_test, y_pred, labels=list(range(num_classes)),
        target_names=class_names, zero_division=0, output_dict=True,
    ),
    "confusion_matrix": confusion_matrix(
        y_test, y_pred, labels=list(range(num_classes))
    ).tolist(),
    "predicted_class_distribution": {
        class_names[i]: int((y_pred == i).sum()) for i in range(num_classes)
    },
    "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
}
print("test loss / accuracy:", round(metrics["test_loss"], 4), round(metrics["accuracy"], 4))
print("macro F1 / weighted F1:", round(metrics["f1_macro"], 4), round(metrics["f1_weighted"], 4))
print("\nclassification report:")
print(classification_report(
    y_test, y_pred, labels=list(range(num_classes)),
    target_names=class_names, zero_division=0,
))
print("confusion matrix (rows=true, cols=predicted; order):", class_names)
for row in metrics["confusion_matrix"]:
    print("  ", row)
print("predicted class distribution:", metrics["predicted_class_distribution"])

# Confusion matrix heatmap with Seaborn.
plt.figure(figsize=(7, 6))
sns.heatmap(
    np.array(metrics["confusion_matrix"]), annot=True, fmt="d", cmap="Blues",
    xticklabels=class_names, yticklabels=class_names,
)
plt.title("ANN confusion matrix (test set)")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout()
cm_plot = ARTIFACT_DIR / "confusion_matrix.png"
plt.savefig(cm_plot, dpi=120); plt.close()
print("saved plot:", cm_plot)

# ---------------------------------------------------------------------------
# 9. PREDICT ON UNSEEN ANSWERS (same preprocessing + saved vectorizer)
# ---------------------------------------------------------------------------
print("\n" + "=" * 72)
print("STEP 9 — PREDICT ON UNSEEN ANSWERS")
print("=" * 72)
sample_question = "What is the difference between a list and a tuple in Python?"
sample_answers = [
    "Lists are mutable and can be changed after creation, while tuples are immutable "
    "and can be used as dictionary keys because they are hashable.",
    "I don't know.",
]
for answer in sample_answers:
    text = build_model_text(question=sample_question, student_answer=answer)
    vector = tfidf.transform([text]).toarray()
    probs = model.predict(vector, verbose=0)[0]
    idx = int(probs.argmax())
    print("\nanswer:", answer[:90])
    print("  predicted label:", class_names[idx])
    print("  confidence:", round(float(probs[idx]), 4))
    print("  probabilities:", {class_names[i]: round(float(probs[i]), 4) for i in range(num_classes)})

# ---------------------------------------------------------------------------
# 10. SAVE MODEL, VECTORIZER, ENCODER, METADATA AND METRICS
# ---------------------------------------------------------------------------
print("\n" + "=" * 72)
print("STEP 10 — SAVE ARTIFACTS")
print("=" * 72)
model.save(ARTIFACT_DIR / "answer_ann.keras")
joblib.dump(tfidf, ARTIFACT_DIR / "tfidf_vectorizer.joblib")
joblib.dump(encoder, ARTIFACT_DIR / "label_encoder.joblib")

metadata = {
    "model_name": "ann_answer_quality",
    "model_version": "ann_v1",
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "target_labels": class_names,
    "num_classes": num_classes,
    "input_dimension": int(X_train.shape[1]),
    "text_representation": "Question: <question>\\nAnswer: <answer> (app.nlp.build_model_text)",
    "tfidf_config": tfidf_config,
    "architecture": [
        "Input(features)", "Dense(128, relu)", "Dropout(0.3)",
        "Dense(64, relu)", "Dropout(0.2)", f"Dense({num_classes}, softmax)",
    ],
    "compile": {"optimizer": "adam", "loss": "sparse_categorical_crossentropy", "metrics": ["accuracy"]},
    "training": {
        "epochs_requested": 30,
        "epochs_run": len(history.history["loss"]),
        "batch_size": 32,
        "early_stopping": {"monitor": "val_loss", "patience": 5, "restore_best_weights": True},
        "class_weight": class_weight,
    },
    "dataset": dataset_stats,
    "split": split_info,
    "tensorflow_version": tf.__version__,
}
(ARTIFACT_DIR / "model_metadata.json").write_text(
    json.dumps(metadata, indent=2), encoding="utf-8"
)
(ARTIFACT_DIR / "metrics.json").write_text(
    json.dumps(metrics, indent=2), encoding="utf-8"
)
print("artifacts saved in:", ARTIFACT_DIR)
print("FILES:", [p.name for p in sorted(ARTIFACT_DIR.iterdir())])
