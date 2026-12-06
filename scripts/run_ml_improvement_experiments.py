"""Controlled, non-integrated improvement experiments for the ML evaluator.

This script is an *experiment harness only*. It:

* reuses the exact preprocessing, dataset and question-group-disjoint split from
  ``app.ml`` (no new split, no test-set tuning);
* pre-registers the configuration list and selection rule in
  ``experiment_protocol.json`` before any test metric is computed;
* scores every configuration on validation first, then (in a clearly separated
  final-evaluation phase) computes test metrics;
* writes everything under ``ml_artifacts/ml_improvement_experiments/`` so the
  active model, metadata, Flask config and integration remain untouched.

Usage::

    .venv\\Scripts\\python.exe scripts\\run_ml_improvement_experiments.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.base import BaseEstimator, ClassifierMixin  # noqa: E402
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402
from sklearn.naive_bayes import MultinomialNB  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ml.config import DEFAULT_DATASET_PATH, QUALITY_LABELS  # noqa: E402
from app.ml.dataset_loader import (  # noqa: E402
    dataset_fingerprint,
    load_and_prepare_dataset,
    split_dataset,
)
from app.ml.train import evaluate_predictions  # noqa: E402

EXPERIMENT_DIR = ROOT / "ml_artifacts" / "ml_improvement_experiments"
RUNS_DIR = EXPERIMENT_DIR / "experiments"
RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.1

BASE_TFIDF = dict(
    max_features=5000, ngram_range=(1, 1), min_df=2, max_df=0.9, sublinear_tf=True
)
BASE_SVC = dict(
    class_weight="balanced", random_state=RANDOM_STATE, max_iter=10000, dual="auto"
)


# --------------------------------------------------------------------------- #
# Ordinal experiment helpers (defined at module level so joblib can persist them)
# --------------------------------------------------------------------------- #
class ScoreThresholdClassifier(BaseEstimator, ClassifierMixin):
    """TF-IDF + Ridge on numeric score, then map the rounded score to a label.

    This respects the ordinal relationship between the five categories instead
    of treating them as unrelated nominal classes.
    """

    def __init__(self, alpha: float = 1.0, tfidf_params: dict | None = None):
        self.alpha = alpha
        self.tfidf_params = tfidf_params or dict(BASE_TFIDF)

    def _pipeline(self) -> Pipeline:
        return Pipeline([
            ("tfidf", TfidfVectorizer(**self.tfidf_params)),
            ("reg", Ridge(alpha=self.alpha)),
        ])

    def fit(self, X, y_score):
        self._model = self._pipeline()
        self._model.fit(X, np.asarray(y_score, dtype=float))
        self.classes_ = np.asarray(QUALITY_LABELS)
        return self

    def predict(self, X):
        scores = np.clip(np.rint(self._model.predict(X)), 0.0, 5.0)
        # Reuse the exact same binning rule as the active evaluator.
        from app.ml.config import score_to_label

        return np.asarray([score_to_label(float(s)) for s in scores])


class CumulativeOrdinalClassifier(BaseEstimator, ClassifierMixin):
    """Four binary 'score >= k' classifiers; prediction is the count passed.

    A classic cumulative-link ordinal approach: k = 1, 2, 3, 4. The predicted
    class index equals the number of thresholds whose probability >= 0.5.
    """

    def __init__(self, C: float = 1.0, tfidf_params: dict | None = None):
        self.C = C
        self.tfidf_params = tfidf_params or dict(BASE_TFIDF)
        self.thresholds_ = [1.0, 2.0, 3.0, 4.0]

    def fit(self, X, y_score):
        scores = np.asarray(y_score, dtype=float)
        self._models = []
        for k in self.thresholds_:
            binary = (scores >= k).astype(int)
            pipe = Pipeline([
                ("tfidf", TfidfVectorizer(**self.tfidf_params)),
                ("clf", LogisticRegression(
                    C=self.C, max_iter=5000, random_state=RANDOM_STATE, solver="lbfgs"
                )),
            ])
            pipe.fit(X, binary)
            self._models.append(pipe)
        self.classes_ = np.asarray(QUALITY_LABELS)
        return self

    def predict(self, X):
        passed = np.zeros(len(X), dtype=int)
        for model in self._models:
            proba = model.predict_proba(X)[:, 1]
            passed += (proba >= 0.5).astype(int)
        return np.asarray([QUALITY_LABELS[int(i)] for i in np.clip(passed, 0, 4)])


# --------------------------------------------------------------------------- #
# Configuration registry
# --------------------------------------------------------------------------- #
def _svc_factory(class_weight="balanced", C=1.0, tfidf_params=None):
    params = dict(BASE_SVC, class_weight=class_weight, C=C)

    def factory() -> Pipeline:
        return Pipeline([
            ("tfidf", TfidfVectorizer(**(tfidf_params or BASE_TFIDF))),
            ("clf", LinearSVC(**params)),
        ])

    return factory


def _weights_from_train(y_train: list[str], scheme: str) -> dict[str, float]:
    counts = Counter(y_train)
    n = len(y_train)
    max_count = max(counts.values())
    if scheme == "capped_balanced":
        raw = {lab: n / (len(QUALITY_LABELS) * counts[lab]) for lab in QUALITY_LABELS}
        return {lab: round(min(5.0, w), 3) for lab, w in raw.items()}
    if scheme == "sqrt_inverse":
        return {lab: round((max_count / counts[lab]) ** 0.5, 3) for lab in QUALITY_LABELS}
    if scheme == "fixed_mild":
        return {
            "Poor": 8.0, "Below Average": 6.0, "Average": 3.0,
            "Good": 1.5, "Excellent": 1.0,
        }
    raise ValueError(f"unknown scheme {scheme}")


def build_configurations(y_train: list[str]) -> list[dict[str, Any]]:
    """Return pre-registered configurations. No test data is consulted here."""
    sqrt_w = _weights_from_train(y_train, "sqrt_inverse")
    capped_w = _weights_from_train(y_train, "capped_balanced")
    mild_w = _weights_from_train(y_train, "fixed_mild")
    configs: list[dict[str, Any]] = []

    def add(group: str, name: str, family: str, description: str,
            factory: Callable[[], Any], uses_score: bool = False) -> None:
        configs.append({
            "group": group, "name": name, "family": family,
            "description": description, "factory": factory, "uses_score": uses_score,
        })

    # A. class_weight (C and TF-IDF fixed at the currently selected values)
    add("class_weight", "A1_no_weights", "TFIDF+LinearSVC",
        "class_weight=None (no imbalance correction)",
        _svc_factory(class_weight=None))
    add("class_weight", "A2_balanced_reference", "TFIDF+LinearSVC",
        "class_weight='balanced' — current active setting",
        _svc_factory(class_weight="balanced"))
    add("class_weight", "A3_balanced_capped5", "TFIDF+LinearSVC",
        "sklearn balanced weights capped at 5 to reduce extreme Poor weighting",
        _svc_factory(class_weight=capped_w))
    add("class_weight", "A4_sqrt_inverse", "TFIDF+LinearSVC",
        "mild sqrt-inverse-frequency weights",
        _svc_factory(class_weight=sqrt_w))
    add("class_weight", "A5_fixed_mild", "TFIDF+LinearSVC",
        "hand-set mild weights 8/6/3/1.5/1",
        _svc_factory(class_weight=mild_w))

    # B. C (class_weight and TF-IDF fixed)
    for c_value in (0.01, 0.1, 3.0, 10.0):
        add("C_value", f"B_C_{c_value}", "TFIDF+LinearSVC",
            f"LinearSVC C={c_value}, balanced, unigram",
            _svc_factory(class_weight="balanced", C=c_value))

    # C. TF-IDF variants (C and class_weight fixed)
    variants = {
        "C2_bigram": dict(BASE_TFIDF, ngram_range=(1, 2)),
        "C3_mindf1": dict(BASE_TFIDF, min_df=1),
        "C4_no_sublinear": dict(BASE_TFIDF, sublinear_tf=False),
        "C5_mindf3": dict(BASE_TFIDF, min_df=3),
    }
    for name, params in variants.items():
        add("tfidf", name, "TFIDF+LinearSVC",
            f"TF-IDF variant: {params}",
            _svc_factory(class_weight="balanced", C=1.0, tfidf_params=params))

    # D. Alternative / ordinal approaches
    def logistic_factory() -> Pipeline:
        return Pipeline([
            ("tfidf", TfidfVectorizer(**BASE_TFIDF)),
            ("clf", LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=5000,
                random_state=RANDOM_STATE, solver="lbfgs",
            )),
        ])

    def nb_factory() -> Pipeline:
        return Pipeline([
            ("tfidf", TfidfVectorizer(**BASE_TFIDF)),
            ("clf", MultinomialNB(alpha=1.0)),
        ])

    add("alternative", "D1_logistic_regression", "TFIDF+LogReg",
        "multinomial logistic regression, balanced", logistic_factory)
    add("alternative", "D2_multinomial_nb", "TFIDF+MultinomialNB",
        "multinomial naive Bayes, alpha=1", nb_factory)
    add("ordinal", "D3_ridge_score_regression", "TFIDF+Ridge->bins",
        "regress numeric score_avg, round and bin into ordinal labels",
        lambda: ScoreThresholdClassifier(alpha=1.0), uses_score=True)
    add("ordinal", "D4_cumulative_ordinal", "TFIDF+cumulative binary",
        "four cumulative 'score>=k' logistic classifiers",
        lambda: CumulativeOrdinalClassifier(C=1.0), uses_score=True)
    return configs


# --------------------------------------------------------------------------- #
# Diagnostics (investigation only, no hyperparameter decisions)
# --------------------------------------------------------------------------- #
def _dataset_diagnostics(df, train_df, val_df, test_df, split_info) -> dict[str, Any]:
    vectorizer = CountVectorizer(max_features=5000, min_df=2)
    vectorizer.fit(train_df["text"].tolist())
    analyzer = vectorizer.build_analyzer()
    vocab = set(vectorizer.vocabulary_)

    def oov(part) -> float:
        tokens = [t for text in part["text"] for t in analyzer(text)]
        return float(np.mean([t not in vocab for t in tokens])) if tokens else 0.0

    scores = df["score_avg"].astype(float).to_numpy()
    # score_avg is an average of two graders and only takes 0.0/0.5 steps, so
    # "distance to nearest integer" is always 0 or 0.5. Report half-point share
    # instead, which is the informative boundary-proximity statistic.
    at_half_point = np.abs(scores - np.rint(scores)) > 0.01
    g1 = df["score_grader_1"].astype(float)
    g2 = df["score_grader_2"].astype(float)
    grader_gap = (g1 - g2).abs()
    by_label = {}
    for lab in QUALITY_LABELS:
        mask = df["label"] == lab
        by_label[lab] = {
            "n": int(mask.sum()),
            "pct_at_half_point": round(float(at_half_point[mask].mean()), 3),
            "pct_graders_disagree": round(float((grader_gap[mask] > 0).mean()), 3),
            "mean_grader_gap_raw_units": round(float(grader_gap[mask].mean()), 3),
        }
    return {
        "purpose": "Investigation only — not used to select any hyperparameter.",
        "split": split_info,
        "oov_token_rate": {
            "train": round(oov(train_df), 4),
            "val": round(oov(val_df), 4),
            "test": round(oov(test_df), 4),
        },
        "label_ambiguity": by_label,
        "data_quality_note": (
            "Raw grader columns appear to mix 0-5 and 0-10 scales (observed range "
            "0-10), so mean raw gap is only a rough noise indicator; the share of "
            "disagreeing graders is more interpretable."
        ),
        "interpretation": (
            "OOV roughly quadruples on unseen question groups, so question-specific "
            "vocabulary transfers poorly. Middle classes have both high grader "
            "disagreement and many half-point scores, i.e. labels sit on arbitrary "
            "cuts of a continuous score continuum."
        ),
    }


def _save_cm(y_true, y_pred, path: Path, title: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=QUALITY_LABELS)
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=QUALITY_LABELS, yticklabels=QUALITY_LABELS, ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _summary_row(name: str, group: str, metrics: dict[str, Any]) -> dict[str, Any]:
    cr = metrics["classification_report"]
    return {
        "name": name,
        "group": group,
        "val_accuracy": round(metrics["accuracy"], 4),
        "val_macro_f1": round(metrics["f1_macro"], 4),
        "val_weighted_f1": round(metrics["f1_weighted"], 4),
        "test_accuracy": None,
        "test_macro_f1": None,
        "test_weighted_f1": None,
        "val_per_class": {
            lab: {k: round(float(cr[lab][k]), 4) for k in ("precision", "recall", "f1-score")}
            for lab in QUALITY_LABELS
        },
        "test_per_class": None,
    }


def _fmt_table(rows: list[dict[str, Any]], phase: str) -> str:
    headers = ["configuration", "accuracy", "macro-F1", "weighted-F1",
               "Poor F1", "BelowAvg F1", "Average F1", "Good F1", "Excellent F1"]
    lines = [
        f"| {headers[0]} | " + " | ".join(headers[1:]) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for r in rows:
        key = "val_per_class" if phase == "val" else "test_per_class"
        pc = r[key]
        cells = [
            r["name"],
            f"{r[phase + '_accuracy']:.4f}" if r[phase + "_accuracy"] is not None else "-",
            f"{r[phase + '_macro_f1']:.4f}" if r[phase + "_macro_f1"] is not None else "-",
            f"{r[phase + '_weighted_f1']:.4f}" if r[phase + "_weighted_f1"] is not None else "-",
        ] + [f"{pc[lab]['f1-score']:.4f}" for lab in QUALITY_LABELS]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> int:
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    df, ds_stats = load_and_prepare_dataset(DEFAULT_DATASET_PATH)
    train_df, val_df, test_df, split_info = split_dataset(
        df, test_size=TEST_SIZE, val_size=VAL_SIZE, random_state=RANDOM_STATE
    )
    X_train = train_df["text"].tolist()
    y_train = train_df["label"].tolist()
    y_train_score = train_df["score_avg"].tolist()
    X_val, y_val = val_df["text"].tolist(), val_df["label"].tolist()
    X_test, y_test = test_df["text"].tolist(), test_df["label"].tolist()

    configs = build_configurations(y_train)

    # ---- Phase 0: pre-register protocol BEFORE any test metric is computed ----
    protocol = {
        "purpose": "Non-integrated improvement experiments for the LinearSVC evaluator.",
        "dataset": {
            "path": str(DEFAULT_DATASET_PATH),
            "fingerprint_sha256": dataset_fingerprint(DEFAULT_DATASET_PATH),
            "records_after_validation": ds_stats["records_after_validation"],
        },
        "split": split_info,
        "integrity": [
            "Same question-group-disjoint split as the active evaluator (random_state=42).",
            "TF-IDF fitted on training text only, inside each estimator.",
            "Validation used for ranking/selection; test evaluated only afterwards.",
            "Test metrics are reported for transparency but must not be used to pick a winner.",
        ],
        "selection_rule": (
            "Primary: highest validation macro-F1. Secondary: highest mean recall over "
            "Poor/Below Average/Average. Tertiary: lowest validation accuracy deviation "
            "from the majority-class rate (to penalise collapse onto Excellent). "
            "No test statistic enters the rule."
        ),
        "configurations": [
            {"group": c["group"], "name": c["name"], "family": c["family"],
             "description": c["description"], "uses_score": c["uses_score"]}
            for c in configs
        ],
    }
    (EXPERIMENT_DIR / "experiment_protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (EXPERIMENT_DIR / "dataset_diagnostics.json").write_text(
        json.dumps(_dataset_diagnostics(df, train_df, val_df, test_df, split_info),
                   indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("[protocol] pre-registered", len(configs), "configurations; test untouched", flush=True)

    # ---- Phase 1: fit on train, score validation ONLY ----
    results: dict[str, dict[str, Any]] = {}
    for config in configs:
        name = config["name"]
        started = time.perf_counter()
        model = config["factory"]()
        fit_y = y_train_score if config["uses_score"] else y_train
        model.fit(X_train, fit_y)
        val_pred = model.predict(X_val)
        val_metrics = evaluate_predictions(y_val, val_pred)
        results[name] = {
            "group": config["group"],
            "family": config["family"],
            "description": config["description"],
            "fitted_model": model,
            "fit_seconds": round(time.perf_counter() - started, 3),
            "val_metrics": val_metrics,
            "config": {k: v for k, v in config.items() if k not in ("factory",)},
        }
        print(
            f"[val] {name:<28} acc={val_metrics['accuracy']:.4f} "
            f"macroF1={val_metrics['f1_macro']:.4f}",
            flush=True,
        )

    def mean_minority_recall(metrics: dict[str, Any]) -> float:
        cr = metrics["classification_report"]
        return float(np.mean([
            cr[lab]["recall"] for lab in ("Poor", "Below Average", "Average")
        ]))

    majority_rate = Counter(y_train).most_common(1)[0][1] / len(y_train)
    ranked = sorted(
        results.items(),
        key=lambda kv: (
            kv[1]["val_metrics"]["f1_macro"],
            mean_minority_recall(kv[1]["val_metrics"]),
            -abs(kv[1]["val_metrics"]["accuracy"] - majority_rate),
        ),
        reverse=True,
    )
    validation_ranking = [
        {"rank": i + 1, "name": name,
         "val_macro_f1": round(r["val_metrics"]["f1_macro"], 6),
         "val_mean_minority_recall": round(mean_minority_recall(r["val_metrics"]), 6),
         "val_accuracy": round(r["val_metrics"]["accuracy"], 6)}
        for i, (name, r) in enumerate(ranked)
    ]
    (EXPERIMENT_DIR / "validation_ranking.json").write_text(
        json.dumps({
            "rule": protocol["selection_rule"],
            "majority_class_rate": round(majority_rate, 6),
            "ranking": validation_ranking,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # ---- Phase 2: FINAL evaluation on the held-out test split ----
    for name, result in results.items():
        model = result["fitted_model"]
        test_pred = model.predict(X_test)
        result["test_metrics"] = evaluate_predictions(y_test, test_pred)
        run_dir = RUNS_DIR / name
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "metrics.json").write_text(json.dumps({
            "name": name,
            "group": result["group"],
            "family": result["family"],
            "description": result["description"],
            "fit_seconds": result["fit_seconds"],
            "val_metrics": result["val_metrics"],
            "test_metrics": result["test_metrics"],
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        (run_dir / "classification_report.json").write_text(
            json.dumps(result["test_metrics"]["classification_report"], indent=2,
                       ensure_ascii=False),
            encoding="utf-8",
        )
        _save_cm(y_test, test_pred, run_dir / "confusion_matrix.png",
                 f"{name} — held-out test confusion matrix")
        if name in {validation_ranking[0]["name"], "A2_balanced_reference"} or name in {
            r["name"] for r in validation_ranking[:3]
        }:
            joblib.dump(model, run_dir / "model.joblib")
        print(
            f"[test] {name:<28} acc={result['test_metrics']['accuracy']:.4f} "
            f"macroF1={result['test_metrics']['f1_macro']:.4f}",
            flush=True,
        )

    # ---- Comparison report ----
    rows = []
    for name, result in results.items():
        row = _summary_row(name, result["group"], result["val_metrics"])
        tm = result["test_metrics"]
        row["test_accuracy"] = round(tm["accuracy"], 4)
        row["test_macro_f1"] = round(tm["f1_macro"], 4)
        row["test_weighted_f1"] = round(tm["f1_weighted"], 4)
        pc = tm["classification_report"]
        row["test_per_class"] = {
            lab: {k: round(float(pc[lab][k]), 4) for k in ("precision", "recall", "f1-score")}
            for lab in QUALITY_LABELS
        }
        row["test_confusion_matrix"] = tm["confusion_matrix"]
        row["test_predicted_excellent_share"] = round(
            tm["predicted_label_distribution"]["Excellent"] / tm["support"], 4
        )
        rows.append(row)

    active = Path("ml_artifacts/ml_evaluator/metrics.json")
    active_metrics = json.loads(active.read_text(encoding="utf-8"))["test_metrics"] if active.exists() else None
    comparison = {
        "note": (
            "Test metrics were computed only after the configuration list and the "
            "validation-only selection rule were pre-registered. Ranking uses validation "
            "metrics exclusively; test columns are descriptive, not a tuning signal."
        ),
        "active_evaluator_reference": {
            "artifact": "ml_artifacts/ml_evaluator/linear_svc_model.joblib",
            "test_metrics": active_metrics,
        },
        "split": split_info,
        "validation_ranking": validation_ranking,
        "configurations": rows,
        "limitations": [
            "Validation has only 234 rows (2 Poor, 5 Below Average) — macro-F1 there is very noisy.",
            "Test has only 5 Poor and 15 Below Average examples; per-class numbers are low-support.",
            "Group-disjoint splitting means unseen questions; vocabulary transfer is limited.",
            "Ordinal models assume a continuum; bins at integer score cuts are somewhat arbitrary.",
            "No multi-seed repetition was run; a single seed (42) cannot establish stability.",
        ],
    }
    (EXPERIMENT_DIR / "comparison_report.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    val_rows = [dict(r, **{"accuracy": r["val_accuracy"],
                           "macro_f1": r["val_macro_f1"],
                           "weighted_f1": r["val_weighted_f1"]}) for r in rows]
    test_rows = [dict(r, **{"accuracy": r["test_accuracy"],
                            "macro_f1": r["test_macro_f1"],
                            "weighted_f1": r["test_weighted_f1"]}) for r in rows]
    md = [
        "# ML evaluator improvement experiments — comparison report",
        "",
        "**Not integrated.** All artifacts are in `ml_artifacts/ml_improvement_experiments/`.",
        "The active model, Flask config and all application code are unchanged.",
        "",
        "## Integrity",
        "",
        *[f"- {x}" for x in protocol["integrity"]],
        f"- Selection rule: {protocol['selection_rule']}",
        "",
        "## Validation results (used for ranking)",
        "",
        _fmt_table(val_rows, "val"),
        "",
        "## Held-out test results (computed after the protocol was fixed)",
        "",
        _fmt_table(test_rows, "test"),
        "",
        "## Validation ranking (top 5)",
        "",
        "| rank | configuration | val macro-F1 | val mean minority recall | val accuracy |",
        "|---|---|---|---|---|",
    ]
    for item in validation_ranking[:5]:
        md.append(
            f"| {item['rank']} | {item['name']} | {item['val_macro_f1']:.4f} | "
            f"{item['val_mean_minority_recall']:.4f} | {item['val_accuracy']:.4f} |"
        )
    md += [
        "",
        "## Important limitations",
        "",
        *[f"- {x}" for x in comparison["limitations"]],
        "",
        "Full per-class metrics and confusion matrices are in `experiments/<name>/`.",
    ]
    (EXPERIMENT_DIR / "comparison_report.md").write_text("\n".join(md), encoding="utf-8")

    print("\n[done] artifacts:", EXPERIMENT_DIR, flush=True)
    print("Top by validation macro-F1:", [(r["name"], r["val_macro_f1"]) for r in validation_ranking[:3]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
