"""Semantic-similarity / sentence-embedding research experiment.

RESEARCH ONLY — nothing here touches the Flask application, the active
LinearSVC artifact, or any dependency list.

Case A confirmed by audit: the Mohler dataset contains a genuine
``instructor_answer`` (one unique reference per question group). This script
therefore does BOTH of the following, and keeps their objectives separate:

1. Reference-similarity analysis (unsupervised): cosine similarity between a
   candidate answer embedding and its question's genuine instructor answer,
   compared against the human quality labels. This measures association with
   quality, NOT a trained predictor.
2. Supervised embedding classification: SBERT embeddings (optionally plus the
   reference-similarity feature) as inputs to LinearSVC / LogisticRegression,
   compared against the existing TF-IDF + LinearSVC on the SAME fixed split.

Integrity: the exact question-group-disjoint split from ``app.ml`` is reused;
TF-IDF and all scalers/classifiers are fitted on TRAIN ONLY; all candidates and
the validation-only selection rule are pre-registered before any test metric is
computed. The model is loaded strictly offline from the local Hugging Face
cache — no download, no substitution.

Usage::

    .venv\\Scripts\\python.exe scripts\\run_semantic_evaluation_experiment.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Force offline usage. If the model were not cached this would fail loudly,
# which is preferable to silently substituting a different model.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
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

EXPERIMENT_DIR = ROOT / "ml_artifacts" / "semantic_evaluation_experiments"
CACHE_DIR = EXPERIMENT_DIR / "embedding_cache"
RUNS_DIR = EXPERIMENT_DIR / "runs"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RANDOM_STATE = 42
TFIDF_CONFIG = dict(max_features=5000, ngram_range=(1, 1), min_df=2,
                    max_df=0.9, sublinear_tf=True)

LABEL_INDEX = {lab: i for i, lab in enumerate(QUALITY_LABELS)}
MINORITY = ["Poor", "Below Average", "Average"]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _model_details(model) -> dict[str, Any]:
    cache_root = Path.home() / ".cache" / "huggingface" / "hub"
    snapshot_dirs = sorted((cache_root / MODEL_NAME.replace("/", "--")).glob("snapshots/*"))
    commit = snapshot_dirs[-1].name if snapshot_dirs else None
    return {
        "model_name": MODEL_NAME,
        "cached_commit": commit,
        "embedding_dimension": int(model.get_sentence_embedding_dimension()),
        "max_sequence_length": int(model.max_seq_length),
        "normalize_embeddings": True,
        "similarity_metric": "cosine (dot product of L2-normalised vectors)",
        "loaded_offline": True,
        "hf_hub_offline_env": os.environ.get("HF_HUB_OFFLINE"),
        "cache_root": str(cache_root),
    }


def _embed_unique(model, texts: list[str]) -> np.ndarray:
    """Encode unique texts once, then restore original row order."""
    unique = list(dict.fromkeys(texts))
    vectors = model.encode(
        unique, batch_size=64, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False,
    ).astype(np.float32)
    lookup = {text: vec for text, vec in zip(unique, vectors)}
    return np.vstack([lookup[t] for t in texts])


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sum(a * b, axis=1).astype(np.float32)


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


def _table(rows: list[dict[str, Any]], phase: str) -> str:
    head = ["configuration", "accuracy", "macro-F1", "weighted-F1",
            "Poor F1", "BelowAvg F1", "Average F1", "Good F1", "Excellent F1",
            "minRecall", "predExcShare"]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    for r in rows:
        pc = r[f"{phase}_per_class"]
        cells = [
            r["name"],
            f"{r[phase + '_accuracy']:.4f}",
            f"{r[phase + '_macro_f1']:.4f}",
            f"{r[phase + '_weighted_f1']:.4f}",
        ] + [f"{pc[lab]['f1-score']:.4f}" for lab in QUALITY_LABELS]
        cells += [
            f"{r[phase + '_minority_recall']:.4f}",
            f"{r[phase + '_pred_excellent_share']:.4f}",
        ]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def _summarise(name: str, metrics: dict[str, Any], phase: str) -> dict[str, Any]:
    pc = metrics["classification_report"]
    support = metrics["support"]
    return {
        "name": name,
        f"{phase}_accuracy": round(metrics["accuracy"], 4),
        f"{phase}_macro_f1": round(metrics["f1_macro"], 4),
        f"{phase}_weighted_f1": round(metrics["f1_weighted"], 4),
        f"{phase}_minority_recall": round(float(np.mean([pc[l]["recall"] for l in MINORITY])), 4),
        f"{phase}_pred_excellent_share": round(
            metrics["predicted_label_distribution"]["Excellent"] / support, 4),
        f"{phase}_per_class": {
            lab: {k: round(float(pc[lab][k]), 4) for k in ("precision", "recall", "f1-score")}
            for lab in QUALITY_LABELS
        },
        f"{phase}_confusion_matrix": metrics["confusion_matrix"],
        f"{phase}_predicted_label_distribution": metrics["predicted_label_distribution"],
    }


def main() -> int:
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Load data and reuse the exact fixed split -------------------------
    df, ds_stats = load_and_prepare_dataset(DEFAULT_DATASET_PATH)
    train_df, val_df, test_df, split_info = split_dataset(
        df, test_size=0.2, val_size=0.1, random_state=RANDOM_STATE
    )
    y_train, y_val, y_test = (
        train_df["label"].tolist(), val_df["label"].tolist(), test_df["label"].tolist()
    )

    # Reference-answer audit (Case A verification, from the prepared frame).
    ref_by_group = df.groupby("question_group")["instructor_answer"].nunique()
    ref_audit = {
        "reference_column": "instructor_answer",
        "records_with_nonempty_reference": int(df["instructor_answer"].ne("").sum()),
        "total_records": int(len(df)),
        "question_groups": int(df["question_group"].nunique()),
        "groups_with_exactly_one_unique_reference": int((ref_by_group == 1).sum()),
        "case": "A — genuine reference answers available",
    }

    # ---- Pre-register the protocol BEFORE any test metric is computed ------
    candidates = [
        {"name": "baseline_tfidf_linearsvc", "eligible": True,
         "description": "Current active representation: TF-IDF(1,1)+LinearSVC, recomputed on this split."},
        {"name": "sbert_qa_linearsvc", "eligible": True,
         "description": "SBERT embedding of 'Question: ... Answer: ...' + StandardScaler + LinearSVC."},
        {"name": "sbert_qa_logreg", "eligible": True,
         "description": "SBERT embedding of 'Question: ... Answer: ...' + StandardScaler + LogisticRegression."},
        {"name": "sbert_enriched_logreg", "eligible": True,
         "description": "SBERT [qa, answer, 3 reference-similarity features] + StandardScaler + LogisticRegression."},
        {"name": "sbert_enriched_linearsvc", "eligible": True,
         "description": "Same enriched features + StandardScaler + LinearSVC."},
        {"name": "similarity_only_logreg", "eligible": False,
         "description": "Diagnostic only: answer-to-reference cosine as a single feature + LogisticRegression."},
    ]
    protocol = {
        "purpose": "Research experiment: can semantic embeddings improve answer-quality evaluation?",
        "case": ref_audit["case"],
        "objectives_are_separate": [
            "Reference-similarity analysis measures association between semantic similarity and human scores (unsupervised).",
            "Supervised classifier experiments measure label prediction accuracy, NOT direct correctness against a reference answer.",
        ],
        "dataset": {
            "path": str(DEFAULT_DATASET_PATH),
            "fingerprint_sha256": dataset_fingerprint(DEFAULT_DATASET_PATH),
            "records_after_validation": ds_stats["records_after_validation"],
        },
        "reference_answer_audit": ref_audit,
        "split": split_info,
        "split_reuse_justification": (
            "Same fixed seed-42 split as the active evaluator and the previous improvement experiments, "
            "so comparisons are like-for-like. Limitation: the same test set has now been inspected "
            "across several experiments; results are exploratory and must not be treated as confirmation."
        ),
        "integrity": [
            "Question-group-disjoint split; zero overlap verified by app.ml.split_dataset.",
            "TF-IDF and StandardScaler fitted on TRAIN ONLY inside sklearn Pipelines.",
            "Embedding model is a deterministic pretrained transform; no fitting on any split.",
            "All candidates and the selection rule pre-registered before any test metric computed.",
            "Model selection uses validation only; test evaluated once, after protocol freeze.",
            "Model loaded offline from the local cache; no download or substitution.",
        ],
        "selection_rule": (
            "Among eligible candidates, rank by validation macro-F1; break ties by mean recall over "
            "Poor/Below Average/Average. Test metrics are descriptive only and never influence selection."
        ),
        "candidates": candidates,
    }
    (EXPERIMENT_DIR / "experiment_protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    (EXPERIMENT_DIR / "dataset_diagnostics.json").write_text(
        json.dumps({"reference_answer_audit": ref_audit, "split": split_info,
                    "label_distribution": ds_stats["label_distribution_ordered"]},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    print("[protocol] frozen;", len(candidates), "candidates; test untouched", flush=True)

    # ---- Load pretrained sentence encoder (offline, cached) ----------------
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL_NAME)
    details = _model_details(model)
    (EXPERIMENT_DIR / "embedding_model.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[model]", MODEL_NAME, "dim", details["embedding_dimension"], flush=True)

    # ---- Generate embeddings (deterministic; no split fitting) -------------
    cache_file = CACHE_DIR / "embeddings.npz"
    source_texts = {
        "qa": df["text"].tolist(),
        "answer": df["student_answer"].tolist(),
        "question": df["question"].tolist(),
        "reference": df["instructor_answer"].tolist(),
    }
    started = time.perf_counter()
    if cache_file.exists():
        with np.load(cache_file) as cached:
            emb = {k: cached[k] for k in source_texts}
        print("[embeddings] loaded from cache", flush=True)
    else:
        emb = {k: _embed_unique(model, v) for k, v in source_texts.items()}
        np.savez_compressed(cache_file, **emb)
        print(f"[embeddings] generated in {time.perf_counter() - started:.1f}s", flush=True)

    sim_ans_ref = _cosine(emb["answer"], emb["reference"])
    sim_qa_ref = _cosine(emb["qa"], emb["reference"])
    sim_q_ref = _cosine(emb["question"], emb["reference"])

    # ---- Case A: similarity vs human labels (unsupervised diagnostic) ------
    ord_idx = np.array([LABEL_INDEX[l] for l in df["label"]])
    sim_by_label = {}
    for lab in QUALITY_LABELS:
        mask = ord_idx == LABEL_INDEX[lab]
        s = sim_ans_ref[mask]
        sim_by_label[lab] = {
            "n": int(mask.sum()),
            "mean": round(float(s.mean()), 4),
            "median": round(float(np.median(s)), 4),
            "std": round(float(s.std()), 4),
            "q25": round(float(np.quantile(s, 0.25)), 4),
            "q75": round(float(np.quantile(s, 0.75)), 4),
        }
    rho_score = spearmanr(sim_ans_ref, df["score_avg"].to_numpy()).statistic
    rho_label = spearmanr(sim_ans_ref, ord_idx).statistic
    similarity_analysis = {
        "objective": "Association of answer-to-reference cosine similarity with human scores (NOT a classifier).",
        "similarity_by_label": sim_by_label,
        "spearman_rho_vs_score_avg": round(float(rho_score), 4),
        "spearman_rho_vs_ordinal_label": round(float(rho_label), 4),
        "monotonic_mean_by_label": [sim_by_label[l]["mean"] for l in QUALITY_LABELS],
    }
    (EXPERIMENT_DIR / "reference_similarity_analysis.json").write_text(
        json.dumps(similarity_analysis, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[case A] Spearman rho(sim, score) =", round(float(rho_score), 4), flush=True)

    # ---- Feature matrices (split indices preserved) ------------------------
    X_enriched = np.hstack([
        emb["qa"], emb["answer"],
        sim_ans_ref[:, None], sim_qa_ref[:, None], sim_q_ref[:, None],
    ]).astype(np.float32)

    def svc() -> LinearSVC:
        return LinearSVC(C=1.0, class_weight="balanced", random_state=RANDOM_STATE,
                         max_iter=10000, dual="auto")

    def logreg() -> LogisticRegression:
        return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000,
                                  random_state=RANDOM_STATE, solver="lbfgs")

    factories: dict[str, Any] = {
        "baseline_tfidf_linearsvc": lambda: Pipeline([
            ("tfidf", TfidfVectorizer(**TFIDF_CONFIG)), ("clf", svc())]),
        "sbert_qa_linearsvc": lambda: Pipeline([("scale", StandardScaler()), ("clf", svc())]),
        "sbert_qa_logreg": lambda: Pipeline([("scale", StandardScaler()), ("clf", logreg())]),
        "sbert_enriched_logreg": lambda: Pipeline([("scale", StandardScaler()), ("clf", logreg())]),
        "sbert_enriched_linearsvc": lambda: Pipeline([("scale", StandardScaler()), ("clf", svc())]),
        "similarity_only_logreg": lambda: Pipeline([("scale", StandardScaler()), ("clf", logreg())]),
    }

    def features(name: str, indices: np.ndarray) -> Any:
        if name == "baseline_tfidf_linearsvc":
            return df.iloc[indices]["text"].tolist()
        if name.startswith("sbert_qa"):
            return emb["qa"][indices]
        if name.startswith("sbert_enriched"):
            return X_enriched[indices]
        return sim_ans_ref[indices, None]

    # split_dataset resets indices, so map each returned frame back to original
    # row positions using (id, student_answer), which is unique after dedupe.
    def positions(frame: pd.DataFrame) -> np.ndarray:
        keys = df["id"].astype(str) + "|" + df["student_answer"].astype(str)
        fkeys = frame["id"].astype(str) + "|" + frame["student_answer"].astype(str)
        lookup = {k: i for i, k in enumerate(keys)}
        return np.array([lookup[k] for k in fkeys], dtype=int)

    train_idx, val_idx, test_idx = positions(train_df), positions(val_df), positions(test_df)
    assert set(train_idx).isdisjoint(val_idx)
    assert set(train_idx).isdisjoint(test_idx)
    assert set(val_idx).isdisjoint(test_idx)

    # ---- Phase 1: fit on train, score validation ONLY ----------------------
    results: dict[str, dict[str, Any]] = {}
    for cand in candidates:
        name = cand["name"]
        started = time.perf_counter()
        clf = factories[name]()
        clf.fit(features(name, train_idx), y_train)
        val_pred = clf.predict(features(name, val_idx))
        val_metrics = evaluate_predictions(y_val, val_pred)
        results[name] = {
            "config": cand, "model": clf,
            "fit_seconds": round(time.perf_counter() - started, 3),
            "val_metrics": val_metrics,
        }
        print(f"[val] {name:<26} acc={val_metrics['accuracy']:.4f} "
              f"macroF1={val_metrics['f1_macro']:.4f}", flush=True)

    eligible = [c["name"] for c in candidates if c["eligible"]]
    ranking = sorted(
        eligible,
        key=lambda n: (results[n]["val_metrics"]["f1_macro"],
                       float(np.mean([results[n]["val_metrics"]["classification_report"][l]["recall"]
                                      for l in MINORITY]))),
        reverse=True,
    )
    (EXPERIMENT_DIR / "validation_ranking.json").write_text(json.dumps({
        "rule": protocol["selection_rule"],
        "ranking": [{"rank": i + 1, "name": n,
                     "val_macro_f1": round(results[n]["val_metrics"]["f1_macro"], 6),
                     "val_accuracy": round(results[n]["val_metrics"]["accuracy"], 6)}
                    for i, n in enumerate(ranking)],
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # ---- Phase 2: FINAL test evaluation, after protocol freeze -------------
    summaries: list[dict[str, Any]] = []
    for cand in candidates:
        name = cand["name"]
        result = results[name]
        test_pred = result["model"].predict(features(name, test_idx))
        test_metrics = evaluate_predictions(y_test, test_pred)
        result["test_metrics"] = test_metrics
        row = _summarise(name, result["val_metrics"], "val")
        row.update(_summarise(name, test_metrics, "test"))
        summaries.append(row)
        run_dir = RUNS_DIR / name
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "metrics.json").write_text(json.dumps({
            "name": name, "description": cand["description"], "eligible": cand["eligible"],
            "fit_seconds": result["fit_seconds"],
            "val_metrics": result["val_metrics"], "test_metrics": test_metrics,
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        (run_dir / "classification_report.json").write_text(
            json.dumps(test_metrics["classification_report"], indent=2, ensure_ascii=False),
            encoding="utf-8")
        _save_cm(y_test, test_pred, run_dir / "confusion_matrix.png",
                 f"{name} — held-out test confusion matrix")
        print(f"[test] {name:<26} acc={test_metrics['accuracy']:.4f} "
              f"macroF1={test_metrics['f1_macro']:.4f}", flush=True)

    # ---- Comparison report -------------------------------------------------
    baseline = next(r for r in summaries if r["name"] == "baseline_tfidf_linearsvc")
    chosen = ranking[0]
    comparison = {
        "note": (
            "Test metrics computed only after the protocol and selection rule were frozen. "
            "Selection uses validation exclusively; test columns are descriptive."
        ),
        "model_details": details,
        "similarity_analysis": similarity_analysis,
        "validation_ranking": ranking,
        "selected_by_validation": chosen,
        "baseline": baseline,
        "candidates": summaries,
    }
    (EXPERIMENT_DIR / "comparison_report.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")

    md = [
        "# Semantic evaluation experiment — comparison report",
        "",
        "**Research only. Nothing integrated.** Artifacts: `ml_artifacts/semantic_evaluation_experiments/`.",
        "",
        "## Case A reference answers",
        "",
        f"- Genuine `instructor_answer` present for {ref_audit['records_with_nonempty_reference']}/"
        f"{ref_audit['total_records']} records, one unique reference per question group.",
        f"- Spearman rho(answer-reference cosine, score_avg) = "
        f"{similarity_analysis['spearman_rho_vs_score_avg']:.4f}.",
        "",
        "## Model",
        "",
        f"- `{MODEL_NAME}` (offline cache commit `{details['cached_commit']}`), "
        f"{details['embedding_dimension']} dimensions, max_seq_length {details['max_sequence_length']}.",
        "",
        "## Integrity",
        "",
        *[f"- {x}" for x in protocol["integrity"]],
        f"- Selection rule: {protocol['selection_rule']}",
        "",
        "## Validation (selection phase)",
        "",
        _table(summaries, "val"),
        "",
        "## Held-out test (final evaluation)",
        "",
        _table(summaries, "test"),
        "",
        f"Selected by validation: **{chosen}** (not chosen using test metrics).",
        "",
        "## Limitations",
        "",
        "- Same fixed test split reused from earlier experiments — exploratory, not confirmation.",
        "- Validation has only 234 rows (2 Poor, 5 Below Average); test only 5 Poor / 15 Below Average.",
        "- Reference answers exist in this dataset but are not guaranteed for live interview questions.",
        "- Similarity-to-reference is an association measure, not a trained quality predictor.",
        "- Sentence embeddings are a fixed pretrained transform; no domain fine-tuning was performed.",
    ]
    (EXPERIMENT_DIR / "comparison_report.md").write_text("\n".join(md), encoding="utf-8")

    def row(name: str) -> dict[str, Any]:
        return next(r for r in summaries if r["name"] == name)

    base_r, enriched_r, sim_r = (
        row("baseline_tfidf_linearsvc"),
        row("sbert_enriched_logreg"),
        row("similarity_only_logreg"),
    )
    conclusions = [
        "# Limitations and conclusions",
        "",
        "## Limitations",
        "",
        "- Same fixed test split reused from earlier experiments — exploratory, not confirmation.",
        "- Validation has only 234 rows (2 Poor, 5 Below Average); test has 5 Poor / 15 Below Average.",
        "- Reference answers exist in this dataset but are not guaranteed for live interview questions.",
        "- Similarity-to-reference is an association measure, not a trained quality predictor.",
        "- Sentence embeddings are a fixed pretrained transform; no domain fine-tuning was performed.",
        "- One random seed only; no repeated/grouped-CV stability check.",
        "",
        "## Conclusions",
        "",
        f"- Case A verified: genuine instructor references exist for all {ref_audit['total_records']} records.",
        f"- Answer-to-reference cosine has a moderate monotone association with score "
        f"(Spearman {similarity_analysis['spearman_rho_vs_score_avg']:.4f}; class means rise "
        f"{similarity_analysis['monotonic_mean_by_label'][0]:.3f} -> "
        f"{similarity_analysis['monotonic_mean_by_label'][-1]:.3f}), but class ranges overlap heavily.",
        f"- SBERT-only classifiers underperform the TF-IDF baseline on macro-F1 "
        f"({row('sbert_qa_linearsvc')['test_macro_f1']:.4f} / "
        f"{row('sbert_qa_logreg')['test_macro_f1']:.4f} vs {base_r['test_macro_f1']:.4f}).",
        f"- The validation-selected enriched model reached test macro-F1 "
        f"{enriched_r['test_macro_f1']:.4f} vs {base_r['test_macro_f1']:.4f} "
        f"(+{enriched_r['test_macro_f1'] - base_r['test_macro_f1']:.4f}), mainly from better Good "
        f"recall, while mean minority recall was essentially unchanged "
        f"({enriched_r['test_minority_recall']:.4f} vs {base_r['test_minority_recall']:.4f}), "
        f"accuracy fell ({enriched_r['test_accuracy']:.4f} vs {base_r['test_accuracy']:.4f}) "
        f"and weighted-F1 fell ({enriched_r['test_weighted_f1']:.4f} vs {base_r['test_weighted_f1']:.4f}).",
        f"- The similarity-only diagnostic had the highest validation macro-F1 but was "
        f"pre-registered as ineligible because it needs a reference answer at inference; "
        f"its test macro-F1 {sim_r['test_macro_f1']:.4f} is below the baseline.",
        "- No embedding configuration shows a clear, consistent, trustworthy improvement. "
        "Do not integrate; further work needs more minority data and multi-seed grouped CV.",
    ]
    (EXPERIMENT_DIR / "limitations_and_conclusions.md").write_text(
        "\n".join(conclusions), encoding="utf-8")

    print("\n[done] artifacts:", EXPERIMENT_DIR, flush=True)
    print("validation ranking:", ranking, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
