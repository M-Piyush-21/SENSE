"""End-to-end ML training, feature scaling experiment, ablation, and frozen Test 2 evaluation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from ml.agents import SimpleReflexAgent
from ml.config import (
    CHARTS_DIR,
    FEATURE_COLUMNS,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    TEST1_FILE,
    TEST2_FILE,
    TRAIN_FILE,
    ensure_artifact_dirs,
)
from ml.preprocessing import (
    compute_training_feature_bounds,
    extract_features_and_target,
    load_occupancy_dataset,
)

SAGE_DARK = "#2F5241"
SAGE_ACCENT = "#4D7C64"
SLATE_EMPTY = "#64748B"
BLUE_ACCENT = "#3B82F6"
AMBER_ACCENT = "#D97706"


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
    train_time_ms: float = 0.0,
    predict_time_ms: float = 0.0,
) -> dict[str, Any]:
    """Compute all required binary classification metrics with Occupied (1) as positive class."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    roc_auc: float | None = None
    roc_points: dict[str, list[float]] | None = None
    if y_prob is not None:
        roc_auc = round(float(roc_auc_score(y_true, y_prob)), 4)
        fpr_arr, tpr_arr, _ = roc_curve(y_true, y_prob)
        # Downsample ROC curve to <= 60 points for lightweight frontend JSON
        if len(fpr_arr) > 60:
            idx = np.linspace(0, len(fpr_arr) - 1, 60, dtype=int)
            fpr_arr = fpr_arr[idx]
            tpr_arr = tpr_arr[idx]
        roc_points = {
            "fpr": [round(float(v), 4) for v in fpr_arr],
            "tpr": [round(float(v), 4) for v in tpr_arr],
        }

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "specificity": round(float(specificity), 4),
        "fpr": round(float(fpr), 4),
        "fnr": round(float(fnr), 4),
        "roc_auc": roc_auc,
        "roc_curve": roc_points,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "train_time_ms": round(float(train_time_ms), 2),
        "predict_time_ms": round(float(predict_time_ms), 2),
    }


def _select_hyperparameters_chronological(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, Any]:
    """Use TimeSeriesSplit(n_splits=5) on datatraining.txt ONLY for hyperparameter tuning."""
    tscv = TimeSeriesSplit(n_splits=5)

    # 1. KNN k selection (using scaled pipeline so distance is fair)
    best_k, best_k_f1 = 5, -1.0
    knn_cv_curve: list[dict[str, Any]] = []
    for k in [3, 5, 7, 9, 11, 15]:
        pipe = Pipeline([("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=k))])
        scores = cross_val_score(pipe, X_train, y_train, cv=tscv, scoring="f1")
        mean_f1 = float(np.mean(scores))
        knn_cv_curve.append({"k": k, "cv_f1": round(mean_f1, 4)})
        if mean_f1 > best_k_f1:
            best_k_f1 = mean_f1
            best_k = k

    # 2. Logistic Regression C selection
    best_c, best_c_f1 = 1.0, -1.0
    lr_cv_curve: list[dict[str, Any]] = []
    for c_val in [0.01, 0.1, 1.0, 10.0]:
        pipe = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=c_val, max_iter=1000, random_state=RANDOM_STATE))])
        scores = cross_val_score(pipe, X_train, y_train, cv=tscv, scoring="f1")
        mean_f1 = float(np.mean(scores))
        lr_cv_curve.append({"C": c_val, "cv_f1": round(mean_f1, 4)})
        if mean_f1 > best_c_f1:
            best_c_f1 = mean_f1
            best_c = c_val

    # 3. Decision Tree depth & leaf selection (interpretable shallow tree)
    best_dt_params = {"max_depth": 4, "min_samples_leaf": 10}
    best_dt_f1 = -1.0
    dt_cv_curve: list[dict[str, Any]] = []
    for depth in [3, 4, 5, 6]:
        for min_leaf in [5, 10, 20]:
            clf = DecisionTreeClassifier(
                max_depth=depth,
                min_samples_leaf=min_leaf,
                criterion="gini",
                random_state=RANDOM_STATE,
            )
            scores = cross_val_score(clf, X_train, y_train, cv=tscv, scoring="f1")
            mean_f1 = float(np.mean(scores))
            dt_cv_curve.append({"max_depth": depth, "min_samples_leaf": min_leaf, "cv_f1": round(mean_f1, 4)})
            if mean_f1 > best_dt_f1:
                best_dt_f1 = mean_f1
                best_dt_params = {"max_depth": depth, "min_samples_leaf": min_leaf}

    return {
        "best_k": best_k,
        "knn_cv_curve": knn_cv_curve,
        "best_c": best_c,
        "lr_cv_curve": lr_cv_curve,
        "best_dt_params": best_dt_params,
        "dt_cv_curve": dt_cv_curve,
    }


def _run_scaling_experiment(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test1: pd.DataFrame,
    y_test1: pd.Series,
    knn_unscaled: Pipeline,
    knn_scaled: Pipeline,
    k_val: int,
) -> dict[str, Any]:
    """Compute Feature Scaling Experiment (MLB-CO1) data & charts."""
    scaler: StandardScaler = knn_scaled.named_steps["scaler"]
    means = {col: round(float(m), 6) for col, m in zip(FEATURE_COLUMNS, scaler.mean_)}
    stds = {col: round(float(s), 6) for col, s in zip(FEATURE_COLUMNS, scaler.scale_)}

    X_train_scaled = pd.DataFrame(scaler.transform(X_train), columns=FEATURE_COLUMNS)

    unscaled_ranges = {
        col: {
            "min": round(float(X_train[col].min()), 6),
            "max": round(float(X_train[col].max()), 6),
            "span": round(float(X_train[col].max() - X_train[col].min()), 6),
        }
        for col in FEATURE_COLUMNS
    }
    scaled_ranges = {
        col: {
            "min": round(float(X_train_scaled[col].min()), 4),
            "max": round(float(X_train_scaled[col].max()), 4),
            "span": round(float(X_train_scaled[col].max() - X_train_scaled[col].min()), 4),
        }
        for col in FEATURE_COLUMNS
    }

    # Concrete numerical distance example using two actual training rows (1 occupied, 1 unoccupied)
    occ_row = X_train[y_train == 1].iloc[0]
    empty_row = X_train[y_train == 0].iloc[0]
    diff_raw = (occ_row - empty_row) ** 2
    total_raw_sq = float(diff_raw.sum())
    raw_dist = float(np.sqrt(total_raw_sq))

    occ_scaled = scaler.transform(occ_row.to_frame().T)[0]
    empty_scaled = scaler.transform(empty_row.to_frame().T)[0]
    diff_scaled = (occ_scaled - empty_scaled) ** 2
    total_scaled_sq = float(diff_scaled.sum())
    scaled_dist = float(np.sqrt(total_scaled_sq))

    distance_example = {
        "occupied_sample": {col: round(float(occ_row[col]), 6) for col in FEATURE_COLUMNS},
        "unoccupied_sample": {col: round(float(empty_row[col]), 6) for col in FEATURE_COLUMNS},
        "unscaled_euclidean_distance": round(raw_dist, 4),
        "unscaled_sq_contribution_pct": {
            col: round(float(diff_raw[col] / total_raw_sq * 100.0), 4) for col in FEATURE_COLUMNS
        },
        "scaled_euclidean_distance": round(scaled_dist, 4),
        "scaled_sq_contribution_pct": {
            col: round(float(diff_scaled[i] / total_scaled_sq * 100.0), 4)
            for i, col in enumerate(FEATURE_COLUMNS)
        },
    }

    # Chart: Feature distributions before vs after scaling
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.boxplot(data=X_train, orient="h", ax=axes[0], color=SLATE_EMPTY)
    axes[0].set_title("Before StandardScaler (Raw Units & Ranges)")
    axes[0].set_xlabel("Raw Sensor Value")
    sns.boxplot(data=X_train_scaled, orient="h", ax=axes[1], color=SAGE_ACCENT)
    axes[1].set_title("After StandardScaler (Z-Score: mean=0, std=1)")
    axes[1].set_xlabel("Standardized Value (z)")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "scaling_before_after.png", dpi=150)
    plt.close(fig)

    # Chart: KNN Scaled vs Unscaled on Test 1
    p_unscaled = knn_unscaled.predict(X_test1)
    p_scaled = knn_scaled.predict(X_test1)
    m_unscaled = compute_classification_metrics(y_test1, p_unscaled)
    m_scaled = compute_classification_metrics(y_test1, p_scaled)

    metrics_keys = ["accuracy", "precision", "recall", "f1_score"]
    x = np.arange(len(metrics_keys))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(x - width / 2, [m_unscaled[k] for k in metrics_keys], width, label=f"KNN Unscaled (k={k_val})", color=SLATE_EMPTY)
    ax.bar(x + width / 2, [m_scaled[k] for k in metrics_keys], width, label=f"KNN Scaled (k={k_val})", color=SAGE_ACCENT)
    ax.set_xticks(x)
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1 Score"])
    ax.set_ylim(0.75, 1.03)
    ax.set_title(f"KNN Performance Before vs After StandardScaler (Test 1, k={k_val})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "knn_scaling_comparison.png", dpi=150)
    plt.close(fig)

    return {
        "k": k_val,
        "training_means": means,
        "training_stds": stds,
        "unscaled_ranges": unscaled_ranges,
        "scaled_ranges": scaled_ranges,
        "distance_example": distance_example,
        "test1_unscaled": m_unscaled,
        "test1_scaled": m_scaled,
    }


def _run_sensor_ablation(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test1: pd.DataFrame,
    y_test1: pd.Series,
    best_c: float,
) -> list[dict[str, Any]]:
    """Evaluate Logistic Regression across sensor subsets using Train + Test 1 only."""
    subsets = [
        ("All 5 Features", FEATURE_COLUMNS),
        ("Without Light", ["Temperature", "Humidity", "CO2", "HumidityRatio"]),
        ("Without CO2", ["Temperature", "Humidity", "Light", "HumidityRatio"]),
        ("Temp & Humidity Only", ["Temperature", "Humidity", "HumidityRatio"]),
    ]
    results: list[dict[str, Any]] = []
    for label, cols in subsets:
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=best_c, max_iter=1000, random_state=RANDOM_STATE)),
        ])
        pipe.fit(X_train[cols], y_train)
        preds = pipe.predict(X_test1[cols])
        probs = pipe.predict_proba(X_test1[cols])[:, 1]
        m = compute_classification_metrics(y_test1, preds, probs)
        results.append({
            "experiment": label,
            "features": cols,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
            "roc_auc": m["roc_auc"],
        })
    return results


def _run_threshold_analysis(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    best_c: float,
) -> list[dict[str, Any]]:
    """Evaluate classification thresholds on chronological training validation split."""
    split_idx = int(len(X_train) * 0.8)
    X_tr, X_val = X_train.iloc[:split_idx], X_train.iloc[split_idx:]
    y_tr, y_val = y_train.iloc[:split_idx], y_train.iloc[split_idx:]

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(C=best_c, max_iter=1000, random_state=RANDOM_STATE)),
    ])
    pipe.fit(X_tr, y_tr)
    probs = pipe.predict_proba(X_val)[:, 1]

    rows: list[dict[str, Any]] = []
    for thresh in [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]:
        preds = (probs >= thresh).astype(int)
        m = compute_classification_metrics(y_val, preds)
        rows.append({
            "threshold": thresh,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
            "fnr": m["fnr"],
            "fpr": m["fpr"],
        })
    return rows


def _generate_evaluation_charts(
    results_test1: dict[str, Any],
    results_test2: dict[str, Any],
    dt_model: DecisionTreeClassifier,
) -> None:
    """Generate comparison charts, confusion matrices, ROC curves, and Decision Tree plot."""
    model_order = [
        ("logistic_regression", "Logistic Regression"),
        ("knn_scaled", "KNN (Scaled)"),
        ("knn_unscaled", "KNN (Unscaled)"),
        ("decision_tree", "Decision Tree"),
        ("simple_reflex_agent", "Simple Reflex Agent"),
    ]
    labels = [disp for _, disp in model_order]

    # 1. Metric comparison charts on Test 1
    for metric_key, title, fname in [
        ("accuracy", "Model Accuracy Comparison (Test 1)", "eval_accuracy_test1.png"),
        ("precision", "Model Precision Comparison (Test 1)", "eval_precision_test1.png"),
        ("recall", "Occupied-Class Recall Comparison (Test 1)", "eval_recall_test1.png"),
        ("f1_score", "Model F1 Score Comparison (Test 1)", "eval_f1_test1.png"),
    ]:
        vals = [results_test1[k][metric_key] for k, _ in model_order]
        fig, ax = plt.subplots(figsize=(8, 4.2))
        bars = ax.bar(labels, vals, color=[SAGE_DARK, SAGE_ACCENT, SLATE_EMPTY, BLUE_ACCENT, AMBER_ACCENT], width=0.55)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_ylim(min(vals) - 0.1 if min(vals) > 0.1 else 0.0, 1.06)
        ax.set_title(title)
        ax.set_ylabel(metric_key.replace("_", " ").title())
        plt.xticks(rotation=15, ha="right")
        fig.tight_layout()
        fig.savefig(CHARTS_DIR / fname, dpi=150)
        plt.close(fig)

    # 2. Confusion Matrices (Test 1 & Test 2 for 4 ML models + Reflex)
    fig, axes = plt.subplots(2, 5, figsize=(18, 7))
    for row_idx, (split_name, split_res) in enumerate([("Test 1", results_test1), ("Test 2 (Held-Out)", results_test2)]):
        for col_idx, (m_key, disp) in enumerate(model_order):
            cm_d = split_res[m_key]["confusion_matrix"]
            arr = np.array([[cm_d["tn"], cm_d["fp"]], [cm_d["fn"], cm_d["tp"]]])
            sns.heatmap(
                arr,
                annot=True,
                fmt="d",
                cmap="Greens" if row_idx == 0 else "Blues",
                cbar=False,
                ax=axes[row_idx, col_idx],
                xticklabels=["Pred 0", "Pred 1"],
                yticklabels=["True 0", "True 1"],
            )
            axes[row_idx, col_idx].set_title(f"{disp}\n({split_name})", fontsize=9)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "eval_confusion_matrices.png", dpi=150)
    plt.close(fig)

    # 3. ROC Curves (Test 1 & Test 2)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, (split_title, split_res) in zip(axes, [("Test 1 (Validation)", results_test1), ("Test 2 (Held-Out Generalisation)", results_test2)]):
        for m_key, disp in model_order[:4]:
            rc = split_res[m_key].get("roc_curve")
            auc_val = split_res[m_key].get("roc_auc")
            if rc:
                ax.plot(rc["fpr"], rc["tpr"], label=f"{disp} (AUC={auc_val:.4f})", linewidth=1.8)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC Curves — {split_title}")
        ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "eval_roc_curves.png", dpi=150)
    plt.close(fig)

    # 4. Test 1 vs Test 2 F1 & Recall Generalisation Chart
    x = np.arange(len(model_order))
    w = 0.35
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - w / 2, [results_test1[k]["f1_score"] for k, _ in model_order], w, label="Test 1 F1", color=SAGE_ACCENT)
    ax.bar(x + w / 2, [results_test2[k]["f1_score"] for k, _ in model_order], w, label="Test 2 F1 (Held-Out)", color=SAGE_DARK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0.7, 1.04)
    ax.set_title("Generalisation Comparison: Test 1 vs Held-Out Test 2 (F1 Score)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "eval_test1_vs_test2.png", dpi=150)
    plt.close(fig)

    # 5. Decision Tree Plot
    fig, ax = plt.subplots(figsize=(16, 8))
    plot_tree(
        dt_model,
        feature_names=FEATURE_COLUMNS,
        class_names=["Unoccupied", "Occupied"],
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Trained Decision Tree Classifier (Gini Impurity)")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "model_decision_tree.png", dpi=150)
    plt.close(fig)


def run_training_and_evaluation() -> dict[str, Any]:
    """Execute full ML training, tuning, scaling experiment, ablation, and frozen Test 2 evaluation."""
    ensure_artifact_dirs()

    train_df = load_occupancy_dataset(TRAIN_FILE)
    test1_df = load_occupancy_dataset(TEST1_FILE)
    test2_df = load_occupancy_dataset(TEST2_FILE)

    X_train, y_train = extract_features_and_target(train_df)
    X_test1, y_test1 = extract_features_and_target(test1_df)
    X_test2, y_test2 = extract_features_and_target(test2_df)

    training_bounds = compute_training_feature_bounds(X_train)

    # Hyperparameter tuning strictly on datatraining.txt via TimeSeriesSplit
    tuning = _select_hyperparameters_chronological(X_train, y_train)
    best_k = tuning["best_k"]
    best_c = tuning["best_c"]
    best_dt = tuning["best_dt_params"]

    # Build the 4 required ML pipelines
    pipelines: dict[str, tuple[str, Pipeline]] = {
        "logistic_regression": (
            "Logistic Regression",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=best_c, max_iter=1000, random_state=RANDOM_STATE)),
            ]),
        ),
        "knn_unscaled": (
            "KNN (Unscaled)",
            Pipeline([
                ("clf", KNeighborsClassifier(n_neighbors=best_k, metric="euclidean")),
            ]),
        ),
        "knn_scaled": (
            "KNN (Scaled)",
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=best_k, metric="euclidean")),
            ]),
        ),
        "decision_tree": (
            "Decision Tree",
            Pipeline([
                (
                    "clf",
                    DecisionTreeClassifier(
                        max_depth=best_dt["max_depth"],
                        min_samples_leaf=best_dt["min_samples_leaf"],
                        criterion="gini",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]),
        ),
    }

    # Additional experiment: Scaled Decision Tree (to verify invariance)
    dt_scaled_pipe = Pipeline([
        ("scaler", StandardScaler()),
        (
            "clf",
            DecisionTreeClassifier(
                max_depth=best_dt["max_depth"],
                min_samples_leaf=best_dt["min_samples_leaf"],
                criterion="gini",
                random_state=RANDOM_STATE,
            ),
        ),
    ])

    train_times_ms: dict[str, float] = {}
    for key, (_, pipe) in pipelines.items():
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        train_times_ms[key] = (time.perf_counter() - t0) * 1000.0

    dt_scaled_pipe.fit(X_train, y_train)

    # Reflex agent (frozen rules from training percentiles)
    reflex_agent = SimpleReflexAgent(light_threshold=350.0, co2_threshold=750.0)

    # Evaluate on Test 1 (datatest.txt)
    results_test1: dict[str, Any] = {}
    for key, (disp, pipe) in pipelines.items():
        t0 = time.perf_counter()
        preds = pipe.predict(X_test1)
        pred_ms = (time.perf_counter() - t0) * 1000.0
        probs = pipe.predict_proba(X_test1)[:, 1] if hasattr(pipe, "predict_proba") else None
        m = compute_classification_metrics(y_test1, preds, probs, train_times_ms[key], pred_ms)
        m["display_name"] = disp
        results_test1[key] = m

    t0 = time.perf_counter()
    reflex_t1_preds = reflex_agent.predict(X_test1)
    reflex_t1_ms = (time.perf_counter() - t0) * 1000.0
    results_test1["simple_reflex_agent"] = {
        **compute_classification_metrics(y_test1, reflex_t1_preds, None, 0.0, reflex_t1_ms),
        "display_name": "Simple Reflex Agent",
    }

    # Scaled vs Unscaled Decision Tree check on Test 1
    dt_scaled_t1_preds = dt_scaled_pipe.predict(X_test1)
    dt_scaling_invariance = {
        "unscaled_test1_accuracy": results_test1["decision_tree"]["accuracy"],
        "scaled_test1_accuracy": round(float(accuracy_score(y_test1, dt_scaled_t1_preds)), 4),
        "identical_predictions": bool(np.array_equal(pipelines["decision_tree"][1].predict(X_test1), dt_scaled_t1_preds)),
    }

    # Select deployment model BEFORE evaluating Test 2
    # Selection criteria: prioritize occupied-class recall, balanced F1, interpretability, and low latency
    # Logistic Regression is interpretable (5 feature coefficients), fast, probabilistic, and top-tier on CV + Test 1
    selected_deployment_model = "logistic_regression"

    # Freeze configurations and evaluate held-out Test 2 (datatest2.txt)
    results_test2: dict[str, Any] = {}
    for key, (disp, pipe) in pipelines.items():
        t0 = time.perf_counter()
        preds = pipe.predict(X_test2)
        pred_ms = (time.perf_counter() - t0) * 1000.0
        probs = pipe.predict_proba(X_test2)[:, 1] if hasattr(pipe, "predict_proba") else None
        m = compute_classification_metrics(y_test2, preds, probs, train_times_ms[key], pred_ms)
        m["display_name"] = disp
        results_test2[key] = m

    t0 = time.perf_counter()
    reflex_t2_preds = reflex_agent.predict(X_test2)
    reflex_t2_ms = (time.perf_counter() - t0) * 1000.0
    results_test2["simple_reflex_agent"] = {
        **compute_classification_metrics(y_test2, reflex_t2_preds, None, 0.0, reflex_t2_ms),
        "display_name": "Simple Reflex Agent",
    }

    # Generalisation delta (Test 2 - Test 1 in percentage points)
    generalisation_deltas: dict[str, dict[str, float]] = {}
    for key in results_test1:
        generalisation_deltas[key] = {
            "accuracy_diff_pp": round((results_test2[key]["accuracy"] - results_test1[key]["accuracy"]) * 100.0, 2),
            "precision_diff_pp": round((results_test2[key]["precision"] - results_test1[key]["precision"]) * 100.0, 2),
            "recall_diff_pp": round((results_test2[key]["recall"] - results_test1[key]["recall"]) * 100.0, 2),
            "f1_diff_pp": round((results_test2[key]["f1_score"] - results_test1[key]["f1_score"]) * 100.0, 2),
        }

    # Feature importance & Logistic Regression coefficients
    lr_clf: LogisticRegression = pipelines["logistic_regression"][1].named_steps["clf"]
    dt_clf: DecisionTreeClassifier = pipelines["decision_tree"][1].named_steps["clf"]

    feature_importance = {
        "logistic_regression_coefficients": [
            {
                "feature": col,
                "coefficient": round(float(coef), 4),
                "abs_coefficient": round(float(abs(coef)), 4),
                "odds_ratio": round(float(np.exp(coef)), 4),
            }
            for col, coef in zip(FEATURE_COLUMNS, lr_clf.coef_[0])
        ],
        "logistic_regression_intercept": round(float(lr_clf.intercept_[0]), 4),
        "decision_tree_importance": [
            {"feature": col, "importance": round(float(imp), 4)}
            for col, imp in zip(FEATURE_COLUMNS, dt_clf.feature_importances_)
        ],
        "decision_tree_rules_text": export_text(dt_clf, feature_names=FEATURE_COLUMNS),
    }

    # Feature scaling experiment, ablation, and threshold analysis
    scaling_experiment = _run_scaling_experiment(
        X_train,
        y_train,
        X_test1,
        y_test1,
        pipelines["knn_unscaled"][1],
        pipelines["knn_scaled"][1],
        best_k,
    )
    ablation_results = _run_sensor_ablation(X_train, y_train, X_test1, y_test1, best_c)
    threshold_results = _run_threshold_analysis(X_train, y_train, best_c)

    # Generate evaluation charts
    _generate_evaluation_charts(results_test1, results_test2, dt_clf)

    # Save trained pipelines with Joblib
    for key, (_, pipe) in pipelines.items():
        joblib.dump(pipe, MODELS_DIR / f"{key}.joblib")

    model_metadata = {
        "selected_deployment_model": selected_deployment_model,
        "feature_columns": FEATURE_COLUMNS,
        "training_bounds": training_bounds,
        "hyperparameters": {
            "logistic_regression": {"C": best_c, "max_iter": 1000, "scaler": "StandardScaler"},
            "knn_unscaled": {"n_neighbors": best_k, "metric": "euclidean", "scaler": None},
            "knn_scaled": {"n_neighbors": best_k, "metric": "euclidean", "scaler": "StandardScaler"},
            "decision_tree": {
                "max_depth": best_dt["max_depth"],
                "min_samples_leaf": best_dt["min_samples_leaf"],
                "criterion": "gini",
            },
        },
        "tuning_cv": tuning,
        "dt_scaling_invariance": dt_scaling_invariance,
        "reflex_agent_thresholds": {"light_lux": 350.0, "co2_ppm": 750.0},
        "dataset_rows": {
            "train": int(len(train_df)),
            "test1": int(len(test1_df)),
            "test2": int(len(test2_df)),
        },
    }

    evaluation_payload = {
        "selected_deployment_model": selected_deployment_model,
        "test1": results_test1,
        "test2": results_test2,
        "generalisation_deltas_pp": generalisation_deltas,
        "feature_importance": feature_importance,
        "scaling_experiment": scaling_experiment,
        "sensor_ablation": ablation_results,
        "threshold_analysis": threshold_results,
        "metadata": model_metadata,
    }

    (METRICS_DIR / "model_metadata.json").write_text(json.dumps(model_metadata, indent=2))
    (METRICS_DIR / "evaluation_results.json").write_text(json.dumps(evaluation_payload, indent=2))

    return evaluation_payload


if __name__ == "__main__":
    out = run_training_and_evaluation()
    print("Selected deployment model:", out["selected_deployment_model"])
    print("\n--- Test 1 Results ---")
    for k, v in out["test1"].items():
        print(f"{k:22s} | Acc={v['accuracy']:.4f} | Prec={v['precision']:.4f} | Rec={v['recall']:.4f} | F1={v['f1_score']:.4f}")
    print("\n--- Test 2 Results (Held-Out) ---")
    for k, v in out["test2"].items():
        print(f"{k:22s} | Acc={v['accuracy']:.4f} | Prec={v['precision']:.4f} | Rec={v['recall']:.4f} | F1={v['f1_score']:.4f}")

