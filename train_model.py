"""
train_model.py - Model Training & Evaluation for Fraud Detection
=================================================================
Trains and evaluates multiple ML models for credit card fraud detection:
  1. Logistic Regression (baseline, class_weight='balanced')
  2. Random Forest (ensemble, class_weight='balanced')
  3. Gradient Boosting (boosted ensemble)
  4. Isolation Forest (unsupervised anomaly detection)

Handles class imbalance with SMOTE (only on training data).
Performs threshold tuning using Precision-Recall curve.
Generates comprehensive evaluation plots.

Author: Rudra Lakhani
"""

import os
import warnings
import numpy as np
import pandas as pd

# Set backend BEFORE importing pyplot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from imblearn.over_sampling import SMOTE

# Suppress convergence warnings for clean output
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def main():
    """
    Train and evaluate all models. Returns a results dictionary.

    Returns:
        dict: Dictionary with model names as keys and metric dicts as values.
    """
    sns.set_style("whitegrid")
    project_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(project_dir, "data", "transactions.csv")
    plots_dir = os.path.join(project_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    # =============================================
    # 1. LOAD AND PREPARE DATA
    # =============================================
    print("  Loading dataset...")
    df = pd.read_csv(data_path, encoding="utf-8")

    # Separate features and target
    feature_cols = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]
    X = df[feature_cols].copy()
    y = df["Class"].copy()

    print(f"  Features: {len(feature_cols)} columns")
    print(f"  Samples: {len(df):,} ({y.sum()} fraud, {len(y) - y.sum()} legit)")
    print()

    # Scale Amount and Time (V1-V28 are already PCA-scaled)
    scaler = StandardScaler()
    X["Amount"] = scaler.fit_transform(X[["Amount"]])
    X["Time"] = scaler.fit_transform(X[["Time"]])

    # =============================================
    # 2. TRAIN/TEST SPLIT
    # =============================================
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"  Train set: {len(X_train):,} samples ({y_train.sum()} fraud)")
    print(f"  Test set:  {len(X_test):,} samples ({y_test.sum()} fraud)")
    print()

    # =============================================
    # 3. APPLY SMOTE ON TRAINING DATA ONLY
    # =============================================
    print("  Applying SMOTE to balance training data...")
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
    print(f"  After SMOTE: {len(X_train_sm):,} samples")
    print(f"    Class 0: {(y_train_sm == 0).sum():,}")
    print(f"    Class 1: {(y_train_sm == 1).sum():,}")
    print()

    # =============================================
    # 4. DEFINE AND TRAIN MODELS
    # =============================================
    supervised_models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42, class_weight="balanced"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, random_state=42
        ),
    }

    # Store results for all models
    results = {}
    model_objects = {}
    y_probs = {}  # predicted probabilities for ROC/PR curves

    # Train supervised models
    for name, model in supervised_models.items():
        print(f"  Training {name}...")
        model.fit(X_train_sm, y_train_sm)
        model_objects[name] = model

        # Predict
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        y_probs[name] = y_prob

        # Calculate metrics
        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        f1 = f1_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)

        results[name] = {
            "ROC-AUC": roc_auc,
            "PR-AUC": pr_auc,
            "F1-Score": f1,
            "Precision": precision,
            "Recall": recall,
            "Confusion Matrix": cm,
            "y_pred": y_pred,
        }

        print(f"    ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f} | F1: {f1:.4f}")

    # Train Isolation Forest (unsupervised - does NOT use SMOTE data)
    print(f"  Training Isolation Forest...")
    iso_forest = IsolationForest(contamination=0.02, random_state=42, n_jobs=-1)
    iso_forest.fit(X_train)  # Train on original (unbalanced) data
    model_objects["Isolation Forest"] = iso_forest

    # Isolation Forest: predict returns 1 (normal) or -1 (anomaly)
    iso_pred_raw = iso_forest.predict(X_test)
    iso_pred = np.where(iso_pred_raw == -1, 1, 0)  # Convert: -1 -> fraud(1), 1 -> legit(0)

    # Decision function: more negative = more anomalous
    # Negate so higher score = more likely fraud (for ROC/PR compatibility)
    iso_scores = -iso_forest.decision_function(X_test)
    y_probs["Isolation Forest"] = iso_scores

    iso_roc_auc = roc_auc_score(y_test, iso_scores)
    iso_pr_auc = average_precision_score(y_test, iso_scores)
    iso_f1 = f1_score(y_test, iso_pred)
    iso_precision = precision_score(y_test, iso_pred, zero_division=0)
    iso_recall = recall_score(y_test, iso_pred)
    iso_cm = confusion_matrix(y_test, iso_pred)

    results["Isolation Forest"] = {
        "ROC-AUC": iso_roc_auc,
        "PR-AUC": iso_pr_auc,
        "F1-Score": iso_f1,
        "Precision": iso_precision,
        "Recall": iso_recall,
        "Confusion Matrix": iso_cm,
        "y_pred": iso_pred,
    }
    print(f"    ROC-AUC: {iso_roc_auc:.4f} | PR-AUC: {iso_pr_auc:.4f} | F1: {iso_f1:.4f}")
    print()

    # =============================================
    # 5. THRESHOLD TUNING (Best Supervised Model)
    # =============================================
    # Find the best supervised model by PR-AUC
    best_name = max(
        {k: v for k, v in results.items() if k != "Isolation Forest"},
        key=lambda k: results[k]["PR-AUC"],
    )
    print(f"  Best supervised model by PR-AUC: {best_name}")
    print("  Performing threshold tuning...")

    best_prob = y_probs[best_name]
    precisions, recalls, thresholds = precision_recall_curve(y_test, best_prob)

    # Calculate F1 for each threshold
    f1_scores = np.where(
        (precisions[:-1] + recalls[:-1]) > 0,
        2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1]),
        0,
    )
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx]

    # Apply optimized threshold
    y_pred_optimized = (best_prob >= optimal_threshold).astype(int)
    opt_f1 = f1_score(y_test, y_pred_optimized)
    opt_precision = precision_score(y_test, y_pred_optimized, zero_division=0)
    opt_recall = recall_score(y_test, y_pred_optimized)

    print(f"  Default threshold (0.5):")
    print(f"    Precision: {results[best_name]['Precision']:.4f}")
    print(f"    Recall:    {results[best_name]['Recall']:.4f}")
    print(f"    F1:        {results[best_name]['F1-Score']:.4f}")
    print(f"  Optimized threshold ({optimal_threshold:.4f}):")
    print(f"    Precision: {opt_precision:.4f}")
    print(f"    Recall:    {opt_recall:.4f}")
    print(f"    F1:        {opt_f1:.4f}")
    print()

    # =============================================
    # 6. GENERATE PLOTS
    # =============================================
    print("  Generating evaluation plots...")

    # 6a. ROC Curves
    _plot_roc_curves(y_test, y_probs, results, plots_dir)
    print("    [1/5] ROC curves saved")

    # 6b. Precision-Recall Curves
    _plot_pr_curves(y_test, y_probs, results, plots_dir)
    print("    [2/5] Precision-Recall curves saved")

    # 6c. Confusion Matrices
    _plot_confusion_matrices(y_test, results, plots_dir)
    print("    [3/5] Confusion matrices saved")

    # 6d. Feature Importance
    _plot_feature_importance(model_objects, best_name, feature_cols, plots_dir)
    print("    [4/5] Feature importance saved")

    # 6e. Model Comparison
    _plot_model_comparison(results, plots_dir)
    print("    [5/5] Model comparison saved")

    print()

    # =============================================
    # 7. PRINT SUMMARY TABLE
    # =============================================
    print("  " + "=" * 70)
    print("  MODEL COMPARISON SUMMARY")
    print("  " + "=" * 70)
    print(f"  {'Model':<22} {'ROC-AUC':>8} {'PR-AUC':>8} {'F1':>8} {'Prec':>8} {'Recall':>8}")
    print("  " + "-" * 70)
    for name, metrics in results.items():
        print(
            f"  {name:<22} {metrics['ROC-AUC']:>8.4f} {metrics['PR-AUC']:>8.4f} "
            f"{metrics['F1-Score']:>8.4f} {metrics['Precision']:>8.4f} {metrics['Recall']:>8.4f}"
        )
    print("  " + "-" * 70)
    print()
    print("  IMPORTANT INSIGHT:")
    print("  -> For imbalanced data, PR-AUC is more informative than ROC-AUC.")
    print("     ROC-AUC can be misleadingly high because it considers True Negatives,")
    print("     which are abundant. PR-AUC focuses on the minority (fraud) class.")
    print()
    print("  SUPERVISED vs ANOMALY DETECTION:")
    print(f"  -> Best supervised ({best_name}): PR-AUC = {results[best_name]['PR-AUC']:.4f}")
    print(f"  -> Isolation Forest (unsupervised): PR-AUC = {results['Isolation Forest']['PR-AUC']:.4f}")
    print("     Supervised models generally outperform because they learn from labeled data.")
    print("     Isolation Forest is useful when labeled data is scarce.")
    print()

    # Print classification reports for each model
    model_names = list(results.keys())
    for name in model_names:
        print(f"  --- {name} Classification Report ---")
        report = classification_report(y_test, results[name]["y_pred"], target_names=["Legit", "Fraud"])
        for line in report.split("\n"):
            print(f"  {line}")
        print()

    # Clean up non-serializable items from results before returning
    clean_results = {}
    for name, metrics in results.items():
        clean_results[name] = {
            "ROC-AUC": metrics["ROC-AUC"],
            "PR-AUC": metrics["PR-AUC"],
            "F1-Score": metrics["F1-Score"],
            "Precision": metrics["Precision"],
            "Recall": metrics["Recall"],
        }

    return clean_results


# =============================================
# PLOTTING HELPER FUNCTIONS
# =============================================


def _plot_roc_curves(y_test, y_probs, results, plots_dir):
    """Plot ROC curves for all models on one figure."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6"]
    model_names = list(results.keys())

    for idx, name in enumerate(model_names):
        fpr, tpr, _ = roc_curve(y_test, y_probs[name])
        auc_val = results[name]["ROC-AUC"]
        ax.plot(fpr, tpr, color=colors[idx], linewidth=2, label=f"{name} (AUC={auc_val:.4f})")

    # Diagonal (random classifier)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Random (AUC=0.5)")

    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves - All Models", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "roc_curves.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_pr_curves(y_test, y_probs, results, plots_dir):
    """Plot Precision-Recall curves for all models."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ["#3498db", "#2ecc71", "#e67e22", "#9b59b6"]
    model_names = list(results.keys())

    for idx, name in enumerate(model_names):
        precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_probs[name])
        ap = results[name]["PR-AUC"]
        ax.plot(recall_vals, precision_vals, color=colors[idx], linewidth=2, label=f"{name} (AP={ap:.4f})")

    # Baseline: fraction of positives
    baseline = y_test.sum() / len(y_test)
    ax.axhline(y=baseline, color="k", linestyle="--", linewidth=1, alpha=0.5, label=f"Baseline ({baseline:.4f})")

    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curves - All Models", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=10)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "precision_recall_curves.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrices(y_test, results, plots_dir):
    """Plot 2x2 grid of confusion matrices."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    model_names = list(results.keys())

    for idx, name in enumerate(model_names):
        cm = results[name]["Confusion Matrix"]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=axes[idx],
            xticklabels=["Legit", "Fraud"],
            yticklabels=["Legit", "Fraud"],
            annot_kws={"size": 14},
        )
        axes[idx].set_title(f"{name}", fontsize=12, fontweight="bold")
        axes[idx].set_ylabel("Actual", fontsize=11)
        axes[idx].set_xlabel("Predicted", fontsize=11)

    plt.suptitle("Confusion Matrices - All Models", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "confusion_matrices.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_importance(model_objects, best_name, feature_cols, plots_dir):
    """Plot top 15 feature importances from the best tree-based model."""
    fig, ax = plt.subplots(figsize=(10, 7))

    # Use a tree-based model for feature importance
    # Prefer Random Forest or Gradient Boosting
    tree_models = ["Random Forest", "Gradient Boosting"]
    importance_model_name = best_name if best_name in tree_models else "Random Forest"
    model = model_objects[importance_model_name]

    importances = model.feature_importances_
    feat_importance = pd.Series(importances, index=feature_cols).sort_values(ascending=True)

    # Top 15
    top15 = feat_importance.tail(15)
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(top15)))
    top15.plot(kind="barh", ax=ax, color=colors, edgecolor="black", linewidth=0.5)

    ax.set_xlabel("Feature Importance", fontsize=12)
    ax.set_ylabel("Feature", fontsize=12)
    ax.set_title(f"Top 15 Feature Importances ({importance_model_name})", fontsize=14, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "feature_importance.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_model_comparison(results, plots_dir):
    """Plot bar chart comparing F1, ROC-AUC, PR-AUC across models."""
    fig, ax = plt.subplots(figsize=(12, 6))

    model_names = list(results.keys())
    metrics_to_plot = ["F1-Score", "ROC-AUC", "PR-AUC"]
    x = np.arange(len(model_names))
    width = 0.25
    colors = ["#3498db", "#2ecc71", "#e74c3c"]

    for i, metric in enumerate(metrics_to_plot):
        values = [results[name][metric] for name in model_names]
        bars = ax.bar(x + i * width, values, width, label=metric, color=colors[i], edgecolor="black", linewidth=0.5)

        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    ax.set_xlabel("Model", fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Comparison: F1-Score, ROC-AUC, PR-AUC", fontsize=14, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels(model_names, fontsize=10)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.15)

    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "model_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
