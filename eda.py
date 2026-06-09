"""
eda.py - Exploratory Data Analysis for Credit Card Fraud Detection
===================================================================
Performs comprehensive EDA on the synthetic transaction dataset:
  1. Class distribution visualization
  2. Transaction amount analysis
  3. Feature correlation heatmap
  4. Key feature distributions (fraud vs legit)
  5. Time-based transaction patterns

All plots are saved to the plots/ directory.

Author: Rudra Lakhani
"""

import os
import numpy as np
import pandas as pd

# IMPORTANT: Set backend before importing pyplot (avoids GUI issues on Windows)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


def main():
    """
    Run full Exploratory Data Analysis and save plots.

    Returns:
        None
    """
    # ----- Setup -----
    sns.set_style("whitegrid")
    project_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(project_dir, "data", "transactions.csv")
    plots_dir = os.path.join(project_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    print("  Loading dataset...")
    df = pd.read_csv(data_path, encoding="utf-8")
    print(f"  Dataset shape: {df.shape}")
    print()

    # ----- Plot 1: Class Distribution -----
    print("  [1/5] Plotting class distribution...")
    _plot_class_distribution(df, plots_dir)

    # ----- Plot 2: Amount Distribution -----
    print("  [2/5] Plotting amount distribution...")
    _plot_amount_distribution(df, plots_dir)

    # ----- Plot 3: Correlation Heatmap -----
    print("  [3/5] Plotting correlation heatmap...")
    _plot_correlation_heatmap(df, plots_dir)

    # ----- Plot 4: Feature Distributions -----
    print("  [4/5] Plotting feature distributions...")
    _plot_feature_distributions(df, plots_dir)

    # ----- Plot 5: Time Analysis -----
    print("  [5/5] Plotting time analysis...")
    _plot_time_analysis(df, plots_dir)

    # ----- Key Findings -----
    print()
    print("  " + "=" * 50)
    print("  KEY EDA FINDINGS:")
    print("  " + "=" * 50)

    fraud_count = df["Class"].sum()
    legit_count = len(df) - fraud_count
    print(f"  1. Severe class imbalance: {legit_count} legit vs {fraud_count} fraud")
    print(f"     Fraud is only {fraud_count / len(df) * 100:.2f}% of all transactions")

    avg_legit = df[df["Class"] == 0]["Amount"].mean()
    avg_fraud = df[df["Class"] == 1]["Amount"].mean()
    print(f"  2. Fraud transactions have different amounts:")
    print(f"     Avg legit: ${avg_legit:.2f}, Avg fraud: ${avg_fraud:.2f}")

    # Find top correlated features
    correlations = df.corr()["Class"].drop("Class").abs().sort_values(ascending=False)
    top3 = correlations.head(3)
    print(f"  3. Most correlated features with fraud:")
    for feat, corr in top3.items():
        print(f"     {feat}: {corr:.4f}")

    print(f"  4. Key discriminative features: V14, V10, V12, V17, V1")
    print(f"     These show the clearest separation between classes")

    print(f"  5. All plots saved to: {plots_dir}")
    print()

    return None


def _plot_class_distribution(df, plots_dir):
    """Plot class distribution as pie chart + bar chart side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Class counts
    class_counts = df["Class"].value_counts().sort_index()
    labels = ["Legitimate", "Fraudulent"]
    colors = ["#2ecc71", "#e74c3c"]

    # Pie chart
    axes[0].pie(
        class_counts.values,
        labels=labels,
        colors=colors,
        autopct="%1.2f%%",
        startangle=90,
        explode=(0, 0.1),
        shadow=True,
        textprops={"fontsize": 12},
    )
    axes[0].set_title("Class Distribution (Pie Chart)", fontsize=14, fontweight="bold")

    # Bar chart
    bars = axes[1].bar(labels, class_counts.values, color=colors, edgecolor="black", linewidth=0.5)
    axes[1].set_title("Class Distribution (Bar Chart)", fontsize=14, fontweight="bold")
    axes[1].set_ylabel("Number of Transactions", fontsize=12)

    # Add count labels on bars
    for bar, count in zip(bars, class_counts.values):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 50,
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    plt.tight_layout()
    save_path = os.path.join(plots_dir, "class_distribution.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_amount_distribution(df, plots_dir):
    """Plot overlapping histograms of Amount for fraud vs legit."""
    fig, ax = plt.subplots(figsize=(10, 6))

    legit_amounts = df[df["Class"] == 0]["Amount"]
    fraud_amounts = df[df["Class"] == 1]["Amount"]

    # Use log-scale bins for better visualization
    bins = np.logspace(np.log10(0.01), np.log10(df["Amount"].max() + 1), 50)

    ax.hist(legit_amounts, bins=bins, alpha=0.6, label="Legitimate", color="#2ecc71", edgecolor="black", linewidth=0.3)
    ax.hist(fraud_amounts, bins=bins, alpha=0.7, label="Fraudulent", color="#e74c3c", edgecolor="black", linewidth=0.3)

    ax.set_xscale("log")
    ax.set_xlabel("Transaction Amount ($) - Log Scale", fontsize=12)
    ax.set_ylabel("Frequency", fontsize=12)
    ax.set_title("Transaction Amount Distribution by Class", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)

    plt.tight_layout()
    save_path = os.path.join(plots_dir, "amount_distribution.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_correlation_heatmap(df, plots_dir):
    """Plot correlation heatmap of top 10 features most correlated with Class."""
    fig, ax = plt.subplots(figsize=(10, 8))

    # Find top 10 features by absolute correlation with Class
    correlations = df.corr()["Class"].drop("Class").abs().sort_values(ascending=False)
    top_features = correlations.head(10).index.tolist()

    # Include Class in the subset for the heatmap
    subset = df[top_features + ["Class"]]
    corr_matrix = subset.corr()

    # Plot heatmap
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".3f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
        vmin=-1,
        vmax=1,
        annot_kws={"size": 9},
    )
    ax.set_title("Correlation Heatmap (Top 10 Features vs Class)", fontsize=14, fontweight="bold")

    plt.tight_layout()
    save_path = os.path.join(plots_dir, "correlation_heatmap.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_feature_distributions(df, plots_dir):
    """Plot KDE distributions for V1, V4, V14, V17 by class."""
    features = ["V1", "V4", "V14", "V17"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()

    for idx, feat in enumerate(features):
        ax = axes[idx]
        legit_vals = df[df["Class"] == 0][feat]
        fraud_vals = df[df["Class"] == 1][feat]

        # KDE plots
        legit_vals.plot.kde(ax=ax, label="Legitimate", color="#2ecc71", linewidth=2)
        fraud_vals.plot.kde(ax=ax, label="Fraudulent", color="#e74c3c", linewidth=2)

        ax.set_title(f"{feat} Distribution by Class", fontsize=13, fontweight="bold")
        ax.set_xlabel(feat, fontsize=11)
        ax.set_ylabel("Density", fontsize=11)
        ax.legend(fontsize=10)

        # Add vertical lines for means
        ax.axvline(legit_vals.mean(), color="#2ecc71", linestyle="--", alpha=0.7, linewidth=1)
        ax.axvline(fraud_vals.mean(), color="#e74c3c", linestyle="--", alpha=0.7, linewidth=1)

    plt.suptitle("Key Feature Distributions: Fraud vs Legitimate", fontsize=15, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_path = os.path.join(plots_dir, "feature_distributions.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_time_analysis(df, plots_dir):
    """Plot transaction time distribution by class."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Convert seconds to hours for readability
    df_temp = df.copy()
    df_temp["Time_hours"] = df_temp["Time"] / 3600.0

    legit_time = df_temp[df_temp["Class"] == 0]["Time_hours"]
    fraud_time = df_temp[df_temp["Class"] == 1]["Time_hours"]

    # Plot 1: Overlapping histograms
    bins = np.linspace(0, 48, 49)  # 1-hour bins
    axes[0].hist(legit_time, bins=bins, alpha=0.6, label="Legitimate", color="#2ecc71", edgecolor="black", linewidth=0.3)
    axes[0].hist(fraud_time, bins=bins, alpha=0.7, label="Fraudulent", color="#e74c3c", edgecolor="black", linewidth=0.3)
    axes[0].set_xlabel("Time (Hours)", fontsize=12)
    axes[0].set_ylabel("Number of Transactions", fontsize=12)
    axes[0].set_title("Transaction Distribution Over Time", fontsize=13, fontweight="bold")
    axes[0].legend(fontsize=10)

    # Plot 2: Fraud-only with more detail
    axes[1].hist(fraud_time, bins=bins, color="#e74c3c", edgecolor="black", linewidth=0.5, alpha=0.8)
    axes[1].set_xlabel("Time (Hours)", fontsize=12)
    axes[1].set_ylabel("Number of Fraud Transactions", fontsize=12)
    axes[1].set_title("Fraud Transactions Over Time (Detail)", fontsize=13, fontweight="bold")

    # Mark night hours
    for start in [1, 25]:
        axes[1].axvspan(start, start + 4, alpha=0.15, color="navy", label="Night Hours" if start == 1 else None)
    axes[1].legend(fontsize=10)

    plt.tight_layout()
    save_path = os.path.join(plots_dir, "time_analysis.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
