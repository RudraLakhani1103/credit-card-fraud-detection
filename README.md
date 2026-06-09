# Credit Card Fraud Detection | Machine Learning & Anomaly Detection

A complete end-to-end machine learning pipeline for detecting fraudulent credit card transactions. This project demonstrates handling **extreme class imbalance** (~2% fraud rate), comparing **supervised vs. unsupervised** approaches, and why **PR-AUC matters more than ROC-AUC** for fraud detection.

**Author:** Rudra Lakhani  
**Course:** B.Tech AI & Data Science

---

## Problem Statement

Credit card fraud costs the global economy **billions of dollars annually**. In a typical dataset, fraudulent transactions account for less than **2% of all transactions**, making this a challenging **imbalanced classification problem**.

Key challenges:
- **Extreme class imbalance** — models tend to predict everything as legitimate
- **High cost of False Negatives** — missing a fraud is far worse than a false alarm
- **Concept drift** — fraud patterns evolve over time
- **Real-time requirements** — detection must happen in milliseconds

---

## Pipeline Architecture

```
+------------------+     +------------------+     +------------------+
|  DATA GENERATION |---->|  EXPLORATORY     |---->|  MODEL TRAINING  |
|                  |     |  DATA ANALYSIS   |     |  & EVALUATION    |
|  - 5000 txns     |     |                  |     |                  |
|  - ~2% fraud     |     |  - Distribution  |     |  - SMOTE         |
|  - 30 features   |     |  - Correlation   |     |  - 4 Models      |
|  - PCA-like V's  |     |  - Time patterns |     |  - Threshold     |
|                  |     |  - Feature KDEs  |     |    tuning        |
+------------------+     +------------------+     +------------------+
        |                        |                        |
        v                        v                        v
  transactions.csv         5 EDA plots              5 eval plots
                                                   + metrics table
```

---

## Dataset Description

| Property | Value |
|---|---|
| Type | Synthetic (mimics Kaggle dataset) |
| Total transactions | ~5,000 |
| Fraud rate | ~2% (~100 fraudulent) |
| Features | 31 (Time, V1-V28, Amount, Class) |
| V1-V28 | Anonymous PCA-transformed features |
| Amount | Transaction amount in USD |
| Time | Seconds elapsed in 48-hour window |
| Class | 0 = Legitimate, 1 = Fraudulent |

The synthetic data replicates key properties of real fraud data:
- **Discriminative features** (V1, V4, V10, V12, V14, V17) have different distributions for fraud vs. legit
- **Amount** follows lognormal distributions with fraud skewing higher
- **Time** shows clustering of fraud during night hours

---

## Methodology

### 1. Handling Class Imbalance: SMOTE
**SMOTE** (Synthetic Minority Over-sampling Technique) is applied **only to training data** to avoid data leakage. It creates synthetic fraud samples by interpolating between existing fraud examples.

### 2. Models Trained

| Model | Type | Key Hyperparameters |
|---|---|---|
| Logistic Regression | Supervised (Linear) | `class_weight='balanced'`, `max_iter=1000` |
| Random Forest | Supervised (Ensemble) | `n_estimators=200`, `class_weight='balanced'` |
| Gradient Boosting | Supervised (Boosting) | `n_estimators=200` |
| Isolation Forest | Unsupervised (Anomaly) | `contamination=0.02` |

### 3. Threshold Tuning
Instead of using the default 0.5 threshold, we find the **optimal threshold** that maximizes the F1-score using the Precision-Recall curve. This is critical for imbalanced datasets.

### 4. Why PR-AUC > ROC-AUC for Imbalanced Data

| Metric | What it measures | Problem with imbalanced data |
|---|---|---|
| **ROC-AUC** | TPR vs FPR | FPR stays low because TN is huge — gives inflated scores |
| **PR-AUC** | Precision vs Recall | Directly measures performance on the minority class |

**Example:** A model predicting everything as "legit" gets 98% accuracy and ~0.98 ROC-AUC, but 0.0 PR-AUC. PR-AUC exposes this failure.

---

## Results

> Results from synthetic data with seed 42. Run `python main.py` to reproduce.

| Model | ROC-AUC | PR-AUC | F1-Score | Precision | Recall |
|---|---|---|---|---|---|
| Logistic Regression | 0.9663 | 0.7582 | 0.2636 | 0.1560 | 0.8500 |
| Random Forest | 0.9849 | 0.5782 | 0.4667 | 0.7000 | 0.3500 |
| **Gradient Boosting** | **0.9904** | **0.8985** | **0.6923** | **0.5625** | **0.9000** |
| Isolation Forest | 0.9139 | 0.4680 | 0.4211 | 0.4444 | 0.4000 |

**After threshold tuning** (Gradient Boosting, threshold=0.789):
- Precision: 0.8182, Recall: 0.9000, **F1: 0.8571**

Key takeaway: Gradient Boosting achieves the best PR-AUC (0.8985), confirming that boosted ensembles handle imbalanced data effectively.

---

## Supervised vs. Anomaly Detection

| Aspect | Supervised (RF, GBM) | Anomaly Detection (Isolation Forest) |
|---|---|---|
| Requires labels | Yes | No |
| Performance | Generally higher | Lower but still useful |
| Handles new fraud | Limited to seen patterns | Can detect novel anomalies |
| Best for | Known fraud patterns | Discovering unknown fraud |
| Training data | Needs SMOTE for balance | Works on raw data |

---

## How to Run

### Prerequisites
- Python 3.9 or higher
- pip (Python package manager)

### Installation

```bash
# Clone the repository
git clone https://github.com/RudraLakhani1103/credit-card-fraud-detection.git
cd credit-card-fraud-detection

# (Optional) Create virtual environment
python -m venv venv
venv\Scripts\activate    # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

### Run the Pipeline

```bash
python main.py
```

This will:
1. Generate synthetic transaction data (`data/transactions.csv`)
2. Perform EDA and save 5 plots to `plots/`
3. Train 4 models, evaluate, tune thresholds, and save 5 more plots to `plots/`

---

## Output Files

### Data
- `data/transactions.csv` — Generated synthetic dataset

### EDA Plots
| Plot | Description |
|---|---|
| `plots/class_distribution.png` | Pie + bar chart of fraud vs. legitimate |
| `plots/amount_distribution.png` | Amount histograms (log scale) by class |
| `plots/correlation_heatmap.png` | Top 10 features correlated with fraud |
| `plots/feature_distributions.png` | KDE plots of V1, V4, V14, V17 by class |
| `plots/time_analysis.png` | Transaction patterns over 48-hour window |

### Model Evaluation Plots
| Plot | Description |
|---|---|
| `plots/roc_curves.png` | ROC curves for all 4 models |
| `plots/precision_recall_curves.png` | PR curves for all 4 models |
| `plots/confusion_matrices.png` | 2x2 grid of confusion matrices |
| `plots/feature_importance.png` | Top 15 features from best tree model |
| `plots/model_comparison.png` | F1, ROC-AUC, PR-AUC bar chart |

---

## Limitations

1. **Synthetic data** — Real fraud data has more complex, subtle patterns
2. **No temporal validation** — We use random split, not time-based split
3. **No concept drift** — Fraud patterns are static; real fraud evolves
4. **No feature engineering** — Real projects derive features from raw transaction logs
5. **Single-point evaluation** — No cross-validation performed

---

## Future Improvements

- [ ] Use the real [Kaggle Credit Card Fraud Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud) (284,807 transactions)
- [ ] Implement a **deep learning autoencoder** for unsupervised anomaly detection
- [ ] Add **temporal validation** (train on past, test on future)
- [ ] Build a **real-time scoring API** with Flask/FastAPI
- [ ] Implement **cost-sensitive learning** (assign different costs to FP vs FN)
- [ ] Add **SHAP values** for model explainability
- [ ] Handle **concept drift** with online learning

---

## Tech Stack

- **Python 3.9+**
- **pandas** — Data manipulation
- **NumPy** — Numerical operations
- **scikit-learn** — ML models & evaluation
- **imbalanced-learn** — SMOTE oversampling
- **matplotlib** — Visualization
- **seaborn** — Statistical plots

---

## Author

**Rudra Lakhani**  
B.Tech AI & Data Science

---

*This project was built as a portfolio piece demonstrating practical ML skills in handling imbalanced classification, model comparison, and threshold optimization.*
