"""
generate_data.py - Synthetic Credit Card Transaction Data Generator
===================================================================
Generates a realistic synthetic dataset mimicking the Kaggle Credit Card
Fraud Detection dataset. The data includes:
  - Time: seconds elapsed in a 48-hour window
  - V1-V28: anonymized PCA-transformed features
  - Amount: transaction amount in dollars
  - Class: 0 = legitimate, 1 = fraudulent

The fraud rate is set to ~2%, matching real-world imbalance.

Author: Rudra Lakhani
"""

import os
import numpy as np
import pandas as pd


def main():
    """
    Generate synthetic credit card transaction data and save to CSV.

    Returns:
        pd.DataFrame: The generated transaction dataset.
    """
    # Set seed for reproducibility
    np.random.seed(42)

    # ----- Configuration -----
    n_total = 5000
    fraud_rate = 0.02
    n_fraud = int(n_total * fraud_rate)   # ~100
    n_legit = n_total - n_fraud           # ~4900

    print(f"  Generating {n_total} synthetic transactions...")
    print(f"  Target fraud rate: {fraud_rate * 100:.1f}%")
    print()

    # ----- Time Feature -----
    # Legitimate: uniformly distributed over 48 hours (0 to 172800 seconds)
    time_legit = np.random.randint(0, 172800, size=n_legit)

    # Fraud: clustered around "night hours" (1 AM - 5 AM pattern)
    # In a 48-hour window, night hours roughly map to:
    #   Day 1: 3600 (1AM) to 18000 (5AM)
    #   Day 2: 90000 (1AM+24h) to 104400 (5AM+24h)
    # We mix some random times too so it's not perfectly separable
    n_fraud_night1 = n_fraud // 3
    n_fraud_night2 = n_fraud // 3
    n_fraud_random = n_fraud - n_fraud_night1 - n_fraud_night2

    time_fraud_night1 = np.random.normal(10800, 3600, size=n_fraud_night1).astype(int)
    time_fraud_night2 = np.random.normal(97200, 3600, size=n_fraud_night2).astype(int)
    time_fraud_random = np.random.randint(0, 172800, size=n_fraud_random)

    time_fraud = np.concatenate([time_fraud_night1, time_fraud_night2, time_fraud_random])
    time_fraud = np.clip(time_fraud, 0, 172800)

    # ----- V1-V28 Features (PCA-like anonymous features) -----
    # Key discriminative features and their fraud shifts
    # NOTE: Shifts are moderate (not extreme) to create realistic overlap
    # between fraud and legit classes. This prevents trivially perfect metrics.
    fraud_shifts = {
        'V1': -0.8,
        'V2': 0.1,
        'V3': -0.6,
        'V4': 0.9,
        'V5': -0.15,
        'V6': -0.1,
        'V7': -0.1,
        'V8': 0.1,
        'V9': -0.2,
        'V10': -1.0,
        'V11': 0.15,
        'V12': -0.8,
        'V13': 0.05,
        'V14': -1.2,
        'V15': 0.1,
        'V16': -0.15,
        'V17': -0.8,
        'V18': -0.1,
        'V19': 0.1,
        'V20': -0.1,
        'V21': 0.1,
        'V22': -0.05,
        'V23': 0.08,
        'V24': 0.05,
        'V25': -0.08,
        'V26': 0.08,
        'V27': 0.15,
        'V28': -0.08,
    }

    # Standard deviations for each feature (slight variation to be realistic)
    np.random.seed(42)
    feature_stds = {}
    for i in range(1, 29):
        # Legit std close to 1, fraud std slightly larger for key features
        feature_stds[f'V{i}'] = 1.0 + np.random.uniform(-0.2, 0.2)

    # Generate legitimate transaction features
    v_legit = {}
    for i in range(1, 29):
        feat = f'V{i}'
        # Legitimate: centered near 0 with std ~1
        small_mean_shift = np.random.uniform(-0.1, 0.1)
        v_legit[feat] = np.random.normal(small_mean_shift, feature_stds[feat], size=n_legit)

    # Generate fraudulent transaction features
    v_fraud = {}
    for i in range(1, 29):
        feat = f'V{i}'
        shift = fraud_shifts[feat]
        # Fraud features are shifted + slightly higher variance for key features
        fraud_std = feature_stds[feat]
        if abs(shift) > 0.5:
            fraud_std *= 1.8  # More variance in discriminative features for realistic overlap
        v_fraud[feat] = np.random.normal(shift, fraud_std, size=n_fraud)

    # ----- Amount Feature -----
    # Legitimate: lognormal with moderate amounts
    amount_legit = np.random.lognormal(mean=3.0, sigma=1.2, size=n_legit)
    amount_legit = np.clip(amount_legit, 0.01, 25000)
    amount_legit = np.round(amount_legit, 2)

    # Fraud: lognormal with higher amounts on average
    amount_fraud = np.random.lognormal(mean=4.5, sigma=1.8, size=n_fraud)
    amount_fraud = np.clip(amount_fraud, 0.01, 25000)
    amount_fraud = np.round(amount_fraud, 2)

    # ----- Build DataFrames -----
    # Legitimate transactions
    legit_data = {'Time': time_legit}
    for i in range(1, 29):
        legit_data[f'V{i}'] = v_legit[f'V{i}']
    legit_data['Amount'] = amount_legit
    legit_data['Class'] = 0
    df_legit = pd.DataFrame(legit_data)

    # Fraudulent transactions
    fraud_data = {'Time': time_fraud}
    for i in range(1, 29):
        fraud_data[f'V{i}'] = v_fraud[f'V{i}']
    fraud_data['Amount'] = amount_fraud
    fraud_data['Class'] = 1
    df_fraud = pd.DataFrame(fraud_data)

    # Combine, shuffle, and reset index
    df = pd.concat([df_legit, df_fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # ----- Save to CSV -----
    # Use os.path for cross-platform paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, "transactions.csv")
    df.to_csv(output_path, index=False, encoding="utf-8")

    # ----- Print Summary -----
    n_fraud_actual = df['Class'].sum()
    n_legit_actual = len(df) - n_fraud_actual
    fraud_pct = (n_fraud_actual / len(df)) * 100

    print("  Dataset Summary:")
    print(f"  - Total transactions:      {len(df):,}")
    print(f"  - Legitimate transactions:  {n_legit_actual:,} ({100 - fraud_pct:.2f}%)")
    print(f"  - Fraudulent transactions:  {n_fraud_actual:,} ({fraud_pct:.2f}%)")
    print(f"  - Number of features:       {len(df.columns) - 1}")
    print(f"  - Amount range (legit):     ${amount_legit.min():.2f} - ${amount_legit.max():.2f}")
    print(f"  - Amount range (fraud):     ${amount_fraud.min():.2f} - ${amount_fraud.max():.2f}")
    print(f"  - Saved to: {output_path}")

    return df


if __name__ == "__main__":
    main()
