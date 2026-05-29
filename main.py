"""
main.py - Credit Card Fraud Detection Pipeline
================================================
This is the main entry point that runs the entire fraud detection pipeline:
1. Generate synthetic transaction data
2. Perform Exploratory Data Analysis (EDA)
3. Train and evaluate multiple ML models

Author: Rudra Lakhani
Project: Credit Card Fraud Detection using ML

Run this file to execute the complete pipeline:
    python main.py
"""

import os
import sys
import time

# Add project root to path so we can import our modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def print_header():
    """Print a nice project header."""
    print()
    print("#" * 60)
    print("#" + " " * 58 + "#")
    print("#    CREDIT CARD FRAUD DETECTION USING MACHINE LEARNING    #")
    print("#" + " " * 58 + "#")
    print("#" * 60)
    print()
    print("  Author:  Rudra Lakhani")
    print("  Tech:    Python, Scikit-learn, SMOTE, Isolation Forest")
    print("  Goal:    Detect fraudulent credit card transactions")
    print()


def run_step(step_num, step_name, func):
    """Run a pipeline step with timing and formatting."""
    print()
    print("*" * 60)
    print(f"  STEP {step_num}: {step_name}")
    print("*" * 60)
    
    start_time = time.time()
    result = func()
    elapsed = time.time() - start_time
    
    print(f"\n  [Step {step_num} completed in {elapsed:.2f} seconds]")
    return result


def main():
    """Run the complete Credit Card Fraud Detection pipeline."""
    print_header()
    
    pipeline_start = time.time()
    
    # ---- STEP 1: Generate Data ----
    from data.generate_data import main as generate_data
    run_step(1, "GENERATING SYNTHETIC TRANSACTION DATA", generate_data)
    
    # ---- STEP 2: Exploratory Data Analysis ----
    from eda import main as run_eda
    run_step(2, "EXPLORATORY DATA ANALYSIS", run_eda)
    
    # ---- STEP 3: Model Training & Evaluation ----
    from train_model import main as train_models
    results = run_step(3, "MODEL TRAINING & EVALUATION", train_models)
    
    # ---- Pipeline Complete ----
    total_time = time.time() - pipeline_start
    
    print()
    print("#" * 60)
    print("#" + " " * 58 + "#")
    print("#              PIPELINE COMPLETE!                          #")
    print("#" + " " * 58 + "#")
    print("#" * 60)
    print()
    print(f"  Total execution time: {total_time:.2f} seconds")
    print()
    print("  Output files:")
    print("  - data/transactions.csv     (synthetic dataset)")
    print("  - plots/class_distribution.png")
    print("  - plots/amount_distribution.png")
    print("  - plots/correlation_heatmap.png")
    print("  - plots/feature_distributions.png")
    print("  - plots/time_analysis.png")
    print("  - plots/roc_curves.png")
    print("  - plots/precision_recall_curves.png")
    print("  - plots/confusion_matrices.png")
    print("  - plots/feature_importance.png")
    print("  - plots/model_comparison.png")
    print()
    print("  Thanks for checking out this project!")
    print()


if __name__ == "__main__":
    main()
