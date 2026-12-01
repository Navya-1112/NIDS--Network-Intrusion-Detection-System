from pathlib import Path
import joblib
import os
import time
import json
import argparse
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from xgboost import XGBClassifier


# ============================================================
# STEP 21 — DIFFICULT CLASS-PAIR COMPARISON
# ============================================================

PROJECT_ROOT= str(Path(__file__).resolve().parent.parent)

TRAIN_FILE = os.path.join(
    PROJECT_ROOT,
    "data/cleaned/train.parquet"
)

TEST_FILE = os.path.join(
    PROJECT_ROOT,
    "data/cleaned/test.parquet"
)

REPORT_DIR = os.path.join(
    PROJECT_ROOT,
    "reports/targeted_xss/pair_comparison"
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "models/targeted_xss/pair_comparison"
)

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

RANDOM_STATE = 42


# ============================================================
# PAIRS
# ============================================================

PAIRS = {
    "xss_vs_bruteforce": (
        "Web Attack - Brute Force",
        "Web Attack - XSS"
    ),

    "dos_hulk_vs_goldeneye": (
        "DoS Hulk",
        "DoS GoldenEye"
    ),

    "bot_vs_benign": (
        "Benign",
        "Bot"
    ),

    "portscan_vs_dos_hulk": (
        "PortScan",
        "DoS Hulk"
    )
}


# ============================================================
# SPECIAL SAMPLING RULE
# ============================================================

# Bot vs Benign is extremely imbalanced.
#
# Instead of using 1.58 million Benign rows, we use:
#
# ALL Bot training samples
# +
# 10,000 randomly selected Benign training samples
#
# The test set remains completely unchanged.
#
BENIGN_SAMPLE_SIZE = 10000


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("STEP 21 — DIFFICULT CLASS-PAIR COMPARISON")
print("=" * 70)

print(f"Project root : {PROJECT_ROOT}")
print(f"Train file   : {TRAIN_FILE}")
print(f"Test file    : {TEST_FILE}")

print("\nReading training data...")
train_df = pd.read_parquet(TRAIN_FILE)

print("Reading testing data...")
test_df = pd.read_parquet(TEST_FILE)

print(f"Training shape: {train_df.shape}")
print(f"Testing shape : {test_df.shape}")

LABEL_COLUMN = "Label"

feature_columns = [
    c for c in train_df.columns
    if c != LABEL_COLUMN
]

print(f"\nNumber of predictor features: {len(feature_columns)}")


# ============================================================
# MODEL FUNCTION
# ============================================================

def run_pair(pair_name, class_a, class_b):

    print("\n" + "=" * 70)
    print(f"PAIR — {pair_name}")
    print("=" * 70)

    print(f"Class 0 candidate: {class_a}")
    print(f"Class 1 candidate: {class_b}")

    # --------------------------------------------------------
    # FILTER CLASSES
    # --------------------------------------------------------

    train_pair = train_df[
        train_df[LABEL_COLUMN].isin([class_a, class_b])
    ].copy()

    test_pair = test_df[
        test_df[LABEL_COLUMN].isin([class_a, class_b])
    ].copy()

    # --------------------------------------------------------
    # SPECIAL HANDLING FOR BOT VS BENIGN
    # --------------------------------------------------------

    if pair_name == "bot_vs_benign":

        print("\nSpecial handling for severe class imbalance.")
        print(
            f"Using ALL '{class_b}' samples and "
            f"{BENIGN_SAMPLE_SIZE:,} '{class_a}' samples."
        )

        class_a_df = train_pair[
            train_pair[LABEL_COLUMN] == class_a
        ]

        class_b_df = train_pair[
            train_pair[LABEL_COLUMN] == class_b
        ]

        print(
            f"Available {class_a} training rows: "
            f"{len(class_a_df):,}"
        )

        print(
            f"Available {class_b} training rows: "
            f"{len(class_b_df):,}"
        )

        sample_size = min(
            BENIGN_SAMPLE_SIZE,
            len(class_a_df)
        )

        class_a_sample = class_a_df.sample(
            n=sample_size,
            random_state=RANDOM_STATE
        )

        train_pair = pd.concat(
            [class_a_sample, class_b_df],
            ignore_index=True
        )

        train_pair = train_pair.sample(
            frac=1,
            random_state=RANDOM_STATE
        ).reset_index(drop=True)

        print("\nAfter controlled sampling:")
        print(
            train_pair[LABEL_COLUMN]
            .value_counts()
            .to_string()
        )

    else:

        print("\nTraining class distribution:")
        print(
            train_pair[LABEL_COLUMN]
            .value_counts()
            .to_string()
        )

    print("\nTesting class distribution:")
    print(
        test_pair[LABEL_COLUMN]
        .value_counts()
        .to_string()
    )

    # --------------------------------------------------------
    # X / Y
    # --------------------------------------------------------

    X_train = train_pair[feature_columns].copy()
    X_test = test_pair[feature_columns].copy()

    y_train_text = train_pair[LABEL_COLUMN]
    y_test_text = test_pair[LABEL_COLUMN]

    # Convert to numeric
    X_train = X_train.apply(
        pd.to_numeric,
        errors="coerce"
    ).fillna(0)

    X_test = X_test.apply(
        pd.to_numeric,
        errors="coerce"
    ).fillna(0)

    X_train = X_train.replace(
        [np.inf, -np.inf],
        0
    )

    X_test = X_test.replace(
        [np.inf, -np.inf],
        0
    )

    X_train = X_train.astype(np.float32)
    X_test = X_test.astype(np.float32)

    # --------------------------------------------------------
    # LABEL ENCODING
    # --------------------------------------------------------

    encoder = LabelEncoder()

    y_train = encoder.fit_transform(
        y_train_text
    )

    y_test = encoder.transform(
        y_test_text
    )

    print("\nEncoded classes:")

    for i, label in enumerate(encoder.classes_):
        print(f"{i} -> {label}")

    print(
        f"\nX_train shape: {X_train.shape}"
    )

    print(
        f"X_test shape : {X_test.shape}"
    )

    # --------------------------------------------------------
    # XGBOOST
    # --------------------------------------------------------

    print("\nCreating XGBoost model...")

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=2,
        tree_method="hist"
    )

    # --------------------------------------------------------
    # TRAINING
    # --------------------------------------------------------

    print("\nTRAINING")
    print("-" * 70)

    start = time.perf_counter()

    model.fit(
        X_train,
        y_train
    )

    training_time = time.perf_counter() - start

    print(
        f"Training completed in "
        f"{training_time:.2f} seconds "
        f"({training_time / 60:.2f} minutes)"
    )

    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    print("\nTEST INFERENCE")
    print("-" * 70)

    start = time.perf_counter()

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    inference_time = time.perf_counter() - start

    throughput = (
        len(X_test) / inference_time
        if inference_time > 0
        else 0
    )

    print(
        f"Inference completed in "
        f"{inference_time:.4f} seconds"
    )

    print(
        f"Inference throughput: "
        f"{throughput:,.2f} samples/sec"
    )

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        y_prob
    )

    pr_auc = average_precision_score(
        y_test,
        y_prob
    )

    cm = confusion_matrix(
        y_test,
        y_pred
    )

    # --------------------------------------------------------
    # RESULTS
    # --------------------------------------------------------

    print("\nRESULTS")
    print("-" * 70)

    print(f"Accuracy   : {accuracy:.6f}")
    print(f"Precision  : {precision:.6f}")
    print(f"Recall     : {recall:.6f}")
    print(f"F1-score   : {f1:.6f}")
    print(f"ROC-AUC    : {roc_auc:.6f}")
    print(f"PR-AUC     : {pr_auc:.6f}")

    print("\nConfusion Matrix")
    print("----------------")

    print(cm)

    # --------------------------------------------------------
    # SAVE CONFUSION MATRIX
    # --------------------------------------------------------

    cm_df = pd.DataFrame(
        cm,
        index=[
            f"Actual_{encoder.classes_[0]}",
            f"Actual_{encoder.classes_[1]}"
        ],
        columns=[
            f"Predicted_{encoder.classes_[0]}",
            f"Predicted_{encoder.classes_[1]}"
        ]
    )

    cm_file = os.path.join(
        REPORT_DIR,
        f"{pair_name}_confusion_matrix.csv"
    )

    cm_df.to_csv(cm_file)

    print(
        f"\nSaved confusion matrix: {cm_file}"
    )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    model_file = os.path.join(
        MODEL_DIR,
        f"{pair_name}_xgboost.joblib"
    )

    joblib.dump(
        model,
        model_file
    )

    print(
        f"Saved model: {model_file}"
    )

    return {
        "pair": pair_name,
        "class_0": encoder.classes_[0],
        "class_1": encoder.classes_[1],
        "training_rows": len(X_train),
        "testing_rows": len(X_test),
        "training_time_seconds": training_time,
        "inference_time_seconds": inference_time,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "model_file": model_file,
        "confusion_matrix_file": cm_file
    }


# ============================================================
# RUN EXPERIMENTS
# ============================================================

results = []

for pair_name, (class_a, class_b) in PAIRS.items():

    try:

        result = run_pair(
            pair_name,
            class_a,
            class_b
        )

        results.append(result)

    except Exception as e:

        print("\n" + "=" * 70)
        print(f"ERROR IN PAIR: {pair_name}")
        print("=" * 70)

        print(str(e))

        print(
            "\nContinuing to the next pair..."
        )


# ============================================================
# SAVE SUMMARY
# ============================================================

if results:

    summary_df = pd.DataFrame(results)

    summary_file = os.path.join(
        REPORT_DIR,
        "difficult_class_pair_comparison.csv"
    )

    summary_df.to_csv(
        summary_file,
        index=False
    )

    print("\n" + "=" * 70)
    print("STEP 21 SUMMARY")
    print("=" * 70)

    print(
        summary_df[
            [
                "pair",
                "training_rows",
                "testing_rows",
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "roc_auc",
                "pr_auc"
            ]
        ].to_string(index=False)
    )

    print(
        f"\nSaved summary: {summary_file}"
    )

    # JSON summary
    json_file = os.path.join(
        REPORT_DIR,
        "difficult_class_pair_comparison_summary.json"
    )

    with open(
        json_file,
        "w"
    ) as f:

        json.dump(
            results,
            f,
            indent=4
        )

    print(
        f"Saved JSON summary: {json_file}"
    )


# ============================================================
# FINAL VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL VALIDATION")
print("=" * 70)

if results:
    print(
        f"PASS | Completed {len(results)} pair experiments"
    )

else:
    print(
        "FAIL | No pair experiments completed"
    )

print("\n" + "=" * 70)
print("STEP 21 COMPLETED")
print("=" * 70)
