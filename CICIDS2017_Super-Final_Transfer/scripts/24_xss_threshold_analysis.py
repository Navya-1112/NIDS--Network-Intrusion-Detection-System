import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


# ============================================================
# STEP 24 — XGBOOST THRESHOLD ANALYSIS
# ============================================================

PROJECT_ROOT = Path("D:/Navya/ResearchPaper_Versions/CICIDS2017_DRDO_Final_Transfer")

TRAIN_FILE = PROJECT_ROOT / "data/cleaned/train.parquet"
TEST_FILE = PROJECT_ROOT / "data/cleaned/test.parquet"

MODEL_FILE = (
    PROJECT_ROOT
    / "models/targeted_xss/xgboost_xss_bruteforce.joblib"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports/targeted_xss/threshold_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_FILE = OUTPUT_DIR / "xss_threshold_results.csv"
SUMMARY_FILE = OUTPUT_DIR / "xss_threshold_summary.json"
CONFUSION_FILE = OUTPUT_DIR / "xss_threshold_confusion_matrices.csv"


CLASS_0 = "Web Attack - Brute Force"
CLASS_1 = "Web Attack - XSS"

THRESHOLDS = [
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
]


print("=" * 70)
print("STEP 24 — XGBOOST THRESHOLD ANALYSIS")
print("=" * 70)

print(f"Project root : {PROJECT_ROOT}")
print(f"Train file   : {TRAIN_FILE}")
print(f"Test file    : {TEST_FILE}")
print(f"Model file   : {MODEL_FILE}")
print(f"Output dir   : {OUTPUT_DIR}")


# ============================================================
# CHECK FILES
# ============================================================

print("\nChecking required files...")

required_files = [
    TRAIN_FILE,
    TEST_FILE,
    MODEL_FILE,
]

for file in required_files:
    if file.exists():
        print(f"PASS | {file.name}")
    else:
        raise FileNotFoundError(f"Missing required file: {file}")


# ============================================================
# READ DATA
# ============================================================

print("\nReading training data...")
train_df = pd.read_parquet(TRAIN_FILE)

print("Reading testing data...")
test_df = pd.read_parquet(TEST_FILE)

print(f"Training shape: {train_df.shape}")
print(f"Testing shape : {test_df.shape}")


# ============================================================
# FILTER XSS AND BRUTE FORCE
# ============================================================

print("\nFiltering target classes...")

train_target = train_df[
    train_df["Label"].isin([CLASS_0, CLASS_1])
].copy()

test_target = test_df[
    test_df["Label"].isin([CLASS_0, CLASS_1])
].copy()

print("\nTraining distribution:")
print(train_target["Label"].value_counts())

print("\nTesting distribution:")
print(test_target["Label"].value_counts())


# ============================================================
# PREPARE FEATURES
# ============================================================

feature_columns = [
    col for col in train_target.columns
    if col != "Label"
]

print(f"\nNumber of predictor features: {len(feature_columns)}")

X_test = test_target[feature_columns].astype(np.float32)

y_test = (
    test_target["Label"]
    .map({
        CLASS_0: 0,
        CLASS_1: 1
    })
    .astype(int)
    .to_numpy()
)

print(f"X_test shape: {X_test.shape}")
print(f"y_test shape: {y_test.shape}")


# ============================================================
# LOAD MODEL
# ============================================================

print("\nLoading trained XGBoost model...")

model = joblib.load(MODEL_FILE)

print("PASS | Model loaded successfully")


# ============================================================
# PREDICT PROBABILITIES
# ============================================================

print("\nGenerating probability predictions...")

start_time = time.perf_counter()

probabilities = model.predict_proba(X_test)

inference_time = time.perf_counter() - start_time

print(
    f"Inference completed in "
    f"{inference_time:.4f} seconds"
)

# Probability of class 1 = XSS
xss_probability = probabilities[:, 1]


# ============================================================
# THRESHOLD-INDEPENDENT METRICS
# ============================================================

roc_auc = roc_auc_score(
    y_test,
    xss_probability
)

pr_auc = average_precision_score(
    y_test,
    xss_probability
)

print(f"ROC-AUC : {roc_auc:.6f}")
print(f"PR-AUC  : {pr_auc:.6f}")


# ============================================================
# THRESHOLD ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("THRESHOLD ANALYSIS")
print("=" * 70)

results = []
confusion_results = []

for threshold in THRESHOLDS:

    # Predict XSS when probability >= threshold
    y_pred = (
        xss_probability >= threshold
    ).astype(int)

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

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    results.append({
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    })

    confusion_results.append({
        "threshold": threshold,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    })

    print(
        f"Threshold={threshold:.2f} | "
        f"Accuracy={accuracy:.4f} | "
        f"Precision={precision:.4f} | "
        f"Recall={recall:.4f} | "
        f"F1={f1:.4f}"
    )


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

confusion_df = pd.DataFrame(confusion_results)

results_df.to_csv(
    RESULTS_FILE,
    index=False
)

confusion_df.to_csv(
    CONFUSION_FILE,
    index=False
)

print("\nSaved threshold results:")
print(RESULTS_FILE)

print("Saved confusion matrices:")
print(CONFUSION_FILE)


# ============================================================
# FIND BEST THRESHOLDS
# ============================================================

best_f1_row = results_df.loc[
    results_df["f1_score"].idxmax()
]

best_recall_row = results_df.loc[
    results_df["recall"].idxmax()
]

best_precision_row = results_df.loc[
    results_df["precision"].idxmax()
]


# ============================================================
# DEFAULT 0.50 RESULT
# ============================================================

default_row = results_df[
    results_df["threshold"] == 0.50
].iloc[0]


# ============================================================
# SUMMARY
# ============================================================

summary = {
    "experiment": "XGBoost threshold analysis for XSS vs Web Attack - Brute Force",

    "target_classes": [
        CLASS_0,
        CLASS_1
    ],

    "positive_class": CLASS_1,

    "number_of_test_samples": int(len(y_test)),

    "roc_auc": float(roc_auc),

    "pr_auc": float(pr_auc),

    "thresholds_tested": THRESHOLDS,

    "default_threshold_0_50": {
        "accuracy": float(default_row["accuracy"]),
        "precision": float(default_row["precision"]),
        "recall": float(default_row["recall"]),
        "f1_score": float(default_row["f1_score"]),
    },

    "best_f1": {
        "threshold": float(best_f1_row["threshold"]),
        "accuracy": float(best_f1_row["accuracy"]),
        "precision": float(best_f1_row["precision"]),
        "recall": float(best_f1_row["recall"]),
        "f1_score": float(best_f1_row["f1_score"]),
    },

    "best_recall": {
        "threshold": float(best_recall_row["threshold"]),
        "accuracy": float(best_recall_row["accuracy"]),
        "precision": float(best_recall_row["precision"]),
        "recall": float(best_recall_row["recall"]),
        "f1_score": float(best_recall_row["f1_score"]),
    },

    "best_precision": {
        "threshold": float(best_precision_row["threshold"]),
        "accuracy": float(best_precision_row["accuracy"]),
        "precision": float(best_precision_row["precision"]),
        "recall": float(best_precision_row["recall"]),
        "f1_score": float(best_precision_row["f1_score"]),
    },
}

with open(
    SUMMARY_FILE,
    "w"
) as f:
    json.dump(
        summary,
        f,
        indent=4
    )


# ============================================================
# PRINT FINAL RESULTS
# ============================================================

print("\n" + "=" * 70)
print("STEP 24 RESULTS")
print("=" * 70)

print("\nDefault threshold = 0.50")
print(
    f"Accuracy  : {default_row['accuracy']:.6f}"
)
print(
    f"Precision : {default_row['precision']:.6f}"
)
print(
    f"Recall    : {default_row['recall']:.6f}"
)
print(
    f"F1-score  : {default_row['f1_score']:.6f}"
)

print("\nBest threshold by F1")
print(
    f"Threshold : {best_f1_row['threshold']:.2f}"
)
print(
    f"Precision : {best_f1_row['precision']:.6f}"
)
print(
    f"Recall    : {best_f1_row['recall']:.6f}"
)
print(
    f"F1-score  : {best_f1_row['f1_score']:.6f}"
)

print("\nBest threshold by Recall")
print(
    f"Threshold : {best_recall_row['threshold']:.2f}"
)
print(
    f"Precision : {best_recall_row['precision']:.6f}"
)
print(
    f"Recall    : {best_recall_row['recall']:.6f}"
)
print(
    f"F1-score  : {best_recall_row['f1_score']:.6f}"
)

print("\nBest threshold by Precision")
print(
    f"Threshold : {best_precision_row['threshold']:.2f}"
)
print(
    f"Precision : {best_precision_row['precision']:.6f}"
)
print(
    f"Recall    : {best_precision_row['recall']:.6f}"
)
print(
    f"F1-score  : {best_precision_row['f1_score']:.6f}"
)


# ============================================================
# VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL VALIDATION")
print("=" * 70)

checks = [
    (
        "Threshold results exists",
        RESULTS_FILE.exists()
    ),
    (
        "Summary JSON exists",
        SUMMARY_FILE.exists()
    ),
    (
        "Confusion matrix file exists",
        CONFUSION_FILE.exists()
    ),
    (
        "9 thresholds tested",
        len(results_df) == 9
    ),
    (
        "ROC-AUC calculated",
        roc_auc >= 0
    ),
    (
        "PR-AUC calculated",
        pr_auc >= 0
    ),
]

for message, passed in checks:
    if passed:
        print(f"PASS | {message}")
    else:
        print(f"FAIL | {message}")
        raise RuntimeError(message)


print("\n" + "=" * 70)
print("STEP 24 COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"\nResults : {RESULTS_FILE}")
print(f"Summary : {SUMMARY_FILE}")
print(f"Confusion matrices : {CONFUSION_FILE}")