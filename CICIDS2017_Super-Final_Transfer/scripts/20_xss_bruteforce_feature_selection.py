import json
import time
from pathlib import Path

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
    confusion_matrix,
)
from xgboost import XGBClassifier


# ==============================================================
# STEP 20 — XSS VS BRUTE FORCE FEATURE SELECTION
# ==============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = PROJECT_ROOT / "data" / "cleaned" / "train.parquet"
TEST_FILE = PROJECT_ROOT / "data" / "cleaned" / "test.parquet"

FEATURE_FILE = (
    PROJECT_ROOT
    / "reports"
    / "targeted_xss"
    / "xss_bruteforce_feature_importance.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports" / "targeted_xss" / "feature_selection"
MODEL_DIR = PROJECT_ROOT / "models" / "targeted_xss" / "feature_selection"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 70)
print("STEP 20 — XSS VS BRUTE FORCE FEATURE SELECTION")
print("=" * 70)

print(f"Project root : {PROJECT_ROOT}")
print(f"Train file   : {TRAIN_FILE}")
print(f"Test file    : {TEST_FILE}")
print(f"Feature file : {FEATURE_FILE}")


# --------------------------------------------------------------
# 1. Read data
# --------------------------------------------------------------

print("\nReading training data...")
train = pd.read_parquet(TRAIN_FILE)

print("Reading testing data...")
test = pd.read_parquet(TEST_FILE)

print(f"Original training shape: {train.shape}")
print(f"Original testing shape : {test.shape}")


# --------------------------------------------------------------
# 2. Keep only XSS and Brute Force
# --------------------------------------------------------------

TARGET_CLASSES = [
    "Web Attack - Brute Force",
    "Web Attack - XSS",
]

print("\nFiltering target classes...")

train = train[train["Label"].isin(TARGET_CLASSES)].copy()
test = test[test["Label"].isin(TARGET_CLASSES)].copy()

print("\nTraining:")
print(train["Label"].value_counts())

print("\nTesting:")
print(test["Label"].value_counts())


# --------------------------------------------------------------
# 3. Separate X and y
# --------------------------------------------------------------

X_train = train.drop(columns=["Label"])
y_train = train["Label"]

X_test = test.drop(columns=["Label"])
y_test = test["Label"]


# --------------------------------------------------------------
# 4. Convert features to numeric
# --------------------------------------------------------------

print("\nConverting features to numeric...")

X_train = X_train.apply(pd.to_numeric, errors="coerce")
X_test = X_test.apply(pd.to_numeric, errors="coerce")

X_train = X_train.replace([np.inf, -np.inf], np.nan)
X_test = X_test.replace([np.inf, -np.inf], np.nan)

# Use training medians for both datasets
medians = X_train.median(numeric_only=True)

X_train = X_train.fillna(medians)
X_test = X_test.fillna(medians)

X_train = X_train.fillna(0)
X_test = X_test.fillna(0)


# --------------------------------------------------------------
# 5. Encode labels
# --------------------------------------------------------------

encoder = LabelEncoder()

y_train_encoded = encoder.fit_transform(y_train)
y_test_encoded = encoder.transform(y_test)

print("\nEncoded classes:")

for i, cls in enumerate(encoder.classes_):
    print(f"{i} -> {cls}")


# --------------------------------------------------------------
# 6. Read feature ranking
# --------------------------------------------------------------

print("\nReading Step 19 feature ranking...")

feature_df = pd.read_csv(FEATURE_FILE)

ranked_features = feature_df["feature"].tolist()

# Make sure all ranked features exist
ranked_features = [
    feature
    for feature in ranked_features
    if feature in X_train.columns
]

print(f"Ranked features available: {len(ranked_features)}")


# --------------------------------------------------------------
# 7. Define experiments
# --------------------------------------------------------------

experiments = {
    "all_63_features": X_train.columns.tolist(),
    "top_20_features": ranked_features[:20],
    "top_10_features": ranked_features[:10],
}


# --------------------------------------------------------------
# 8. XGBoost configuration
# --------------------------------------------------------------

def create_model():

    return XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=1.0,
        colsample_bytree=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )


# --------------------------------------------------------------
# 9. Run experiments
# --------------------------------------------------------------

results = []

for experiment_name, features in experiments.items():

    print("\n" + "=" * 70)
    print(f"EXPERIMENT: {experiment_name}")
    print("=" * 70)

    print(f"Number of features: {len(features)}")

    Xtr = X_train[features].astype(np.float32)
    Xte = X_test[features].astype(np.float32)

    model = create_model()

    print("\nTraining XGBoost...")

    start = time.perf_counter()

    model.fit(
        Xtr,
        y_train_encoded,
    )

    training_time = time.perf_counter() - start

    print(
        f"Training completed in "
        f"{training_time:.2f} seconds"
    )

    # ----------------------------------------------------------
    # Prediction
    # ----------------------------------------------------------

    start = time.perf_counter()

    predictions = model.predict(Xte)
    probabilities = model.predict_proba(Xte)[:, 1]

    inference_time = time.perf_counter() - start

    # ----------------------------------------------------------
    # Metrics
    # ----------------------------------------------------------

    accuracy = accuracy_score(
        y_test_encoded,
        predictions
    )

    precision = precision_score(
        y_test_encoded,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_test_encoded,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_test_encoded,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test_encoded,
        probabilities
    )

    pr_auc = average_precision_score(
        y_test_encoded,
        probabilities
    )

    cm = confusion_matrix(
        y_test_encoded,
        predictions
    )

    print("\nRESULTS")
    print("-" * 70)

    print(f"Features   : {len(features)}")
    print(f"Accuracy   : {accuracy:.6f}")
    print(f"Precision  : {precision:.6f}")
    print(f"Recall     : {recall:.6f}")
    print(f"F1-score   : {f1:.6f}")
    print(f"ROC-AUC    : {roc_auc:.6f}")
    print(f"PR-AUC     : {pr_auc:.6f}")
    print(f"Train time : {training_time:.2f} sec")
    print(f"Inference  : {inference_time:.4f} sec")

    print("\nConfusion Matrix")
    print(cm)

    # ----------------------------------------------------------
    # Save confusion matrix
    # ----------------------------------------------------------

    cm_df = pd.DataFrame(
        cm,
        index=[
            "Actual Brute Force",
            "Actual XSS"
        ],
        columns=[
            "Predicted Brute Force",
            "Predicted XSS"
        ],
    )

    cm_file = (
        REPORT_DIR
        / f"{experiment_name}_confusion_matrix.csv"
    )

    cm_df.to_csv(cm_file)

    # ----------------------------------------------------------
    # Save model
    # ----------------------------------------------------------

    model_file = (
        MODEL_DIR
        / f"{experiment_name}.joblib"
    )

    import joblib

    joblib.dump(model, model_file)

    # ----------------------------------------------------------
    # Store results
    # ----------------------------------------------------------

    results.append({
        "experiment": experiment_name,
        "number_of_features": len(features),
        "training_rows": len(Xtr),
        "testing_rows": len(Xte),
        "training_time_seconds": training_time,
        "inference_time_seconds": inference_time,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "model_file": str(model_file),
    })


# --------------------------------------------------------------
# 10. Save comparison
# --------------------------------------------------------------

results_df = pd.DataFrame(results)

comparison_file = (
    REPORT_DIR
    / "xss_bruteforce_feature_selection_comparison.csv"
)

results_df.to_csv(
    comparison_file,
    index=False
)

print("\n" + "=" * 70)
print("FEATURE SELECTION COMPARISON")
print("=" * 70)

print(
    results_df[
        [
            "experiment",
            "number_of_features",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "roc_auc",
            "pr_auc",
        ]
    ].to_string(index=False)
)


# --------------------------------------------------------------
# 11. Identify best experiment
# --------------------------------------------------------------

best_row = results_df.loc[
    results_df["f1_score"].idxmax()
]

summary = {
    "experiment": "XSS vs Web Attack - Brute Force feature selection",
    "target_classes": TARGET_CLASSES,
    "random_state": 42,
    "feature_sets_tested": {
        name: len(features)
        for name, features in experiments.items()
    },
    "best_by_f1": {
        "experiment": best_row["experiment"],
        "number_of_features": int(
            best_row["number_of_features"]
        ),
        "accuracy": float(best_row["accuracy"]),
        "precision": float(best_row["precision"]),
        "recall": float(best_row["recall"]),
        "f1_score": float(best_row["f1_score"]),
        "roc_auc": float(best_row["roc_auc"]),
        "pr_auc": float(best_row["pr_auc"]),
    },
}


summary_file = (
    REPORT_DIR
    / "xss_bruteforce_feature_selection_summary.json"
)

with open(summary_file, "w") as f:
    json.dump(summary, f, indent=4)


# --------------------------------------------------------------
# 12. Final validation
# --------------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL VALIDATION")
print("=" * 70)

checks = [
    (
        "Comparison report exists",
        comparison_file.exists()
    ),
    (
        "Summary JSON exists",
        summary_file.exists()
    ),
    (
        "Three experiments completed",
        len(results_df) == 3
    ),
    (
        "All 63-feature baseline completed",
        "all_63_features"
        in results_df["experiment"].values
    ),
    (
        "Top 20 experiment completed",
        "top_20_features"
        in results_df["experiment"].values
    ),
    (
        "Top 10 experiment completed",
        "top_10_features"
        in results_df["experiment"].values
    ),
]

for name, result in checks:

    status = "PASS" if result else "FAIL"

    print(f"{status} | {name}")


print("\n" + "=" * 70)
print("STEP 20 COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"\nComparison : {comparison_file}")
print(f"Summary    : {summary_file}")