from pathlib import Path
import argparse
import json
import time
import platform
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

# XGBoost is optional until that model is selected.
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_FILE = PROJECT_ROOT / "data" / "cleaned" / "train.parquet"
TEST_FILE = PROJECT_ROOT / "data" / "cleaned" / "test.parquet"

MODEL_DIR = PROJECT_ROOT / "models" / "binary"
REPORT_DIR = PROJECT_ROOT / "reports" / "binary"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42
BATCH_SIZE = 100_000


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Train a binary CIC-IDS2017 IDS model."
)

parser.add_argument(
    "--model",
    required=True,
    choices=["logistic", "random_forest", "xgboost", "mlp"],
    help="Model to train."
)

args = parser.parse_args()

MODEL_NAME = args.model


# ============================================================
# VALIDATION
# ============================================================

if not TRAIN_FILE.exists():
    raise FileNotFoundError(f"Training file not found: {TRAIN_FILE}")

if not TEST_FILE.exists():
    raise FileNotFoundError(f"Testing file not found: {TEST_FILE}")

if MODEL_NAME == "xgboost" and not XGBOOST_AVAILABLE:
    raise ImportError(
        "\nXGBoost is not installed in this Codespace.\n"
        "Run:\n"
        "    python -m pip install xgboost\n"
        "Then rerun this script.\n"
    )


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("STEP 14 — BINARY IDS TRAINING")
print("=" * 70)

print(f"Project root : {PROJECT_ROOT}")
print(f"Model        : {MODEL_NAME}")
print(f"Train file   : {TRAIN_FILE}")
print(f"Test file    : {TEST_FILE}")

print("\nReading training data...")

train_df = pd.read_parquet(TRAIN_FILE)
test_df = pd.read_parquet(TEST_FILE)

print(f"Training shape: {train_df.shape}")
print(f"Testing shape : {test_df.shape}")


# ============================================================
# BASIC DATA VALIDATION
# ============================================================

print("\nRunning input validation...")

if "Label" not in train_df.columns:
    raise ValueError("Label column missing from training data.")

if "Label" not in test_df.columns:
    raise ValueError("Label column missing from testing data.")

if list(train_df.columns) != list(test_df.columns):
    raise ValueError("Training and testing schemas do not match.")

feature_columns = [
    column for column in train_df.columns
    if column != "Label"
]

print(f"Number of predictor features: {len(feature_columns)}")

if len(feature_columns) != 63:
    raise ValueError(
        f"Expected 63 predictor features, found {len(feature_columns)}."
    )

non_numeric = [
    column
    for column in feature_columns
    if not pd.api.types.is_numeric_dtype(train_df[column])
]

if non_numeric:
    raise ValueError(
        f"Non-numeric predictor features detected: {non_numeric}"
    )

if train_df[feature_columns].isna().any().any():
    raise ValueError("Missing values detected in training predictors.")

if test_df[feature_columns].isna().any().any():
    raise ValueError("Missing values detected in testing predictors.")


# ============================================================
# INFINITE VALUE CHECK
# ============================================================

print("Checking infinite values...")

train_inf = np.isinf(
    train_df[feature_columns].to_numpy(dtype=np.float64)
).sum()

test_inf = np.isinf(
    test_df[feature_columns].to_numpy(dtype=np.float64)
).sum()

if train_inf != 0 or test_inf != 0:
    raise ValueError(
        f"Infinite values detected. Train={train_inf}, Test={test_inf}"
    )


# ============================================================
# CREATE BINARY TARGET
# ============================================================

print("\nCreating binary IDS labels...")

def create_binary_target(labels):
    return np.where(
        labels.astype(str).str.strip().eq("Benign"),
        0,
        1
    ).astype(np.int8)


y_train = create_binary_target(train_df["Label"])
y_test = create_binary_target(test_df["Label"])


# ============================================================
# CLASS DISTRIBUTION
# ============================================================

train_benign = int(np.sum(y_train == 0))
train_attack = int(np.sum(y_train == 1))

test_benign = int(np.sum(y_test == 0))
test_attack = int(np.sum(y_test == 1))

print("\nBinary class distribution")
print("-" * 50)

print(
    f"Training Benign : {train_benign:,} "
    f"({train_benign / len(y_train) * 100:.4f}%)"
)

print(
    f"Training Attack : {train_attack:,} "
    f"({train_attack / len(y_train) * 100:.4f}%)"
)

print()

print(
    f"Testing Benign  : {test_benign:,} "
    f"({test_benign / len(y_test) * 100:.4f}%)"
)

print(
    f"Testing Attack  : {test_attack:,} "
    f"({test_attack / len(y_test) * 100:.4f}%)"
)


# ============================================================
# CONVERT FEATURES
# ============================================================

print("\nConverting feature matrix to float32...")

X_train = train_df[feature_columns].to_numpy(
    dtype=np.float32,
    copy=True
)

X_test = test_df[feature_columns].to_numpy(
    dtype=np.float32,
    copy=True
)

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape : {X_test.shape}")


# ============================================================
# RELEASE DATAFRAME MEMORY
# ============================================================

del train_df
del test_df


# ============================================================
# MODEL
# ============================================================

print("\nCreating model...")

scaler = None

if MODEL_NAME == "logistic":

    print("Using Logistic Regression.")

    scaler = StandardScaler()

    print("Fitting StandardScaler on TRAINING data only...")

    scaler.fit(X_train)

    print("Transforming training data...")
    X_train = scaler.transform(X_train)

    print("Transforming testing data...")
    X_test = scaler.transform(X_test)

    model = LogisticRegression(
        class_weight="balanced",
        solver="saga",
        max_iter=100,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


elif MODEL_NAME == "random_forest":

    print("Using Random Forest.")

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


elif MODEL_NAME == "xgboost":

    print("Using XGBoost.")

    scale_pos_weight = train_benign / train_attack

    print(
        f"XGBoost scale_pos_weight: "
        f"{scale_pos_weight:.6f}"
    )

    model = XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    # Use per-sample weights for the imbalanced binary problem.
    sample_weight = np.where(
        y_train == 0,
        1.0,
        scale_pos_weight
    ).astype(np.float32)


elif MODEL_NAME == "mlp":

    print("Using MLP.")

    print("Fitting StandardScaler on TRAINING data only...")

    scaler = StandardScaler()

    scaler.fit(X_train)

    print("Transforming training data...")
    X_train = scaler.transform(X_train)

    print("Transforming testing data...")
    X_test = scaler.transform(X_test)

    model = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        batch_size=1024,
        learning_rate_init=0.001,
        max_iter=30,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        random_state=RANDOM_STATE,
        verbose=True
    )


# ============================================================
# TRAINING
# ============================================================

print("\n" + "=" * 70)
print("TRAINING")
print("=" * 70)

print(f"Training rows : {X_train.shape[0]:,}")
print(f"Features      : {X_train.shape[1]:,}")
print(f"Model         : {MODEL_NAME}")

training_start = time.perf_counter()

if MODEL_NAME == "xgboost":
    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weight
    )
else:
    model.fit(
        X_train,
        y_train
    )

training_time = time.perf_counter() - training_start

print(
    f"\nTraining completed in "
    f"{training_time:.2f} seconds "
    f"({training_time / 60:.2f} minutes)"
)


# ============================================================
# INFERENCE
# ============================================================

print("\n" + "=" * 70)
print("TEST INFERENCE")
print("=" * 70)

inference_start = time.perf_counter()

y_pred = model.predict(X_test)

inference_time = time.perf_counter() - inference_start

print(
    f"Inference completed in "
    f"{inference_time:.2f} seconds"
)

print(
    f"Inference throughput: "
    f"{len(y_test) / inference_time:,.2f} samples/sec"
)


# ============================================================
# PROBABILITY SCORES
# ============================================================

print("\nCalculating probability scores...")

if hasattr(model, "predict_proba"):
    y_score = model.predict_proba(X_test)[:, 1]
else:
    y_score = None


# ============================================================
# METRICS
# ============================================================

print("\n" + "=" * 70)
print("EVALUATION")
print("=" * 70)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    pos_label=1,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    pos_label=1,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    pos_label=1,
    zero_division=0
)

if y_score is not None:
    roc_auc = roc_auc_score(y_test, y_score)
    pr_auc = average_precision_score(y_test, y_score)
else:
    roc_auc = np.nan
    pr_auc = np.nan


cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

fpr = fp / (fp + tn) if (fp + tn) else 0.0
fnr = fn / (fn + tp) if (fn + tp) else 0.0


print(f"\nAccuracy       : {accuracy:.6f}")
print(f"Precision      : {precision:.6f}")
print(f"Recall         : {recall:.6f}")
print(f"F1-score       : {f1:.6f}")
print(f"ROC-AUC        : {roc_auc:.6f}")
print(f"PR-AUC         : {pr_auc:.6f}")

print("\nConfusion Matrix")
print("----------------")
print(cm)

print("\nConfusion Matrix Interpretation")
print("--------------------------------")
print(f"True Negatives  : {tn:,}")
print(f"False Positives : {fp:,}")
print(f"False Negatives : {fn:,}")
print(f"True Positives  : {tp:,}")

print(f"\nFalse Positive Rate : {fpr:.6f}")
print(f"False Negative Rate : {fnr:.6f}")


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report_dict = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Benign", "Attack"],
    output_dict=True,
    zero_division=0
)

classification_report_df = pd.DataFrame(report_dict).transpose()


# ============================================================
# SAVE MODEL
# ============================================================

print("\nSaving model...")

import joblib

model_path = MODEL_DIR / f"{MODEL_NAME}_binary.joblib"

joblib.dump(
    model,
    model_path
)

print(f"Model saved: {model_path}")


# ============================================================
# SAVE SCALER
# ============================================================

if scaler is not None:

    scaler_path = MODEL_DIR / f"{MODEL_NAME}_scaler.joblib"

    joblib.dump(
        scaler,
        scaler_path
    )

    print(f"Scaler saved: {scaler_path}")


# ============================================================
# SAVE METRICS
# ============================================================

metrics = {
    "experiment": "E1_Binary_Classification",
    "model": MODEL_NAME,

    "python_version": sys.version,
    "platform": platform.platform(),

    "random_state": RANDOM_STATE,

    "train_rows": len(y_train),
    "test_rows": len(y_test),
    "num_features": len(feature_columns),

    "train_benign": train_benign,
    "train_attack": train_attack,
    "test_benign": test_benign,
    "test_attack": test_attack,

    "training_time_seconds": training_time,
    "inference_time_seconds": inference_time,

    "inference_samples_per_second":
        len(y_test) / inference_time,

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

    "false_positive_rate": fpr,
    "false_negative_rate": fnr
}

metrics_path = REPORT_DIR / f"{MODEL_NAME}_metrics.json"

with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(
        metrics,
        f,
        indent=4,
        default=str
    )

print(f"Metrics saved: {metrics_path}")


# ============================================================
# SAVE CLASSIFICATION REPORT
# ============================================================

report_path = REPORT_DIR / f"{MODEL_NAME}_classification_report.csv"

classification_report_df.to_csv(
    report_path
)

print(
    f"Classification report saved: "
    f"{report_path}"
)


# ============================================================
# SAVE CONFUSION MATRIX
# ============================================================

confusion_df = pd.DataFrame(
    cm,
    index=["Actual_Benign", "Actual_Attack"],
    columns=["Predicted_Benign", "Predicted_Attack"]
)

confusion_path = REPORT_DIR / f"{MODEL_NAME}_confusion_matrix.csv"

confusion_df.to_csv(confusion_path)

print(
    f"Confusion matrix saved: "
    f"{confusion_path}"
)


# ============================================================
# SAVE EXPERIMENT SUMMARY
# ============================================================

summary_path = REPORT_DIR / "binary_experiment_summary.csv"

summary_row = pd.DataFrame([metrics])

if summary_path.exists():

    existing = pd.read_csv(summary_path)

    existing = existing[
        existing["model"] != MODEL_NAME
    ]

    final_summary = pd.concat(
        [existing, summary_row],
        ignore_index=True
    )

else:

    final_summary = summary_row

final_summary.to_csv(
    summary_path,
    index=False
)

print(
    f"Experiment summary saved: "
    f"{summary_path}"
)


# ============================================================
# FINAL VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL VALIDATION")
print("=" * 70)

checks = {
    "Training rows unchanged":
        len(y_train) == 1_851_049,

    "Testing rows unchanged":
        len(y_test) == 462_761,

    "63 predictor features":
        len(feature_columns) == 63,

    "No missing training values":
        not np.isnan(X_train).any(),

    "No missing testing values":
        not np.isnan(X_test).any(),

    "Predictions match test rows":
        len(y_pred) == len(y_test),

    "Model file exists":
        model_path.exists(),

    "Metrics file exists":
        metrics_path.exists()
}

all_passed = True

for name, result in checks.items():

    status = "PASS" if result else "FAIL"

    print(f"{status:6} | {name}")

    if not result:
        all_passed = False


if not all_passed:

    raise RuntimeError(
        "One or more final validation checks failed."
    )


print("\n" + "=" * 70)
print("STEP 14 COMPLETED SUCCESSFULLY")
print("=" * 70)
print(f"Model : {MODEL_NAME}")
print(f"Model : {model_path}")
print(f"Report: {metrics_path}")
print(f"Summary: {summary_path}")