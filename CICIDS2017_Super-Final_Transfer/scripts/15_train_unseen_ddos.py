from pathlib import Path
import argparse
import json
import platform
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


# ================================================================
# CONFIGURATION
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_FILE = PROJECT_ROOT / "data" / "unseen_ddos" / "train_unseen_ddos.parquet"
TEST_FILE = PROJECT_ROOT / "data" / "unseen_ddos" / "test_unseen_ddos.parquet"

MODEL_DIR = PROJECT_ROOT / "models" / "unseen_ddos"
REPORT_DIR = PROJECT_ROOT / "reports" / "unseen_ddos"

RANDOM_STATE = 42


# ================================================================
# ARGUMENTS
# ================================================================

parser = argparse.ArgumentParser(
    description="Step 15 - Unseen DDoS Binary IDS Evaluation"
)

parser.add_argument(
    "--model",
    required=True,
    choices=["logistic", "random_forest", "xgboost", "mlp"],
    help="Model to train"
)

args = parser.parse_args()
MODEL_NAME = args.model


# ================================================================
# DIRECTORIES
# ================================================================

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ================================================================
# HEADER
# ================================================================

print("=" * 70)
print("STEP 15 — UNSEEN DDOS BINARY IDS EVALUATION")
print("=" * 70)

print(f"Project root : {PROJECT_ROOT}")
print(f"Model        : {MODEL_NAME}")
print(f"Train file   : {TRAIN_FILE}")
print(f"Test file    : {TEST_FILE}")


# ================================================================
# FILE VALIDATION
# ================================================================

if not TRAIN_FILE.exists():
    raise FileNotFoundError(f"Training file not found: {TRAIN_FILE}")

if not TEST_FILE.exists():
    raise FileNotFoundError(f"Testing file not found: {TEST_FILE}")


# ================================================================
# LOAD DATA
# ================================================================

print("\nReading unseen-DDoS training data...")
train_df = pd.read_parquet(TRAIN_FILE)

print("Reading unseen-DDoS testing data...")
test_df = pd.read_parquet(TEST_FILE)

print(f"Training shape: {train_df.shape}")
print(f"Testing shape : {test_df.shape}")


# ================================================================
# INPUT VALIDATION
# ================================================================

print("\nRunning input validation...")

if "Label" not in train_df.columns:
    raise ValueError("Label column missing from training dataset.")

if "Label" not in test_df.columns:
    raise ValueError("Label column missing from testing dataset.")

if list(train_df.columns) != list(test_df.columns):
    raise ValueError("Training and testing schemas do not match.")

predictor_columns = [
    col for col in train_df.columns
    if col != "Label"
]

print(f"Number of predictor features: {len(predictor_columns)}")

if len(predictor_columns) != 63:
    raise ValueError(
        f"Expected 63 predictor features, found {len(predictor_columns)}."
    )

if train_df[predictor_columns].isna().any().any():
    raise ValueError("Missing values detected in training predictors.")

if test_df[predictor_columns].isna().any().any():
    raise ValueError("Missing values detected in testing predictors.")

print("Checking infinite values...")

train_values = train_df[predictor_columns].to_numpy(dtype=np.float32)
test_values = test_df[predictor_columns].to_numpy(dtype=np.float32)

if not np.isfinite(train_values).all():
    raise ValueError("Infinite or non-finite values detected in training data.")

if not np.isfinite(test_values).all():
    raise ValueError("Infinite or non-finite values detected in testing data.")


# ================================================================
# VERIFY DDOS IS COMPLETELY UNSEEN
# ================================================================

print("\nVerifying unseen DDoS condition...")

train_labels_original = train_df["Label"].astype(str)
test_labels_original = test_df["Label"].astype(str)

if "DDoS" in set(train_labels_original.unique()):
    raise ValueError(
        "INVALID EXPERIMENT: DDoS is present in the unseen-DDoS training data."
    )

if "DDoS" not in set(test_labels_original.unique()):
    raise ValueError(
        "INVALID EXPERIMENT: DDoS is not present in the unseen-DDoS test data."
    )

print("PASS | DDoS is absent from training data.")
print("PASS | DDoS is present in testing data.")


# ================================================================
# BINARY LABEL CREATION
# ================================================================

print("\nCreating binary IDS labels...")

y_train = (train_labels_original != "Benign").astype(np.int8).to_numpy()
y_test = (test_labels_original != "Benign").astype(np.int8).to_numpy()

print("\nBinary class distribution")
print("-" * 50)

train_benign = int((y_train == 0).sum())
train_attack = int((y_train == 1).sum())

test_benign = int((y_test == 0).sum())
test_attack = int((y_test == 1).sum())

print(
    f"Training Benign : {train_benign:,} "
    f"({train_benign / len(y_train) * 100:.4f}%)"
)

print(
    f"Training Attack : {train_attack:,} "
    f"({train_attack / len(y_train) * 100:.4f}%)"
)

print(
    f"Testing Benign  : {test_benign:,} "
    f"({test_benign / len(y_test) * 100:.4f}%)"
)

print(
    f"Testing Attack  : {test_attack:,} "
    f"({test_attack / len(y_test) * 100:.4f}%)"
)

print("\nTesting attack labels:")
print(test_labels_original.value_counts().to_string())


# ================================================================
# FEATURE MATRIX
# ================================================================

print("\nConverting feature matrix to float32...")

X_train = train_values
X_test = test_values

print(f"X_train shape: {X_train.shape}")
print(f"X_test shape : {X_test.shape}")


# ================================================================
# MODEL CREATION
# ================================================================

print("\nCreating model...")

scaler = None
sample_weight = None


# ------------------------------------------------
# LOGISTIC REGRESSION
# ------------------------------------------------

if MODEL_NAME == "logistic":

    print("Using Logistic Regression.")

    scaler = StandardScaler()

    print("Fitting StandardScaler on UNSEEN-DDoS TRAINING data only...")
    X_train = scaler.fit_transform(X_train)

    print("Transforming unseen-DDoS testing data...")
    X_test = scaler.transform(X_test)

    model = LogisticRegression(
        class_weight="balanced",
        solver="saga",
        max_iter=100,
        random_state=RANDOM_STATE,
    )


# ------------------------------------------------
# RANDOM FOREST
# ------------------------------------------------

elif MODEL_NAME == "random_forest":

    print("Using Random Forest.")

    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


# ------------------------------------------------
# XGBOOST
# ------------------------------------------------

elif MODEL_NAME == "xgboost":

    if not XGBOOST_AVAILABLE:
        raise ImportError(
            "XGBoost is not installed in the current Python environment."
        )

    print("Using XGBoost.")

    attack_weight = train_benign / train_attack

    print(f"XGBoost scale_pos_weight: {attack_weight:.6f}")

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
        n_jobs=-1,
    )

    sample_weight = np.where(
        y_train == 1,
        attack_weight,
        1.0
    ).astype(np.float32)


# ------------------------------------------------
# MLP
# ------------------------------------------------

elif MODEL_NAME == "mlp":

    print("Using MLP.")

    scaler = StandardScaler()

    print("Fitting StandardScaler on UNSEEN-DDoS TRAINING data only...")
    X_train = scaler.fit_transform(X_train)

    print("Transforming unseen-DDoS testing data...")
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
        verbose=True,
    )


# ================================================================
# TRAINING
# ================================================================

print("\n" + "=" * 70)
print("TRAINING")
print("=" * 70)

print(f"Training rows : {len(X_train):,}")
print(f"Features      : {X_train.shape[1]}")
print(f"Model         : {MODEL_NAME}")

training_start = time.perf_counter()

if MODEL_NAME == "xgboost":
    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weight,
    )
else:
    model.fit(
        X_train,
        y_train,
    )

training_time = time.perf_counter() - training_start

print(
    f"\nTraining completed in {training_time:.2f} seconds "
    f"({training_time / 60:.2f} minutes)"
)


# ================================================================
# TEST INFERENCE
# ================================================================

print("\n" + "=" * 70)
print("UNSEEN DDOS TEST INFERENCE")
print("=" * 70)

inference_start = time.perf_counter()

y_pred = model.predict(X_test)

inference_time = time.perf_counter() - inference_start

throughput = len(X_test) / inference_time

print(f"Inference completed in {inference_time:.2f} seconds")
print(f"Inference throughput: {throughput:,.2f} samples/sec")


# ================================================================
# PROBABILITY SCORES
# ================================================================

print("\nCalculating probability scores...")

if hasattr(model, "predict_proba"):
    y_prob = model.predict_proba(X_test)[:, 1]
else:
    y_prob = None


# ================================================================
# EVALUATION
# ================================================================

print("\n" + "=" * 70)
print("UNSEEN DDOS EVALUATION")
print("=" * 70)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(
    y_test,
    y_pred,
    zero_division=0,
)
recall = recall_score(
    y_test,
    y_pred,
    zero_division=0,
)
f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0,
)

if y_prob is not None:
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)
else:
    roc_auc = float("nan")
    pr_auc = float("nan")


cm = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1],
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


# ================================================================
# DETAILED DDoS DETECTION
# ================================================================

ddos_mask = test_labels_original == "DDoS"
benign_mask = test_labels_original == "Benign"

ddos_actual = int(ddos_mask.sum())
ddos_detected = int(y_pred[ddos_mask.to_numpy()].sum())
ddos_missed = ddos_actual - ddos_detected

benign_actual = int(benign_mask.sum())
benign_correct = int(
    (y_pred[benign_mask.to_numpy()] == 0).sum()
)

benign_false_alerts = benign_actual - benign_correct

ddos_detection_rate = (
    ddos_detected / ddos_actual
    if ddos_actual
    else 0.0
)

benign_false_positive_rate = (
    benign_false_alerts / benign_actual
    if benign_actual
    else 0.0
)

print("\nUnseen DDoS-specific results")
print("-----------------------------")
print(f"Actual DDoS flows       : {ddos_actual:,}")
print(f"DDoS correctly detected : {ddos_detected:,}")
print(f"DDoS missed              : {ddos_missed:,}")
print(f"DDoS detection rate      : {ddos_detection_rate:.6f}")

print(f"\nActual benign flows      : {benign_actual:,}")
print(f"Benign correctly cleared : {benign_correct:,}")
print(f"False alerts on benign   : {benign_false_alerts:,}")
print(
    f"Benign false-positive rate: "
    f"{benign_false_positive_rate:.6f}"
)


# ================================================================
# SAVE MODEL
# ================================================================

print("\nSaving model...")

model_path = MODEL_DIR / f"{MODEL_NAME}_unseen_ddos.joblib"

joblib.dump(model, model_path)

print(f"Model saved: {model_path}")

if scaler is not None:

    scaler_path = MODEL_DIR / f"{MODEL_NAME}_unseen_ddos_scaler.joblib"

    joblib.dump(scaler, scaler_path)

    print(f"Scaler saved: {scaler_path}")


# ================================================================
# SAVE METRICS JSON
# ================================================================

metrics = {
    "experiment": "E3_Unseen_DDoS",
    "description": (
        "Controlled unseen-attack / zero-day proxy evaluation. "
        "Complete DDoS-Friday scenario was excluded from training "
        "and used as the test scenario."
    ),
    "model": MODEL_NAME,
    "python_version": sys.version,
    "platform": platform.platform(),
    "random_state": RANDOM_STATE,

    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "num_features": int(X_train.shape[1]),

    "train_benign": train_benign,
    "train_attack": train_attack,
    "test_benign": test_benign,
    "test_attack": test_attack,

    "training_time_seconds": float(training_time),
    "inference_time_seconds": float(inference_time),
    "inference_samples_per_second": float(throughput),

    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "roc_auc": float(roc_auc),
    "pr_auc": float(pr_auc),

    "true_negatives": int(tn),
    "false_positives": int(fp),
    "false_negatives": int(fn),
    "true_positives": int(tp),

    "false_positive_rate": float(fpr),
    "false_negative_rate": float(fnr),

    "ddos_actual": ddos_actual,
    "ddos_detected": ddos_detected,
    "ddos_missed": ddos_missed,
    "ddos_detection_rate": float(ddos_detection_rate),

    "benign_actual": benign_actual,
    "benign_correct": benign_correct,
    "benign_false_alerts": benign_false_alerts,
    "benign_false_positive_rate": float(
        benign_false_positive_rate
    ),
}

metrics_path = REPORT_DIR / f"{MODEL_NAME}_unseen_ddos_metrics.json"

with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

print(f"Metrics saved: {metrics_path}")


# ================================================================
# CLASSIFICATION REPORT
# ================================================================

report = classification_report(
    y_test,
    y_pred,
    target_names=["Benign", "Attack"],
    output_dict=True,
    zero_division=0,
)

report_df = pd.DataFrame(report).transpose()

report_path = REPORT_DIR / f"{MODEL_NAME}_unseen_ddos_classification_report.csv"

report_df.to_csv(report_path)

print(f"Classification report saved: {report_path}")


# ================================================================
# CONFUSION MATRIX
# ================================================================

cm_df = pd.DataFrame(
    cm,
    index=["Actual_Benign", "Actual_Attack"],
    columns=["Predicted_Benign", "Predicted_Attack"],
)

cm_path = REPORT_DIR / f"{MODEL_NAME}_unseen_ddos_confusion_matrix.csv"

cm_df.to_csv(cm_path)

print(f"Confusion matrix saved: {cm_path}")


# ================================================================
# SUMMARY CSV
# ================================================================

summary = pd.DataFrame(
    [{
        "experiment": "E3_Unseen_DDoS",
        "model": MODEL_NAME,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "random_state": RANDOM_STATE,

        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "num_features": X_train.shape[1],

        "train_benign": train_benign,
        "train_attack": train_attack,
        "test_benign": test_benign,
        "test_attack": test_attack,

        "training_time_seconds": training_time,
        "inference_time_seconds": inference_time,
        "inference_samples_per_second": throughput,

        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,

        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,

        "false_positive_rate": fpr,
        "false_negative_rate": fnr,

        "ddos_actual": ddos_actual,
        "ddos_detected": ddos_detected,
        "ddos_missed": ddos_missed,
        "ddos_detection_rate": ddos_detection_rate,

        "benign_actual": benign_actual,
        "benign_correct": benign_correct,
        "benign_false_alerts": benign_false_alerts,
        "benign_false_positive_rate": benign_false_positive_rate,
    }]
)

summary_path = REPORT_DIR / "unseen_ddos_experiment_summary.csv"

summary.to_csv(
    summary_path,
    mode="a",
    header=not summary_path.exists(),
    index=False,
)

print(f"Experiment summary saved: {summary_path}")


# ================================================================
# FINAL VALIDATION
# ================================================================

print("\n" + "=" * 70)
print("FINAL VALIDATION")
print("=" * 70)

checks = []

checks.append(
    (
        len(X_train) == 2_092_546,
        "Unseen-DDoS training rows = 2,092,546"
    )
)

checks.append(
    (
        len(X_test) == 221_264,
        "Unseen-DDoS testing rows = 221,264"
    )
)

checks.append(
    (
        X_train.shape[1] == 63,
        "63 predictor features"
    )
)

checks.append(
    (
        "DDoS" not in set(train_labels_original.unique()),
        "DDoS absent from training"
    )
)

checks.append(
    (
        "DDoS" in set(test_labels_original.unique()),
        "DDoS present in testing"
    )
)

checks.append(
    (
        len(y_pred) == len(y_test),
        "Predictions match test rows"
    )
)

checks.append(
    (
        model_path.exists(),
        "Model file exists"
    )
)

checks.append(
    (
        metrics_path.exists(),
        "Metrics file exists"
    )
)

all_pass = True

for passed, description in checks:

    if passed:
        print(f"PASS   | {description}")
    else:
        print(f"FAIL   | {description}")
        all_pass = False


if not all_pass:
    raise RuntimeError(
        "Final validation failed. Review the messages above."
    )


# ================================================================
# COMPLETE
# ================================================================

print("\n" + "=" * 70)
print("STEP 15 COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"Model : {MODEL_NAME}")
print(f"Model : {model_path}")
print(f"Report: {metrics_path}")
print(f"Summary: {summary_path}")