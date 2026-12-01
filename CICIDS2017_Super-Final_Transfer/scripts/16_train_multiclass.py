from pathlib import Path
import argparse
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore", category=FutureWarning)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_FILE = PROJECT_ROOT / "data" / "cleaned" / "train.parquet"
TEST_FILE = PROJECT_ROOT / "data" / "cleaned" / "test.parquet"

MODEL_DIR = PROJECT_ROOT / "models" / "multiclass"
REPORT_DIR = PROJECT_ROOT / "reports" / "multiclass"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42


# ============================================================
# ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser(
    description="Step 16 - Multiclass supervised IDS evaluation"
)

parser.add_argument(
    "--model",
    required=True,
    choices=["logistic", "random_forest", "xgboost", "mlp"],
)

args = parser.parse_args()
MODEL_NAME = args.model


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("STEP 16 — MULTICLASS SUPERVISED IDS EVALUATION")
print("=" * 70)
print(f"Project root : {PROJECT_ROOT}")
print(f"Model        : {MODEL_NAME}")
print(f"Train file   : {TRAIN_FILE}")
print(f"Test file    : {TEST_FILE}")


# ============================================================
# INPUT VALIDATION
# ============================================================

if not TRAIN_FILE.exists():
    raise FileNotFoundError(f"Training file not found: {TRAIN_FILE}")

if not TEST_FILE.exists():
    raise FileNotFoundError(f"Testing file not found: {TEST_FILE}")


print("\nReading training data...")
train_df = pd.read_parquet(TRAIN_FILE)

print("Reading testing data...")
test_df = pd.read_parquet(TEST_FILE)

print(f"Training shape: {train_df.shape}")
print(f"Testing shape : {test_df.shape}")


if "Label" not in train_df.columns:
    raise ValueError("Label column missing from training data.")

if "Label" not in test_df.columns:
    raise ValueError("Label column missing from testing data.")


# ============================================================
# FEATURE VALIDATION
# ============================================================

feature_columns = [c for c in train_df.columns if c != "Label"]

if feature_columns != [c for c in test_df.columns if c != "Label"]:
    raise ValueError("Training and testing feature columns do not match.")

print(f"\nNumber of predictor features: {len(feature_columns)}")

if len(feature_columns) != 63:
    raise ValueError(
        f"Expected 63 predictor features, found {len(feature_columns)}"
    )

non_numeric = [
    c for c in feature_columns
    if not pd.api.types.is_numeric_dtype(train_df[c])
]

if non_numeric:
    raise ValueError(f"Non-numeric predictor features found: {non_numeric}")


print("Checking missing values...")

train_missing = int(train_df[feature_columns].isna().sum().sum())
test_missing = int(test_df[feature_columns].isna().sum().sum())

if train_missing != 0 or test_missing != 0:
    raise ValueError(
        f"Missing values detected. Train={train_missing}, Test={test_missing}"
    )


print("Checking infinite values...")

train_inf = int(
    np.isinf(train_df[feature_columns].to_numpy(dtype=np.float64)).sum()
)

test_inf = int(
    np.isinf(test_df[feature_columns].to_numpy(dtype=np.float64)).sum()
)

if train_inf != 0 or test_inf != 0:
    raise ValueError(
        f"Infinite values detected. Train={train_inf}, Test={test_inf}"
    )


# ============================================================
# CLASS VALIDATION
# ============================================================

train_classes = sorted(train_df["Label"].astype(str).unique())
test_classes = sorted(test_df["Label"].astype(str).unique())

all_classes = sorted(set(train_classes) | set(test_classes))

print("\nMulticlass label distribution")
print("-" * 50)

print("\nTraining:")
print(train_df["Label"].value_counts())

print("\nTesting:")
print(test_df["Label"].value_counts())

print("\nNumber of classes:", len(all_classes))

if len(all_classes) != 15:
    raise ValueError(
        f"Expected 15 classes, found {len(all_classes)}: {all_classes}"
    )

missing_from_train = sorted(set(test_classes) - set(train_classes))
missing_from_test = sorted(set(train_classes) - set(test_classes))

if missing_from_train:
    raise ValueError(
        f"Classes present in test but absent from training: {missing_from_train}"
    )

if missing_from_test:
    print(
        "WARNING: Classes present in training but absent from test:",
        missing_from_test,
    )


# ============================================================
# PREPARE LABELS
# ============================================================

print("\nEncoding multiclass labels...")

label_encoder = LabelEncoder()

label_encoder.fit(all_classes)

y_train = label_encoder.transform(train_df["Label"].astype(str))
y_test = label_encoder.transform(test_df["Label"].astype(str))

class_names = list(label_encoder.classes_)

print("\nEncoded classes:")
for i, name in enumerate(class_names):
    print(f"{i:2d} -> {name}")


# ============================================================
# FEATURE MATRIX
# ============================================================

print("\nConverting feature matrix to float32...")

X_train = train_df[feature_columns].to_numpy(dtype=np.float32)
X_test = test_df[feature_columns].to_numpy(dtype=np.float32)

print("X_train shape:", X_train.shape)
print("X_test shape :", X_test.shape)


# Free large dataframes before model training
del train_df
del test_df


# ============================================================
# CLASS WEIGHTS
# ============================================================

print("\nCalculating balanced class weights...")

class_counts = np.bincount(y_train)

n_samples = len(y_train)
n_classes = len(class_counts)

class_weights = {
    i: n_samples / (n_classes * count)
    for i, count in enumerate(class_counts)
    if count > 0
}

print("\nClass weights:")
for i, weight in class_weights.items():
    print(f"{class_names[i]} : {weight:.6f}")


sample_weights = np.array(
    [class_weights[int(y)] for y in y_train],
    dtype=np.float32,
)


# ============================================================
# MODEL CREATION
# ============================================================

print("\nCreating model...")

scaler = None

if MODEL_NAME == "logistic":

    print("Using Multinomial Logistic Regression.")

    scaler = StandardScaler()

    print("Fitting StandardScaler on training data only...")
    X_train_model = scaler.fit_transform(X_train)

    print("Transforming testing data...")
    X_test_model = scaler.transform(X_test)

    model = LogisticRegression(
        class_weight="balanced",
        solver="saga",
        max_iter=100,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


elif MODEL_NAME == "random_forest":

    print("Using Random Forest.")

    X_train_model = X_train
    X_test_model = X_test

    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


elif MODEL_NAME == "xgboost":

    print("Using XGBoost.")

    try:
        from xgboost import XGBClassifier
    except ImportError:
        raise ImportError(
            "XGBoost is not installed. Install it in the .venv before "
            "running this model."
        )

    X_train_model = X_train
    X_test_model = X_test

    model = XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=n_classes,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


elif MODEL_NAME == "mlp":

    print("Using MLP.")

    scaler = StandardScaler()

    print("Fitting StandardScaler on training data only...")
    X_train_model = scaler.fit_transform(X_train)

    print("Transforming testing data...")
    X_test_model = scaler.transform(X_test)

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


# ============================================================
# TRAINING
# ============================================================

print("\n" + "=" * 70)
print("TRAINING")
print("=" * 70)

print(f"Training rows : {len(y_train):,}")
print(f"Features      : {len(feature_columns)}")
print(f"Classes       : {n_classes}")
print(f"Model         : {MODEL_NAME}")

start_time = time.perf_counter()

if MODEL_NAME == "xgboost":
    model.fit(
        X_train_model,
        y_train,
        sample_weight=sample_weights,
    )

elif MODEL_NAME == "mlp":
    model.fit(
        X_train_model,
        y_train,
        sample_weight=sample_weights,
    )

else:
    model.fit(
        X_train_model,
        y_train,
    )

training_time = time.perf_counter() - start_time

print(
    f"\nTraining completed in {training_time:.2f} seconds "
    f"({training_time / 60:.2f} minutes)"
)


# ============================================================
# INFERENCE
# ============================================================

print("\n" + "=" * 70)
print("MULTICLASS TEST INFERENCE")
print("=" * 70)

start_time = time.perf_counter()

y_pred = model.predict(X_test_model)

inference_time = time.perf_counter() - start_time

throughput = len(y_test) / inference_time

print(f"Inference completed in {inference_time:.2f} seconds")
print(f"Inference throughput: {throughput:,.2f} samples/sec")


# ============================================================
# METRICS
# ============================================================

print("\nCalculating multiclass metrics...")

accuracy = accuracy_score(y_test, y_pred)

precision_macro = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0,
)

recall_macro = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0,
)

f1_macro = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0,
)

precision_weighted = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0,
)

recall_weighted = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0,
)

f1_weighted = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0,
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("MULTICLASS EVALUATION")
print("=" * 70)

print(f"\nAccuracy           : {accuracy:.6f}")
print(f"Macro Precision    : {precision_macro:.6f}")
print(f"Macro Recall       : {recall_macro:.6f}")
print(f"Macro F1-score     : {f1_macro:.6f}")
print(f"Weighted Precision : {precision_weighted:.6f}")
print(f"Weighted Recall    : {recall_weighted:.6f}")
print(f"Weighted F1-score  : {f1_weighted:.6f}")


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

report_dict = classification_report(
    y_test,
    y_pred,
    labels=np.arange(n_classes),
    target_names=class_names,
    output_dict=True,
    zero_division=0,
)

report_df = pd.DataFrame(report_dict).T

classification_report_file = (
    REPORT_DIR / f"{MODEL_NAME}_multiclass_classification_report.csv"
)

report_df.to_csv(classification_report_file)

print(f"\nClassification report saved: {classification_report_file}")


# ============================================================
# CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(n_classes),
)

cm_df = pd.DataFrame(
    cm,
    index=class_names,
    columns=class_names,
)

confusion_matrix_file = (
    REPORT_DIR / f"{MODEL_NAME}_multiclass_confusion_matrix.csv"
)

cm_df.to_csv(confusion_matrix_file)

print(f"Confusion matrix saved: {confusion_matrix_file}")


# ============================================================
# METRICS JSON
# ============================================================

metrics = {
    "model": MODEL_NAME,
    "random_state": RANDOM_STATE,
    "training_rows": len(y_train),
    "testing_rows": len(y_test),
    "predictor_features": len(feature_columns),
    "number_of_classes": n_classes,
    "classes": class_names,
    "training_time_seconds": training_time,
    "inference_time_seconds": inference_time,
    "inference_throughput_samples_per_second": throughput,
    "accuracy": accuracy,
    "macro_precision": precision_macro,
    "macro_recall": recall_macro,
    "macro_f1": f1_macro,
    "weighted_precision": precision_weighted,
    "weighted_recall": recall_weighted,
    "weighted_f1": f1_weighted,
}

metrics_file = REPORT_DIR / f"{MODEL_NAME}_multiclass_metrics.json"

with open(metrics_file, "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

print(f"Metrics saved: {metrics_file}")


# ============================================================
# SAVE MODEL
# ============================================================

print("\nSaving model...")

model_file = MODEL_DIR / f"{MODEL_NAME}_multiclass.joblib"

joblib.dump(model, model_file)

print(f"Model saved: {model_file}")

if scaler is not None:

    scaler_file = MODEL_DIR / f"{MODEL_NAME}_multiclass_scaler.joblib"

    joblib.dump(scaler, scaler_file)

    print(f"Scaler saved: {scaler_file}")


# ============================================================
# SAVE LABEL ENCODER
# ============================================================

label_encoder_file = MODEL_DIR / "multiclass_label_encoder.joblib"

joblib.dump(label_encoder, label_encoder_file)

print(f"Label encoder saved: {label_encoder_file}")


# ============================================================
# EXPERIMENT SUMMARY
# ============================================================

summary_file = REPORT_DIR / "multiclass_experiment_summary.csv"

summary_row = pd.DataFrame(
    [
        {
            "model": MODEL_NAME,
            "random_state": RANDOM_STATE,
            "training_rows": len(y_train),
            "testing_rows": len(y_test),
            "predictor_features": len(feature_columns),
            "number_of_classes": n_classes,
            "training_time_seconds": training_time,
            "inference_time_seconds": inference_time,
            "inference_throughput_samples_per_second": throughput,
            "accuracy": accuracy,
            "macro_precision": precision_macro,
            "macro_recall": recall_macro,
            "macro_f1": f1_macro,
            "weighted_precision": precision_weighted,
            "weighted_recall": recall_weighted,
            "weighted_f1": f1_weighted,
        }
    ]
)

if summary_file.exists():

    old_summary = pd.read_csv(summary_file)

    old_summary = old_summary[
        old_summary["model"] != MODEL_NAME
    ]

    summary_df = pd.concat(
        [old_summary, summary_row],
        ignore_index=True,
    )

else:
    summary_df = summary_row

summary_df.to_csv(summary_file, index=False)

print(f"Experiment summary saved: {summary_file}")


# ============================================================
# FINAL VALIDATION
# ============================================================

print("\n" + "=" * 70)
print("FINAL VALIDATION")
print("=" * 70)

checks = []

checks.append(
    (
        "Training rows = 1,851,049",
        len(y_train) == 1_851_049,
    )
)

checks.append(
    (
        "Testing rows = 462,761",
        len(y_test) == 462_761,
    )
)

checks.append(
    (
        "63 predictor features",
        len(feature_columns) == 63,
    )
)

checks.append(
    (
        "15 classes",
        n_classes == 15,
    )
)

checks.append(
    (
        "Prediction count matches test rows",
        len(y_pred) == len(y_test),
    )
)

checks.append(
    (
        "Model file exists",
        model_file.exists(),
    )
)

checks.append(
    (
        "Metrics file exists",
        metrics_file.exists(),
    )
)

checks.append(
    (
        "Classification report exists",
        classification_report_file.exists(),
    )
)

checks.append(
    (
        "Confusion matrix exists",
        confusion_matrix_file.exists(),
    )
)

checks.append(
    (
        "Experiment summary exists",
        summary_file.exists(),
    )
)

all_pass = True

for description, result in checks:

    if result:
        print(f"PASS   | {description}")

    else:
        print(f"FAIL   | {description}")
        all_pass = False


print("\n" + "=" * 70)

if not all_pass:
    raise RuntimeError("Final validation failed.")

print("STEP 16 COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"Model : {MODEL_NAME}")
print(f"Model : {model_file}")
print(f"Report: {metrics_file}")
print(f"Summary: {summary_file}")