import os
import json
import time
import argparse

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
    roc_auc_score,
    average_precision_score,
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TRAIN_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "cleaned",
    "train.parquet"
)

TEST_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "cleaned",
    "test.parquet"
)

REPORT_DIR = os.path.join(
    PROJECT_ROOT,
    "reports",
    "targeted_xss"
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "models",
    "targeted_xss"
)

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def create_model(model_name):

    if model_name == "logistic":
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )

    if model_name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            batch_size=256,
            learning_rate_init=0.001,
            max_iter=20,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
            verbose=True
        )

    if model_name == "xgboost":

        if not XGBOOST_AVAILABLE:
            raise RuntimeError(
                "XGBoost is not installed in the virtual environment."
            )

        return XGBClassifier(
            n_estimators=100,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=42,
            n_jobs=-1
        )

    raise ValueError(f"Unknown model: {model_name}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True,
        choices=[
            "logistic",
            "random_forest",
            "xgboost",
            "mlp"
        ]
    )

    args = parser.parse_args()

    model_name = args.model

    print("=" * 70)
    print("STEP 18 — TARGETED XSS VS WEB ATTACK BRUTE FORCE")
    print("=" * 70)

    print(f"Project root : {PROJECT_ROOT}")
    print(f"Model        : {model_name}")
    print(f"Train file   : {TRAIN_FILE}")
    print(f"Test file    : {TEST_FILE}")

    # ---------------------------------------------------------------
    # READ DATA
    # ---------------------------------------------------------------

    print("\nReading training data...")
    train_df = pd.read_parquet(TRAIN_FILE)

    print("Reading testing data...")
    test_df = pd.read_parquet(TEST_FILE)

    print(f"Original training shape: {train_df.shape}")
    print(f"Original testing shape : {test_df.shape}")

    # ---------------------------------------------------------------
    # FILTER ONLY TWO TARGET CLASSES
    # ---------------------------------------------------------------

    TARGET_CLASSES = [
        "Web Attack - Brute Force",
        "Web Attack - XSS"
    ]

    print("\nFiltering target classes...")

    train_df = train_df[
        train_df["Label"].isin(TARGET_CLASSES)
    ].copy()

    test_df = test_df[
        test_df["Label"].isin(TARGET_CLASSES)
    ].copy()

    print("\nTargeted binary dataset")
    print("-" * 70)

    print("\nTraining:")
    print(train_df["Label"].value_counts())

    print("\nTesting:")
    print(test_df["Label"].value_counts())

    # ---------------------------------------------------------------
    # VALIDATION
    # ---------------------------------------------------------------

    assert set(train_df["Label"].unique()) == set(TARGET_CLASSES)
    assert set(test_df["Label"].unique()) == set(TARGET_CLASSES)

    print("\nPASS | Only XSS and Web Attack - Brute Force are present.")

    # ---------------------------------------------------------------
    # FEATURES / LABEL
    # ---------------------------------------------------------------

    X_train = train_df.drop(columns=["Label"])
    X_test = test_df.drop(columns=["Label"])

    y_train_text = train_df["Label"]
    y_test_text = test_df["Label"]

    print(f"\nPredictor features: {X_train.shape[1]}")

    print("Checking missing values...")
    assert not X_train.isna().any().any()
    assert not X_test.isna().any().any()

    print("Checking infinite values...")
    assert not np.isinf(X_train.select_dtypes(include=[np.number])).any().any()
    assert not np.isinf(X_test.select_dtypes(include=[np.number])).any().any()

    # ---------------------------------------------------------------
    # LABEL ENCODING
    # ---------------------------------------------------------------

    encoder = LabelEncoder()

    y_train = encoder.fit_transform(y_train_text)
    y_test = encoder.transform(y_test_text)

    print("\nEncoded classes:")

    for i, label in enumerate(encoder.classes_):
        print(f"{i} -> {label}")

    # ---------------------------------------------------------------
    # CONVERT FEATURES
    # ---------------------------------------------------------------

    print("\nConverting feature matrix to float32...")

    X_train = X_train.to_numpy(dtype=np.float32)
    X_test = X_test.to_numpy(dtype=np.float32)

    print(f"X_train shape: {X_train.shape}")
    print(f"X_test shape : {X_test.shape}")

    # ---------------------------------------------------------------
    # SCALING
    # ---------------------------------------------------------------

    scaler = None

    if model_name in ["logistic", "mlp"]:

        print("\nFitting StandardScaler on training data only...")

        scaler = StandardScaler()

        X_train = scaler.fit_transform(X_train).astype(np.float32)
        X_test = scaler.transform(X_test).astype(np.float32)

    # ---------------------------------------------------------------
    # MODEL
    # ---------------------------------------------------------------

    print("\nCreating model...")
    print(f"Using {model_name}.")

    model = create_model(model_name)

    # ---------------------------------------------------------------
    # TRAIN
    # ---------------------------------------------------------------

    print("\n" + "=" * 70)
    print("TRAINING")
    print("=" * 70)

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start

    print(
        f"\nTraining completed in "
        f"{training_time:.2f} seconds "
        f"({training_time / 60:.2f} minutes)"
    )

    # ---------------------------------------------------------------
    # INFERENCE
    # ---------------------------------------------------------------

    print("\n" + "=" * 70)
    print("TARGETED XSS / BRUTE FORCE TEST INFERENCE")
    print("=" * 70)

    start = time.perf_counter()

    predictions = model.predict(X_test)

    inference_time = time.perf_counter() - start

    throughput = len(X_test) / inference_time

    print(f"Inference completed in {inference_time:.2f} seconds")
    print(
        f"Inference throughput: "
        f"{throughput:,.2f} samples/sec"
    )

    # ---------------------------------------------------------------
    # PROBABILITY
    # ---------------------------------------------------------------

    probabilities = model.predict_proba(X_test)[:, 1]

    # ---------------------------------------------------------------
    # METRICS
    # ---------------------------------------------------------------

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        average="binary",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="binary",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="binary",
        zero_division=0
    )

    roc_auc = roc_auc_score(y_test, probabilities)

    pr_auc = average_precision_score(
        y_test,
        probabilities
    )

    print("\n" + "=" * 70)
    print("TARGETED BINARY EVALUATION")
    print("=" * 70)

    print(f"\nAccuracy  : {accuracy:.6f}")
    print(f"Precision : {precision:.6f}")
    print(f"Recall    : {recall:.6f}")
    print(f"F1-score  : {f1:.6f}")
    print(f"ROC-AUC   : {roc_auc:.6f}")
    print(f"PR-AUC    : {pr_auc:.6f}")

    # ---------------------------------------------------------------
    # CONFUSION MATRIX
    # ---------------------------------------------------------------

    cm = confusion_matrix(y_test, predictions)

    print("\nConfusion Matrix")
    print("----------------")
    print(cm)

    print("\nClass order:")
    for i, label in enumerate(encoder.classes_):
        print(f"{i} -> {label}")

    # ---------------------------------------------------------------
    # CLASSIFICATION REPORT
    # ---------------------------------------------------------------

    report = classification_report(
        y_test,
        predictions,
        target_names=encoder.classes_,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).T

    # ---------------------------------------------------------------
    # SAVE REPORTS
    # ---------------------------------------------------------------

    report_file = os.path.join(
        REPORT_DIR,
        f"{model_name}_xss_bruteforce_classification_report.csv"
    )

    report_df.to_csv(report_file)

    cm_file = os.path.join(
        REPORT_DIR,
        f"{model_name}_xss_bruteforce_confusion_matrix.csv"
    )

    cm_df = pd.DataFrame(
        cm,
        index=encoder.classes_,
        columns=encoder.classes_
    )

    cm_df.to_csv(cm_file)

    metrics = {
        "model": model_name,
        "random_state": 42,
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "predictor_features": int(X_train.shape[1]),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "training_time_seconds": float(training_time),
        "inference_time_seconds": float(inference_time),
        "inference_throughput_samples_per_second": float(throughput),
        "classes": encoder.classes_.tolist()
    }

    metrics_file = os.path.join(
        REPORT_DIR,
        f"{model_name}_xss_bruteforce_metrics.json"
    )

    with open(metrics_file, "w") as f:
        json.dump(metrics, f, indent=4)

    summary_file = os.path.join(
        REPORT_DIR,
        "xss_bruteforce_experiment_summary.csv"
    )

    summary_row = pd.DataFrame([metrics])

    if os.path.exists(summary_file):
        old = pd.read_csv(summary_file)
        old = old[old["model"] != model_name]
        summary_row = pd.concat(
            [old, summary_row],
            ignore_index=True
        )

    summary_row.to_csv(summary_file, index=False)

    # ---------------------------------------------------------------
    # SAVE MODEL
    # ---------------------------------------------------------------

    import joblib

    model_file = os.path.join(
        MODEL_DIR,
        f"{model_name}_xss_bruteforce.joblib"
    )

    joblib.dump(model, model_file)

    if scaler is not None:

        scaler_file = os.path.join(
            MODEL_DIR,
            f"{model_name}_xss_bruteforce_scaler.joblib"
        )

        joblib.dump(scaler, scaler_file)

    encoder_file = os.path.join(
        MODEL_DIR,
        "xss_bruteforce_label_encoder.joblib"
    )

    joblib.dump(encoder, encoder_file)

    # ---------------------------------------------------------------
    # FINAL VALIDATION
    # ---------------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL VALIDATION")
    print("=" * 70)

    checks = [
        (
            "Target classes are exactly XSS and Brute Force",
            set(encoder.classes_) == set(TARGET_CLASSES)
        ),
        (
            "Prediction count matches test rows",
            len(predictions) == len(X_test)
        ),
        (
            "Metrics file exists",
            os.path.exists(metrics_file)
        ),
        (
            "Classification report exists",
            os.path.exists(report_file)
        ),
        (
            "Confusion matrix exists",
            os.path.exists(cm_file)
        ),
        (
            "Model file exists",
            os.path.exists(model_file)
        )
    ]

    for name, passed in checks:
        print(
            f"{'PASS' if passed else 'FAIL'} | {name}"
        )

    print("\n" + "=" * 70)
    print("STEP 18 COMPLETED")
    print("=" * 70)

    print(f"\nModel  : {model_file}")
    print(f"Report : {report_file}")
    print(f"Metrics: {metrics_file}")
    print(f"Summary: {summary_file}")


if __name__ == "__main__":
    main()