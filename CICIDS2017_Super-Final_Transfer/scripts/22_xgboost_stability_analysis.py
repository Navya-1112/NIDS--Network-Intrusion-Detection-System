import os
import time
import json
import argparse

import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from xgboost import XGBClassifier


# ============================================================
# STEP 22 — XGBOOST STABILITY ANALYSIS
# ============================================================

PROJECT_ROOT = "D:/Navya/ResearchPaper_Versions/CICIDS2017_DRDO_Final_Transfer"

TRAIN_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "cleaned",
    "train.parquet"
)

REPORT_DIR = os.path.join(
    PROJECT_ROOT,
    "reports",
    "multiclass",
    "stability"
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "models",
    "multiclass",
    "stability"
)

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def main():

    parser = argparse.ArgumentParser(
        description="Step 22 — XGBoost stability analysis"
    )

    parser.add_argument(
        "--sample-size",
        type=int,
        default=500000,
        help="Number of training rows used for each experiment"
    )

    parser.add_argument(
        "--validation-size",
        type=int,
        default=100000,
        help="Number of validation rows used for each experiment"
    )

    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 7, 21],
        help="Random seeds"
    )

    args = parser.parse_args()

    print("=" * 70)
    print("STEP 22 — XGBOOST STABILITY ANALYSIS")
    print("=" * 70)

    print(f"Project root : {PROJECT_ROOT}")
    print(f"Train file   : {TRAIN_FILE}")
    print(f"Sample size  : {args.sample_size}")
    print(f"Validation   : {args.validation_size}")
    print(f"Seeds        : {args.seeds}")
    print()

    # --------------------------------------------------------
    # CHECK FILE
    # --------------------------------------------------------

    if not os.path.exists(TRAIN_FILE):
        raise FileNotFoundError(
            f"Training file not found: {TRAIN_FILE}"
        )

    # --------------------------------------------------------
    # READ DATA
    # --------------------------------------------------------

    print("Reading training data...")

    df = pd.read_parquet(TRAIN_FILE)

    print(f"Training shape: {df.shape}")
    print()

    if "Label" not in df.columns:
        raise ValueError("Label column not found.")

    # --------------------------------------------------------
    # BASIC VALIDATION
    # --------------------------------------------------------

    feature_columns = [
        c for c in df.columns
        if c != "Label"
    ]

    print(f"Number of predictor features: {len(feature_columns)}")

    if df[feature_columns].isnull().values.any():
        raise ValueError("Missing values detected.")

    if np.isinf(
        df[feature_columns]
        .select_dtypes(include=[np.number])
        .to_numpy()
    ).any():
        raise ValueError("Infinite values detected.")

    print("PASS | No missing values")
    print("PASS | No infinite values")
    print()

    # --------------------------------------------------------
    # LABEL ENCODING
    # --------------------------------------------------------

    label_encoder = LabelEncoder()

    y_all = label_encoder.fit_transform(
        df["Label"].astype(str)
    )

    X_all = df[feature_columns].astype(
        np.float32
    )

    print(f"Number of classes: {len(label_encoder.classes_)}")
    print()

    print("Encoded classes:")

    for i, label in enumerate(label_encoder.classes_):
        print(f"{i:2d} -> {label}")

    print()

    # --------------------------------------------------------
    # CLASS DISTRIBUTION
    # --------------------------------------------------------

    print("Full training class distribution")
    print("-" * 50)

    print(
        df["Label"]
        .value_counts()
    )

    print()

    # --------------------------------------------------------
    # CHECK SAMPLE SIZE
    # --------------------------------------------------------

    required_rows = (
        args.sample_size +
        args.validation_size
    )

    if required_rows > len(df):
        raise ValueError(
            "Requested sample + validation size is larger "
            "than the available training data."
        )

    # --------------------------------------------------------
    # RESULTS STORAGE
    # --------------------------------------------------------

    results = []

    # --------------------------------------------------------
    # RUN EXPERIMENTS
    # --------------------------------------------------------

    for run_number, seed in enumerate(args.seeds, start=1):

        print()
        print("=" * 70)
        print(
            f"RUN {run_number}/{len(args.seeds)} "
            f"— RANDOM STATE {seed}"
        )
        print("=" * 70)

        # ----------------------------------------------------
        # STRATIFIED SAMPLE
        # ----------------------------------------------------

        print("Creating stratified sample...")

        X_sample, _, y_sample, _ = train_test_split(
            X_all,
            y_all,
            train_size=args.sample_size,
            stratify=y_all,
            random_state=seed
        )

        print(
            f"Sampled rows: {len(X_sample):,}"
        )

        # ----------------------------------------------------
        # TRAIN / VALIDATION SPLIT
        # ----------------------------------------------------

        validation_fraction = (
            args.validation_size /
            args.sample_size
        )

        X_train, X_val, y_train, y_val = train_test_split(
            X_sample,
            y_sample,
            test_size=validation_fraction,
            stratify=y_sample,
            random_state=seed
        )

        print(
            f"Training rows   : {len(X_train):,}"
        )

        print(
            f"Validation rows : {len(X_val):,}"
        )

        # ----------------------------------------------------
        # CLASS WEIGHTS
        # ----------------------------------------------------

        print()
        print("Calculating balanced class weights...")

        classes = np.unique(y_train)

        weights = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=y_train
        )

        class_weight_dict = dict(
            zip(classes, weights)
        )

        sample_weights = np.array([
            class_weight_dict[int(label)]
            for label in y_train
        ])

        # ----------------------------------------------------
        # CREATE XGBOOST
        # ----------------------------------------------------

        print()
        print("Creating XGBoost model...")

        model = XGBClassifier(
            objective="multi:softprob",
            num_class=len(label_encoder.classes_),

            n_estimators=250,
            max_depth=8,
            learning_rate=0.10,

            subsample=0.80,
            colsample_bytree=0.80,

            min_child_weight=1,
            gamma=0,

            reg_alpha=0,
            reg_lambda=1,

            tree_method="hist",

            eval_metric="mlogloss",

            n_jobs=-1,
            random_state=seed
        )

        # ----------------------------------------------------
        # TRAINING
        # ----------------------------------------------------

        print()
        print("TRAINING")
        print("-" * 70)

        start_time = time.perf_counter()

        model.fit(
            X_train,
            y_train,
            sample_weight=sample_weights
        )

        training_time = (
            time.perf_counter() -
            start_time
        )

        print(
            f"Training completed in "
            f"{training_time:.2f} seconds "
            f"({training_time / 60:.2f} minutes)"
        )

        # ----------------------------------------------------
        # INFERENCE
        # ----------------------------------------------------

        print()
        print("VALIDATION INFERENCE")
        print("-" * 70)

        start_time = time.perf_counter()

        y_pred = model.predict(X_val)

        inference_time = (
            time.perf_counter() -
            start_time
        )

        throughput = (
            len(X_val) / inference_time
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

        # ----------------------------------------------------
        # METRICS
        # ----------------------------------------------------

        accuracy = accuracy_score(
            y_val,
            y_pred
        )

        precision = precision_score(
            y_val,
            y_pred,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_val,
            y_pred,
            average="macro",
            zero_division=0
        )

        f1 = f1_score(
            y_val,
            y_pred,
            average="macro",
            zero_division=0
        )

        weighted_f1 = f1_score(
            y_val,
            y_pred,
            average="weighted",
            zero_division=0
        )

        # ----------------------------------------------------
        # PRINT RESULTS
        # ----------------------------------------------------

        print()
        print("RESULTS")
        print("-" * 70)

        print(
            f"Accuracy        : {accuracy:.6f}"
        )

        print(
            f"Macro Precision : {precision:.6f}"
        )

        print(
            f"Macro Recall    : {recall:.6f}"
        )

        print(
            f"Macro F1        : {f1:.6f}"
        )

        print(
            f"Weighted F1     : {weighted_f1:.6f}"
        )

        # ----------------------------------------------------
        # SAVE MODEL
        # ----------------------------------------------------

        model_file = os.path.join(
            MODEL_DIR,
            f"xgboost_stability_seed_{seed}.joblib"
        )

        import joblib

        joblib.dump(
            model,
            model_file
        )

        print()
        print(
            f"Model saved: {model_file}"
        )

        # ----------------------------------------------------
        # STORE RESULT
        # ----------------------------------------------------

        results.append({
            "random_state": seed,
            "sample_size": len(X_sample),
            "training_rows": len(X_train),
            "validation_rows": len(X_val),
            "predictor_features": len(feature_columns),
            "number_of_classes": len(
                label_encoder.classes_
            ),
            "training_time_seconds": training_time,
            "inference_time_seconds": inference_time,
            "inference_throughput_samples_per_second": throughput,
            "accuracy": accuracy,
            "macro_precision": precision,
            "macro_recall": recall,
            "macro_f1": f1,
            "weighted_f1": weighted_f1,
            "model_file": model_file
        })

    # ========================================================
    # STABILITY SUMMARY
    # ========================================================

    results_df = pd.DataFrame(results)

    print()
    print("=" * 70)
    print("STEP 22 STABILITY SUMMARY")
    print("=" * 70)

    print()

    print(
        results_df[
            [
                "random_state",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "weighted_f1"
            ]
        ].to_string(index=False)
    )

    # --------------------------------------------------------
    # CALCULATE MEAN / STD / MIN / MAX
    # --------------------------------------------------------

    metric_columns = [
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1"
    ]

    stability_summary = {}

    for metric in metric_columns:

        values = results_df[metric]

        stability_summary[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1))
            if len(values) > 1
            else 0.0,
            "min": float(values.min()),
            "max": float(values.max())
        }

    print()
    print("STABILITY STATISTICS")
    print("-" * 70)

    for metric, stats in stability_summary.items():

        print(
            f"{metric:18s} "
            f"Mean={stats['mean']:.6f} "
            f"Std={stats['std']:.6f} "
            f"Min={stats['min']:.6f} "
            f"Max={stats['max']:.6f}"
        )

    # --------------------------------------------------------
    # SAVE CSV
    # --------------------------------------------------------

    csv_file = os.path.join(
        REPORT_DIR,
        "xgboost_stability_results.csv"
    )

    results_df.to_csv(
        csv_file,
        index=False
    )

    print()
    print(
        f"Results saved: {csv_file}"
    )

    # --------------------------------------------------------
    # SAVE JSON
    # --------------------------------------------------------

    json_file = os.path.join(
        REPORT_DIR,
        "xgboost_stability_summary.json"
    )

    summary = {
        "experiment":
            "XGBoost stability analysis",

        "description":
            "Repeated stratified sampling and validation "
            "using different random states.",

        "random_states":
            args.seeds,

        "sample_size":
            args.sample_size,

        "validation_size":
            args.validation_size,

        "predictor_features":
            len(feature_columns),

        "number_of_classes":
            len(label_encoder.classes_),

        "stability_statistics":
            stability_summary,

        "individual_runs":
            results
    }

    with open(
        json_file,
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    print(
        f"Summary saved: {json_file}"
    )

    # --------------------------------------------------------
    # FINAL VALIDATION
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("FINAL VALIDATION")
    print("=" * 70)

    if len(results_df) == len(args.seeds):
        print(
            f"PASS | Completed {len(results_df)} runs"
        )
    else:
        print(
            "FAIL | Number of completed runs "
            "does not match requested runs"
        )

    if os.path.exists(csv_file):
        print(
            "PASS | Stability CSV exists"
        )
    else:
        print(
            "FAIL | Stability CSV missing"
        )

    if os.path.exists(json_file):
        print(
            "PASS | Stability JSON exists"
        )
    else:
        print(
            "FAIL | Stability JSON missing"
        )

    print()
    print("=" * 70)
    print("STEP 22 COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()