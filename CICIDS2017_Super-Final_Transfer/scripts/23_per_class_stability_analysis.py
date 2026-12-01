import os
import time
import json
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import precision_recall_fscore_support

from xgboost import XGBClassifier


# ================================================================
# STEP 23 — PER-CLASS XGBOOST STABILITY ANALYSIS
# ================================================================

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

os.makedirs(REPORT_DIR, exist_ok=True)

SAMPLE_SIZE = 500_000
VALIDATION_SIZE = 100_000

SEEDS = [42, 7, 21]

RANDOM_STATE = 42


print("=" * 70)
print("STEP 23 — PER-CLASS XGBOOST STABILITY ANALYSIS")
print("=" * 70)

print(f"Project root : {PROJECT_ROOT}")
print(f"Train file   : {TRAIN_FILE}")
print(f"Sample size  : {SAMPLE_SIZE}")
print(f"Validation   : {VALIDATION_SIZE}")
print(f"Seeds        : {SEEDS}")


# ================================================================
# READ DATA
# ================================================================

print("\nReading training data...")

df = pd.read_parquet(TRAIN_FILE)

print(f"Training shape: {df.shape}")


# ================================================================
# BASIC VALIDATION
# ================================================================

if "Label" not in df.columns:
    raise ValueError("Label column not found.")

feature_columns = [
    c for c in df.columns
    if c != "Label"
]

print(f"\nNumber of predictor features: {len(feature_columns)}")

missing_values = df[feature_columns].isna().sum().sum()

if missing_values != 0:
    raise ValueError(
        f"Missing values found: {missing_values}"
    )

print("PASS | No missing values")

X_full = df[feature_columns].astype(np.float32)
y_full = df["Label"].astype(str)

if np.isinf(X_full.to_numpy()).any():
    raise ValueError("Infinite values found.")

print("PASS | No infinite values")


# ================================================================
# LABEL ENCODING
# ================================================================

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y_full)

class_names = label_encoder.classes_

number_of_classes = len(class_names)

print(f"\nNumber of classes: {number_of_classes}")

print("\nEncoded classes:")

for i, class_name in enumerate(class_names):
    print(f"{i:2d} -> {class_name}")


# ================================================================
# FULL CLASS DISTRIBUTION
# ================================================================

print("\nFull training class distribution")
print("-" * 50)

print(
    y_full.value_counts()
)


# ================================================================
# STORAGE FOR ALL RUNS
# ================================================================

all_class_results = []
run_summaries = []


# ================================================================
# RUN EACH RANDOM SEED
# ================================================================

for run_number, seed in enumerate(SEEDS, start=1):

    print("\n" + "=" * 70)
    print(
        f"RUN {run_number}/{len(SEEDS)} — RANDOM STATE {seed}"
    )
    print("=" * 70)

    # ------------------------------------------------------------
    # STRATIFIED SAMPLE
    # ------------------------------------------------------------

    print("Creating stratified sample...")

    sample_indices, _ = train_test_split(
        np.arange(len(df)),
        train_size=SAMPLE_SIZE,
        random_state=seed,
        stratify=y_encoded
    )

    X_sample = X_full.iloc[sample_indices].reset_index(drop=True)
    y_sample = y_encoded[sample_indices]

    print(f"Sampled rows: {len(X_sample):,}")

    # ------------------------------------------------------------
    # TRAIN / VALIDATION SPLIT
    # ------------------------------------------------------------

    validation_fraction = VALIDATION_SIZE / SAMPLE_SIZE

    X_train, X_val, y_train, y_val = train_test_split(
        X_sample,
        y_sample,
        test_size=validation_fraction,
        random_state=seed,
        stratify=y_sample
    )

    print(f"Training rows   : {len(X_train):,}")
    print(f"Validation rows : {len(X_val):,}")

    # ------------------------------------------------------------
    # CLASS WEIGHTS
    # ------------------------------------------------------------

    print("\nCalculating balanced class weights...")

    train_counts = np.bincount(
        y_train,
        minlength=number_of_classes
    )

    total_train = len(y_train)

    class_weights = np.ones(number_of_classes)

    for class_id in range(number_of_classes):

        count = train_counts[class_id]

        if count > 0:
            class_weights[class_id] = (
                total_train /
                (number_of_classes * count)
            )

    sample_weights = class_weights[y_train]

    # ------------------------------------------------------------
    # CREATE XGBOOST MODEL
    # ------------------------------------------------------------

    print("\nCreating XGBoost model...")

    model = XGBClassifier(
        objective="multi:softprob",
        num_class=number_of_classes,

        n_estimators=300,
        max_depth=8,
        learning_rate=0.10,

        subsample=0.80,
        colsample_bytree=0.80,

        tree_method="hist",

        eval_metric="mlogloss",

        random_state=seed,
        n_jobs=-1
    )

    # ------------------------------------------------------------
    # TRAINING
    # ------------------------------------------------------------

    print("\nTRAINING")
    print("-" * 70)

    start_time = time.perf_counter()

    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights
    )

    training_time = time.perf_counter() - start_time

    print(
        f"Training completed in "
        f"{training_time:.2f} seconds "
        f"({training_time / 60:.2f} minutes)"
    )

    # ------------------------------------------------------------
    # VALIDATION
    # ------------------------------------------------------------

    print("\nVALIDATION INFERENCE")
    print("-" * 70)

    start_time = time.perf_counter()

    y_pred = model.predict(X_val)

    inference_time = time.perf_counter() - start_time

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

    # ------------------------------------------------------------
    # PER-CLASS METRICS
    # ------------------------------------------------------------

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_val,
            y_pred,
            labels=np.arange(number_of_classes),
            zero_division=0
        )
    )

    # ------------------------------------------------------------
    # SAVE RESULTS FOR EACH CLASS
    # ------------------------------------------------------------

    print("\nPER-CLASS RESULTS")
    print("-" * 70)

    for class_id, class_name in enumerate(class_names):

        result = {
            "random_state": seed,
            "class_id": int(class_id),
            "class": class_name,
            "precision": float(precision[class_id]),
            "recall": float(recall[class_id]),
            "f1_score": float(f1[class_id]),
            "support": int(support[class_id])
        }

        all_class_results.append(result)

        print(
            f"{class_name:<30} "
            f"Precision={precision[class_id]:.4f} "
            f"Recall={recall[class_id]:.4f} "
            f"F1={f1[class_id]:.4f} "
            f"Support={support[class_id]}"
        )

    # ------------------------------------------------------------
    # RUN SUMMARY
    # ------------------------------------------------------------

    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)
    macro_f1 = np.mean(f1)

    weighted_f1 = np.average(
        f1,
        weights=support
    )

    run_summary = {
        "random_state": seed,
        "sample_size": SAMPLE_SIZE,
        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        "predictor_features": len(feature_columns),
        "number_of_classes": number_of_classes,
        "training_time_seconds": training_time,
        "inference_time_seconds": inference_time,
        "inference_throughput_samples_per_second": throughput,
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1)
    }

    run_summaries.append(run_summary)

    print("\nRUN SUMMARY")
    print("-" * 70)
    print(f"Macro Precision : {macro_precision:.6f}")
    print(f"Macro Recall    : {macro_recall:.6f}")
    print(f"Macro F1        : {macro_f1:.6f}")
    print(f"Weighted F1     : {weighted_f1:.6f}")


# ================================================================
# DATAFRAME
# ================================================================

results_df = pd.DataFrame(
    all_class_results
)


# ================================================================
# SAVE RAW PER-CLASS RESULTS
# ================================================================

raw_results_file = os.path.join(
    REPORT_DIR,
    "xgboost_per_class_stability_results.csv"
)

results_df.to_csv(
    raw_results_file,
    index=False
)

print(
    f"\nSaved raw per-class results:\n"
    f"{raw_results_file}"
)


# ================================================================
# CALCULATE PER-CLASS STABILITY STATISTICS
# ================================================================

print("\n" + "=" * 70)
print("PER-CLASS STABILITY STATISTICS")
print("=" * 70)

stability_rows = []

for class_name in class_names:

    class_df = results_df[
        results_df["class"] == class_name
    ]

    precision_values = class_df["precision"].values
    recall_values = class_df["recall"].values
    f1_values = class_df["f1_score"].values

    supports = class_df["support"].values

    row = {
        "class": class_name,

        "precision_mean": float(
            np.mean(precision_values)
        ),
        "precision_std": float(
            np.std(precision_values)
        ),

        "recall_mean": float(
            np.mean(recall_values)
        ),
        "recall_std": float(
            np.std(recall_values)
        ),

        "f1_mean": float(
            np.mean(f1_values)
        ),
        "f1_std": float(
            np.std(f1_values)
        ),

        "min_f1": float(
            np.min(f1_values)
        ),
        "max_f1": float(
            np.max(f1_values)
        ),

        "average_support": float(
            np.mean(supports)
        )
    }

    stability_rows.append(row)


stability_df = pd.DataFrame(
    stability_rows
)


# ================================================================
# SAVE STABILITY TABLE
# ================================================================

stability_file = os.path.join(
    REPORT_DIR,
    "xgboost_per_class_stability_summary.csv"
)

stability_df.to_csv(
    stability_file,
    index=False
)

print(
    f"\nSaved per-class stability summary:\n"
    f"{stability_file}"
)


# ================================================================
# DISPLAY IMPORTANT CLASSES
# ================================================================

print("\n" + "=" * 70)
print("CLASS-WISE STABILITY SUMMARY")
print("=" * 70)

display_df = stability_df[
    [
        "class",
        "f1_mean",
        "f1_std",
        "min_f1",
        "max_f1",
        "average_support"
    ]
].copy()

display_df = display_df.sort_values(
    "f1_mean"
)

print(
    display_df.to_string(
        index=False,
        formatters={
            "f1_mean": "{:.4f}".format,
            "f1_std": "{:.4f}".format,
            "min_f1": "{:.4f}".format,
            "max_f1": "{:.4f}".format,
            "average_support": "{:.1f}".format
        }
    )
)


# ================================================================
# OVERALL RUN STABILITY
# ================================================================

run_df = pd.DataFrame(
    run_summaries
)

overall_statistics = {}

for metric in [
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1"
]:

    values = run_df[metric].values

    overall_statistics[metric] = {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values))
    }


# ================================================================
# SAVE JSON SUMMARY
# ================================================================

summary = {
    "experiment": "XGBoost per-class stability analysis",

    "description": (
        "Repeated stratified sampling using three random states "
        "to evaluate whether individual attack-class performance "
        "is stable across different training samples."
    ),

    "random_states": SEEDS,

    "sample_size": SAMPLE_SIZE,

    "validation_size": VALIDATION_SIZE,

    "predictor_features": len(feature_columns),

    "number_of_classes": number_of_classes,

    "class_names": class_names.tolist(),

    "overall_run_statistics": overall_statistics,

    "per_class_stability_file": stability_file,

    "raw_results_file": raw_results_file
}

summary_file = os.path.join(
    REPORT_DIR,
    "xgboost_per_class_stability_summary.json"
)

with open(
    summary_file,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )

print(
    f"\nSaved JSON summary:\n"
    f"{summary_file}"
)


# ================================================================
# FINAL VALIDATION
# ================================================================

print("\n" + "=" * 70)
print("FINAL VALIDATION")
print("=" * 70)

if len(run_summaries) == len(SEEDS):
    print(
        f"PASS | Completed {len(SEEDS)} runs"
    )
else:
    raise RuntimeError(
        "Incorrect number of completed runs."
    )

if len(stability_df) == number_of_classes:
    print(
        f"PASS | {number_of_classes} classes analyzed"
    )
else:
    raise RuntimeError(
        "Not all classes were analyzed."
    )

if os.path.exists(raw_results_file):
    print("PASS | Raw per-class results exist")
else:
    raise RuntimeError(
        "Raw results file missing."
    )

if os.path.exists(stability_file):
    print("PASS | Stability summary CSV exists")
else:
    raise RuntimeError(
        "Stability CSV missing."
    )

if os.path.exists(summary_file):
    print("PASS | Stability JSON exists")
else:
    raise RuntimeError(
        "Stability JSON missing."
    )

print("\n" + "=" * 70)
print("STEP 23 COMPLETED SUCCESSFULLY")
print("=" * 70)