import json
from pathlib import Path

import pandas as pd


# ================================================================
# STEP 25 — FINAL EXPERIMENTAL RESULTS CONSOLIDATION
# ================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORTS = PROJECT_ROOT / "reports"
MULTICLASS = REPORTS / "multiclass"
STABILITY = MULTICLASS / "stability"
TARGETED = REPORTS / "targeted_xss"

FINAL_DIR = REPORTS / "final"
FINAL_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 70)
print("STEP 25 — FINAL EXPERIMENTAL RESULTS CONSOLIDATION")
print("=" * 70)

print(f"Project root : {PROJECT_ROOT}")
print(f"Final report : {FINAL_DIR}")


# ================================================================
# HELPER
# ================================================================

def read_csv(path):
    if path.exists():
        return pd.read_csv(path)
    print(f"WARNING | Missing file: {path}")
    return None


def read_json(path):
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    print(f"WARNING | Missing file: {path}")
    return None


# ================================================================
# 1. MULTICLASS MODEL COMPARISON
# ================================================================

print("\n" + "=" * 70)
print("1. MULTICLASS MODEL COMPARISON")
print("=" * 70)

model_comparison = read_csv(
    MULTICLASS / "multiclass_experiment_summary.csv"
)

if model_comparison is not None:
    model_comparison.to_csv(
        FINAL_DIR / "final_model_comparison.csv",
        index=False
    )

    print(model_comparison[
        [
            "model",
            "training_time_seconds",
            "inference_time_seconds",
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1"
        ]
    ].to_string(index=False))


# ================================================================
# 2. XGBOOST CLASS-WISE PERFORMANCE
# ================================================================

print("\n" + "=" * 70)
print("2. XGBOOST CLASS-WISE PERFORMANCE")
print("=" * 70)

xgb_classes = read_csv(
    MULTICLASS / "xgboost_per_attack_analysis.csv"
)

if xgb_classes is not None:
    xgb_classes.to_csv(
        FINAL_DIR / "final_xgboost_class_performance.csv",
        index=False
    )

    display_cols = [
        "label",
        "precision",
        "recall",
        "f1-score",
        "support"
    ]

    available = [c for c in display_cols if c in xgb_classes.columns]

    print(
        xgb_classes[available]
        .sort_values("f1-score")
        .to_string(index=False)
    )


# ================================================================
# 3. DIFFICULT CLASS-PAIR ANALYSIS
# ================================================================

print("\n" + "=" * 70)
print("3. DIFFICULT CLASS-PAIR ANALYSIS")
print("=" * 70)

difficult_pairs = read_csv(
    TARGETED / "pair_comparison" /
    "difficult_class_pair_comparison.csv"
)

if difficult_pairs is not None:
    difficult_pairs.to_csv(
        FINAL_DIR / "final_difficult_pairs.csv",
        index=False
    )

    print(difficult_pairs.to_string(index=False))


# ================================================================
# 4. XSS FEATURE ANALYSIS
# ================================================================

print("\n" + "=" * 70)
print("4. XSS VS BRUTE FORCE FEATURE ANALYSIS")
print("=" * 70)

feature_analysis = read_csv(
    TARGETED / "xss_bruteforce_feature_importance.csv"
)

if feature_analysis is not None:
    feature_analysis.to_csv(
        FINAL_DIR / "final_feature_analysis.csv",
        index=False
    )

    print("\nTop 20 features:")

    print(
        feature_analysis.head(20).to_string(index=False)
    )


# ================================================================
# 5. FEATURE SELECTION ANALYSIS
# ================================================================

feature_selection = read_csv(
    TARGETED / "feature_selection" /
    "xss_bruteforce_feature_selection_comparison.csv"
)

if feature_selection is not None:

    feature_selection.to_csv(
        FINAL_DIR / "final_feature_selection.csv",
        index=False
    )

    print("\nFeature selection comparison:")
    print(feature_selection.to_string(index=False))


# ================================================================
# 6. XSS THRESHOLD ANALYSIS
# ================================================================

print("\n" + "=" * 70)
print("5. XSS THRESHOLD ANALYSIS")
print("=" * 70)

threshold_results = read_csv(
    TARGETED / "threshold_analysis" /
    "xss_threshold_results.csv"
)

threshold_summary = read_json(
    TARGETED / "threshold_analysis" /
    "xss_threshold_summary.json"
)

if threshold_results is not None:
    threshold_results.to_csv(
        FINAL_DIR / "final_threshold_analysis.csv",
        index=False
    )

    print(threshold_results.to_string(index=False))


# ================================================================
# 7. XGBOOST STABILITY ANALYSIS
# ================================================================

print("\n" + "=" * 70)
print("6. XGBOOST STABILITY ANALYSIS")
print("=" * 70)

stability_results = read_csv(
    STABILITY / "xgboost_stability_results.csv"
)

stability_summary = read_json(
    STABILITY / "xgboost_stability_summary.json"
)

if stability_results is not None:
    stability_results.to_csv(
        FINAL_DIR / "final_stability_analysis.csv",
        index=False
    )

    print(stability_results.to_string(index=False))


# ================================================================
# 8. PER-CLASS STABILITY
# ================================================================

print("\n" + "=" * 70)
print("7. PER-CLASS STABILITY ANALYSIS")
print("=" * 70)

per_class_stability = read_csv(
    STABILITY / "xgboost_per_class_stability_results.csv"
)

per_class_summary = read_csv(
    STABILITY / "xgboost_per_class_stability_summary.csv"
)

if per_class_stability is not None:

    per_class_stability.to_csv(
        FINAL_DIR / "final_per_class_stability.csv",
        index=False
    )

    print(
        per_class_stability.to_string(index=False)
    )

if per_class_summary is not None:

    per_class_summary.to_csv(
        FINAL_DIR / "final_per_class_stability_summary.csv",
        index=False
    )


# ================================================================
# 9. CREATE FINAL JSON SUMMARY
# ================================================================

print("\n" + "=" * 70)
print("8. CREATING FINAL JSON SUMMARY")
print("=" * 70)

final_summary = {
    "project": "CICIDS2017 Multiclass Supervised IDS",
    "step": 25,

    "dataset": {
        "training_rows": 1851049,
        "testing_rows": 462761,
        "predictor_features": 63,
        "classes": 15
    },

    "multiclass_models": {},

    "xgboost_analysis": {
        "per_class_analysis_available": xgb_classes is not None,
        "stability_analysis_available": stability_results is not None,
        "per_class_stability_available":
            per_class_stability is not None
    },

    "targeted_analysis": {
        "xss_vs_bruteforce": True,
        "feature_importance": feature_analysis is not None,
        "feature_selection": feature_selection is not None,
        "threshold_analysis": threshold_results is not None,
        "difficult_class_pairs": difficult_pairs is not None
    }
}


# Add model metrics
if model_comparison is not None:

    for _, row in model_comparison.iterrows():

        model_name = str(row["model"])

        final_summary["multiclass_models"][model_name] = {
            "accuracy": float(row["accuracy"]),
            "macro_precision": float(row["macro_precision"]),
            "macro_recall": float(row["macro_recall"]),
            "macro_f1": float(row["macro_f1"]),
            "weighted_f1": float(row["weighted_f1"])
        }


# Add threshold findings
if threshold_summary is not None:

    final_summary["targeted_analysis"]["threshold_analysis"] = {
        "default_threshold_0_50":
            threshold_summary.get("default_threshold_0_50"),

        "best_f1":
            threshold_summary.get("best_f1"),

        "best_recall":
            threshold_summary.get("best_recall"),

        "best_precision":
            threshold_summary.get("best_precision")
    }


with open(
    FINAL_DIR / "final_experimental_summary.json",
    "w"
) as f:

    json.dump(
        final_summary,
        f,
        indent=4
    )


print(
    f"Saved: {FINAL_DIR / 'final_experimental_summary.json'}"
)


# ================================================================
# 10. CREATE HUMAN-READABLE FINAL REPORT
# ================================================================

print("\n" + "=" * 70)
print("9. CREATING HUMAN-READABLE FINAL REPORT")
print("=" * 70)


report_lines = []

report_lines.append(
    "CICIDS2017 MULTICLASS SUPERVISED IDS — FINAL EXPERIMENTAL REPORT"
)

report_lines.append("=" * 70)
report_lines.append("")


# Dataset
report_lines.append("1. DATASET AND EXPERIMENT SETUP")
report_lines.append("-" * 70)
report_lines.append(
    "Training samples : 1,851,049"
)
report_lines.append(
    "Testing samples  : 462,761"
)
report_lines.append(
    "Predictor features : 63"
)
report_lines.append(
    "Number of classes : 15"
)
report_lines.append("")


# Models
report_lines.append("2. MULTICLASS MODEL COMPARISON")
report_lines.append("-" * 70)

if model_comparison is not None:

    for _, row in model_comparison.iterrows():

        report_lines.append(
            f"{row['model']}: "
            f"Accuracy={row['accuracy']:.4f}, "
            f"Macro F1={row['macro_f1']:.4f}, "
            f"Weighted F1={row['weighted_f1']:.4f}"
        )

report_lines.append("")


# Best model
if model_comparison is not None:

    best_row = model_comparison.loc[
        model_comparison["macro_f1"].idxmax()
    ]

    report_lines.append("3. BEST MULTICLASS MODEL")
    report_lines.append("-" * 70)
    report_lines.append(
        f"Best model by Macro F1: {best_row['model']}"
    )
    report_lines.append(
        f"Macro F1: {best_row['macro_f1']:.4f}"
    )
    report_lines.append(
        f"Accuracy: {best_row['accuracy']:.4f}"
    )
    report_lines.append("")


# XGBoost
report_lines.append("4. XGBOOST CLASS-WISE FINDINGS")
report_lines.append("-" * 70)

if xgb_classes is not None:

    weakest = xgb_classes.sort_values(
        "f1-score"
    ).head(5)

    report_lines.append(
        "Lowest-performing classes by F1:"
    )

    for _, row in weakest.iterrows():

        report_lines.append(
            f"- {row['label']}: "
            f"F1={row['f1-score']:.4f}, "
            f"Recall={row['recall']:.4f}, "
            f"Support={int(row['support'])}"
        )

report_lines.append("")


# Difficult pairs
report_lines.append("5. DIFFICULT CLASS-PAIR FINDINGS")
report_lines.append("-" * 70)

if difficult_pairs is not None:

    for _, row in difficult_pairs.iterrows():

        pair_name = row["pair"]

        report_lines.append(
            f"- {pair_name}: "
            f"Accuracy={row['accuracy']:.4f}, "
            f"F1={row['f1_score']:.4f}, "
            f"ROC-AUC={row['roc_auc']:.4f}"
        )

report_lines.append("")


# Feature analysis
report_lines.append("6. XSS VS BRUTE FORCE FEATURE ANALYSIS")
report_lines.append("-" * 70)

if feature_analysis is not None:

    top_features = feature_analysis.head(10)

    report_lines.append(
        "Top features based on Mutual Information:"
    )

    for _, row in top_features.iterrows():

        report_lines.append(
            f"- {row['feature']}: "
            f"{row['mutual_information']:.6f}"
        )

report_lines.append("")


# Threshold
report_lines.append("7. XSS DETECTION THRESHOLD ANALYSIS")
report_lines.append("-" * 70)

if threshold_summary is not None:

    default = threshold_summary.get(
        "default_threshold_0_50", {}
    )

    best_f1 = threshold_summary.get(
        "best_f1", {}
    )

    best_recall = threshold_summary.get(
        "best_recall", {}
    )

    report_lines.append(
        f"Default threshold 0.50: "
        f"Precision={default.get('precision', 0):.4f}, "
        f"Recall={default.get('recall', 0):.4f}, "
        f"F1={default.get('f1_score', 0):.4f}"
    )

    report_lines.append(
        f"Best F1 threshold: "
        f"{best_f1.get('threshold', 0):.1f}, "
        f"F1={best_f1.get('f1_score', 0):.4f}"
    )

    report_lines.append(
        f"Best recall threshold: "
        f"{best_recall.get('threshold', 0):.1f}, "
        f"Recall={best_recall.get('recall', 0):.4f}"
    )

report_lines.append("")


# Stability
report_lines.append("8. STABILITY ANALYSIS")
report_lines.append("-" * 70)

if stability_summary is not None:

    report_lines.append(
        "XGBoost stability experiment completed."
    )

    # Print scalar values if available
    for key, value in stability_summary.items():

        if isinstance(value, (int, float, str, bool)):

            report_lines.append(
                f"{key}: {value}"
            )

report_lines.append("")


# Final conclusion
report_lines.append("9. OVERALL CONCLUSION")
report_lines.append("-" * 70)

report_lines.append(
    "The multiclass experiments show that tree-based models "
    "perform substantially better than Logistic Regression and MLP "
    "for this CICIDS2017 feature representation."
)

report_lines.append(
    "XGBoost achieved the strongest overall multiclass performance "
    "among the evaluated models based on Macro F1."
)

report_lines.append(
    "However, class-wise analysis shows that overall accuracy alone "
    "does not represent performance equally across all attack types."
)

report_lines.append(
    "Web Attack - XSS, Web Attack - Brute Force and Bot remain "
    "more difficult classes compared with the major traffic classes."
)

report_lines.append(
    "The targeted XSS analysis demonstrates a precision-recall "
    "trade-off when changing the classification threshold."
)

report_lines.append(
    "Therefore, IDS evaluation should consider accuracy together "
    "with class-wise precision, recall, F1-score, confusion matrices "
    "and threshold-dependent detection performance."
)

report_lines.append("")


# Save report
report_path = FINAL_DIR / "FINAL_REPORT.txt"

with open(report_path, "w") as f:
    f.write("\n".join(report_lines))


print(f"Saved: {report_path}")


# ================================================================
# FINAL VALIDATION
# ================================================================

print("\n" + "=" * 70)
print("FINAL VALIDATION")
print("=" * 70)

required_files = [
    FINAL_DIR / "final_model_comparison.csv",
    FINAL_DIR / "final_xgboost_class_performance.csv",
    FINAL_DIR / "final_difficult_pairs.csv",
    FINAL_DIR / "final_threshold_analysis.csv",
    FINAL_DIR / "final_stability_analysis.csv",
    FINAL_DIR / "final_experimental_summary.json",
    FINAL_DIR / "FINAL_REPORT.txt",
]

all_pass = True

for file in required_files:

    if file.exists():

        print(f"PASS | {file.name}")

    else:

        print(f"WARNING | {file.name} missing")
        all_pass = False


print("\n" + "=" * 70)

if all_pass:
    print("STEP 25 COMPLETED SUCCESSFULLY")
else:
    print(
        "STEP 25 COMPLETED WITH WARNINGS "
        "(some optional input files were unavailable)"
    )

print("=" * 70)

print(f"\nFinal directory:")
print(FINAL_DIR)