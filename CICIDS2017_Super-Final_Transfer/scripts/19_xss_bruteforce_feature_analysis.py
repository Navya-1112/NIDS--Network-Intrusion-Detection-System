import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import LabelEncoder


# ==============================================================
# STEP 19 — XSS VS WEB ATTACK BRUTE FORCE FEATURE ANALYSIS
# ==============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_FILE = PROJECT_ROOT / "data" / "cleaned" / "train.parquet"
REPORT_DIR = PROJECT_ROOT / "reports" / "targeted_xss"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("STEP 19 — XSS VS WEB ATTACK BRUTE FORCE FEATURE ANALYSIS")
print("=" * 70)

print(f"Project root : {PROJECT_ROOT}")
print(f"Train file   : {TRAIN_FILE}")
print(f"Report dir   : {REPORT_DIR}")

# --------------------------------------------------------------
# 1. Read training data
# --------------------------------------------------------------

print("\nReading training data...")

df = pd.read_parquet(TRAIN_FILE)

print(f"Original training shape: {df.shape}")

# --------------------------------------------------------------
# 2. Keep only the two difficult classes
# --------------------------------------------------------------

TARGET_CLASSES = [
    "Web Attack - Brute Force",
    "Web Attack - XSS"
]

print("\nFiltering target classes...")

df = df[df["Label"].isin(TARGET_CLASSES)].copy()

print("\nTargeted dataset:")
print(df["Label"].value_counts())

print(f"\nTargeted shape: {df.shape}")

# --------------------------------------------------------------
# 3. Separate features and labels
# --------------------------------------------------------------

X = df.drop(columns=["Label"])
y = df["Label"]

print(f"\nNumber of predictor features: {X.shape[1]}")

# --------------------------------------------------------------
# 4. Convert feature values to numeric
# --------------------------------------------------------------

print("\nConverting features to numeric...")

X = X.apply(pd.to_numeric, errors="coerce")

# Replace invalid values
X = X.replace([np.inf, -np.inf], np.nan)

# Fill missing values with column medians
X = X.fillna(X.median(numeric_only=True))

# Any columns still containing NaN
X = X.fillna(0)

# --------------------------------------------------------------
# 5. Encode labels
# --------------------------------------------------------------

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

print("\nEncoded classes:")

for i, cls in enumerate(encoder.classes_):
    print(f"{i} -> {cls}")

# --------------------------------------------------------------
# 6. Calculate Mutual Information
# --------------------------------------------------------------

print("\nCalculating feature importance using Mutual Information...")
print("This may take some time.")

mi_scores = mutual_info_classif(
    X.astype(np.float32),
    y_encoded,
    random_state=42
)

feature_analysis = pd.DataFrame({
    "feature": X.columns,
    "mutual_information": mi_scores
})

feature_analysis = feature_analysis.sort_values(
    "mutual_information",
    ascending=False
).reset_index(drop=True)

# --------------------------------------------------------------
# 7. Add percentage-style ranking
# --------------------------------------------------------------

feature_analysis["rank"] = np.arange(
    1,
    len(feature_analysis) + 1
)

# --------------------------------------------------------------
# 8. Save complete feature ranking
# --------------------------------------------------------------

feature_file = REPORT_DIR / "xss_bruteforce_feature_importance.csv"

feature_analysis[
    ["rank", "feature", "mutual_information"]
].to_csv(feature_file, index=False)

print(f"\nSaved feature ranking:")
print(feature_file)

# --------------------------------------------------------------
# 9. Save top 20 features
# --------------------------------------------------------------

top20 = feature_analysis.head(20)

top20_file = REPORT_DIR / "xss_bruteforce_top20_features.csv"

top20.to_csv(top20_file, index=False)

print(f"Saved top 20 features:")
print(top20_file)

# --------------------------------------------------------------
# 10. Print top 20
# --------------------------------------------------------------

print("\n" + "=" * 70)
print("TOP 20 FEATURES FOR XSS VS WEB ATTACK BRUTE FORCE")
print("=" * 70)

print(
    top20[
        ["rank", "feature", "mutual_information"]
    ].to_string(index=False)
)

# --------------------------------------------------------------
# 11. Save summary
# --------------------------------------------------------------

summary = {
    "experiment": "XSS vs Web Attack - Brute Force feature analysis",
    "dataset": "CIC-IDS2017 cleaned training dataset",
    "target_classes": TARGET_CLASSES,
    "training_rows": int(len(df)),
    "predictor_features": int(X.shape[1]),
    "random_state": 42,
    "method": "Mutual Information",
    "top_features": [
        {
            "rank": int(row["rank"]),
            "feature": row["feature"],
            "mutual_information": float(
                row["mutual_information"]
            )
        }
        for _, row in top20.iterrows()
    ]
}

summary_file = REPORT_DIR / "xss_bruteforce_feature_analysis_summary.json"

with open(summary_file, "w") as f:
    json.dump(summary, f, indent=4)

print(f"\nSaved summary:")
print(summary_file)

# --------------------------------------------------------------
# 12. Final validation
# --------------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL VALIDATION")
print("=" * 70)

checks = [
    ("Feature importance file", feature_file.exists()),
    ("Top 20 feature file", top20_file.exists()),
    ("Summary JSON", summary_file.exists()),
    ("Two target classes", len(encoder.classes_) == 2),
    ("63 predictor features", X.shape[1] == 63),
]

for name, result in checks:
    status = "PASS" if result else "FAIL"
    print(f"{status} | {name}")

print("\n" + "=" * 70)
print("STEP 19 COMPLETED SUCCESSFULLY")
print("=" * 70)