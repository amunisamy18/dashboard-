"""
AI-Based Retail Demand Shock Prediction — Full Pipeline
Team: TECH VANTA

Covers the complete datathon workflow:
 1. Load dataset
 2. Data Cleaning
 3. EDA
 4. Feature Engineering
 5. XGBoost Demand Forecasting (train/test split)
 6. Model Evaluation
 7. Isolation Forest Demand Shock Detection
 8. SHAP Explainability
 9. Business Insights & Recommendations
10. Export results for the dashboard (Streamlit / Power BI)

Run in Jupyter Notebook. Requires: pandas, numpy, scikit-learn, xgboost, shap,
matplotlib, seaborn
    pip install pandas numpy scikit-learn xgboost shap matplotlib seaborn
"""

import sys
from pathlib import Path
import joblib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    classification_report, confusion_matrix
)
import xgboost as xgb
import shap

RANDOM_STATE = 42
TRAIN_SIZE = 0.8          # change to 0.7 for a 70/30 split

# Resolve the CSV relative to THIS SCRIPT's folder, not whatever directory
# the terminal happens to be in. This is what was causing the
# FileNotFoundError: it was looking in the terminal's current working dir.
SCRIPT_DIR = Path(__file__).resolve().parent
DATA_PATH = SCRIPT_DIR / "retail_demand_shock_dataset.csv"

sns.set_style("whitegrid")


# ============================================================
# STEP 1: DATASET RELEASE / LOAD
# ============================================================
print("=" * 70)
print("STEP 1: LOADING DATA")
print("=" * 70)

if not DATA_PATH.exists():
    print(f"\nERROR: Could not find the dataset at:\n  {DATA_PATH}\n")
    print("Fix options:")
    print(f"  1. Copy 'retail_demand_shock_dataset.csv' into:\n       {SCRIPT_DIR}")
    print("  2. Or run generate_dataset.py first to create a synthetic")
    print("     sample file with the right columns, e.g.:")
    print(f"       python generate_dataset.py")
    sys.exit(1)

df = pd.read_csv(DATA_PATH)
print(f"Shape: {df.shape}")
print(df.dtypes)


# ============================================================
# STEP 2: DATA CLEANING
# ============================================================
print("\n" + "=" * 70)
print("STEP 2: DATA CLEANING")
print("=" * 70)

df["date"] = pd.to_datetime(df["date"])

before = len(df)
df = df.drop_duplicates()
print(f"Removed {before - len(df)} duplicate rows")

print("\nMissing values before cleaning:")
print(df.isnull().sum()[df.isnull().sum() > 0])

# Categorical missing -> meaningful "None" category (absence of an event/holiday IS information)
df["holiday_name"] = df["holiday_name"].fillna("None")
df["local_event_type"] = df["local_event_type"].fillna("None")

# Numeric missing -> median within the same product category, fallback to global median
numeric_fill_cols = [
    "temperature_celsius", "rainfall_mm", "social_media_mentions",
    "competitor_price_change_pct", "economic_index", "marketing_spend",
    "website_traffic",
]
for col in numeric_fill_cols:
    df[col] = df[col].fillna(df.groupby("product_category")[col].transform("median"))
    df[col] = df[col].fillna(df[col].median())

# Fix outliers: clip physically impossible values (e.g. negative price/units)
df["unit_price"] = df["unit_price"].clip(lower=0)
df["actual_units_sold"] = df["actual_units_sold"].clip(lower=0)
df["discount_percentage"] = df["discount_percentage"].clip(0, 100)

print("\nMissing values after cleaning:", df.isnull().sum().sum())
print("Final shape after cleaning:", df.shape)


# ============================================================
# STEP 3: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================
print("\n" + "=" * 70)
print("STEP 3: EDA")
print("=" * 70)

print(df["actual_units_sold"].describe())
print("\nDemand shock distribution:")
print(df["is_demand_shock"].value_counts(normalize=True))
print("\nShock type distribution:")
print(df["demand_shock_type"].value_counts())

fig, axes = plt.subplots(2, 2, figsize=(13, 10))

daily = df.groupby(df["date"].dt.to_period("M"))["actual_units_sold"].sum()
daily.index = daily.index.to_timestamp()
axes[0, 0].plot(daily.index, daily.values, color="teal")
axes[0, 0].set_title("Total Units Sold by Month")
axes[0, 0].tick_params(axis="x", rotation=45)

sns.boxplot(data=df, x="product_category", y="actual_units_sold", ax=axes[0, 1])
axes[0, 1].set_title("Units Sold by Category")
axes[0, 1].tick_params(axis="x", rotation=75)

corr_cols = ["unit_price", "discount_percentage", "temperature_celsius",
             "rainfall_mm", "social_media_mentions", "marketing_spend",
             "website_traffic", "inventory_level", "actual_units_sold",
             "demand_shock_score"]
sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=axes[1, 0])
axes[1, 0].set_title("Correlation Heatmap")

shock_rate = df.groupby("product_category")["is_demand_shock"].mean().sort_values()
shock_rate.plot(kind="barh", ax=axes[1, 1], color="orange")
axes[1, 1].set_title("Demand Shock Rate by Category")

plt.tight_layout()
plt.savefig(SCRIPT_DIR / "eda_overview.png", dpi=120)
print("Saved: eda_overview.png")
plt.close()


# ============================================================
# STEP 4: FEATURE ENGINEERING
# ============================================================
print("\n" + "=" * 70)
print("STEP 4: FEATURE ENGINEERING")
print("=" * 70)

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["day"] = df["date"].dt.day
df["day_of_week_num"] = df["date"].dt.dayofweek
df["is_month_start"] = df["date"].dt.is_month_start.astype(int)
df["is_month_end"] = df["date"].dt.is_month_end.astype(int)
df["price_after_discount"] = df["unit_price"] * (1 - df["discount_percentage"] / 100)
df["price_gap_vs_competitor"] = df["unit_price"] * (df["competitor_price_change_pct"] / 100)

bool_cols = ["is_weekend", "promotion_flag", "holiday_flag", "local_event_flag", "stockout_flag"]
for c in bool_cols:
    df[c] = df[c].astype(int)

# Low-cardinality categoricals -> label encode
low_card_cols = ["day_of_week", "store_region", "store_tier", "product_category", "weather_condition"]
encoders = {}
for c in low_card_cols:
    le = LabelEncoder()
    df[c + "_enc"] = le.fit_transform(df[c].astype(str))
    encoders[c] = le

# High-cardinality categoricals (store/product IDs, names, events) -> frequency encoding
high_card_cols = ["store_id", "store_city", "product_id", "product_name",
                   "holiday_name", "local_event_type"]
for c in high_card_cols:
    freq_map = df[c].value_counts(normalize=True)
    df[c + "_freq"] = df[c].map(freq_map)

print("Engineered features added.")

# Columns that leak the target or are identifiers/raw text -> excluded from X
leakage_and_id_cols = (
    ["record_id", "date", "expected_demand_units", "revenue",
     "demand_shock_score", "demand_shock_type", "is_demand_shock"]
    + low_card_cols + high_card_cols
)

TARGET = "actual_units_sold"
feature_cols = [c for c in df.columns if c not in leakage_and_id_cols + [TARGET]]
X = df[feature_cols]
y = df[TARGET]
print(f"Final feature count: {X.shape[1]}")
print(feature_cols)


# ============================================================
# STEP 5: TRAIN / TEST SPLIT + XGBOOST FORECASTING
# ============================================================
print("\n" + "=" * 70)
print(f"STEP 5: TRAIN ({int(TRAIN_SIZE*100)}%) / TEST ({int((1-TRAIN_SIZE)*100)}%) SPLIT + XGBOOST")
print("=" * 70)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, train_size=TRAIN_SIZE, random_state=RANDOM_STATE
)
print(f"Train rows: {len(X_train)}  |  Test rows: {len(X_test)}")

xgb_model = xgb.XGBRegressor(
    n_estimators=400,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)
xgb_model.fit(X_train, y_train)
y_pred = xgb_model.predict(X_test)


# ============================================================
# STEP 6: MODEL EVALUATION
# ============================================================
print("\n" + "=" * 70)
print("STEP 6: MODEL EVALUATION")
print("=" * 70)

mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)
mape = np.mean(np.abs((y_test - y_pred) / y_test.replace(0, np.nan))) * 100

print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.3f}")
print(f"MAPE : {mape:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(y_test, y_pred, s=4, alpha=0.3, color="steelblue")
lims = [0, max(y_test.max(), y_pred.max())]
axes[0].plot(lims, lims, "r--")
axes[0].set_xlabel("Actual Units Sold")
axes[0].set_ylabel("Predicted Units Sold")
axes[0].set_title(f"Actual vs Predicted (R2={r2:.3f})")

residuals = y_test.values - y_pred
axes[1].hist(residuals, bins=60, color="salmon")
axes[1].set_title("Residual Distribution")
axes[1].set_xlabel("Actual - Predicted")

plt.tight_layout()
plt.savefig(SCRIPT_DIR / "model_evaluation.png", dpi=120)
print("Saved: model_evaluation.png")
plt.close()

# feature importance
imp = pd.Series(xgb_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\nTop 10 important features:\n", imp.head(10))


# ============================================================
# STEP 7: DEMAND SHOCK DETECTION (ISOLATION FOREST)
# ============================================================
print("\n" + "=" * 70)
print("STEP 7: DEMAND SHOCK DETECTION")
print("=" * 70)

# Shocks show up as large forecast errors -> feed residual + context features to Isolation Forest
test_idx = X_test.index
shock_features = pd.DataFrame({
    "residual": residuals,
    "residual_pct": residuals / y_test.replace(0, np.nan).values,
    "promotion_flag": X_test["promotion_flag"].values,
    "holiday_flag": X_test["holiday_flag"].values,
    "social_media_mentions": X_test["social_media_mentions"].values,
}).fillna(0)

iso_forest = IsolationForest(contamination=0.2, random_state=RANDOM_STATE, n_jobs=-1)
iso_forest.fit(shock_features)
raw_pred = iso_forest.predict(shock_features)          # -1 = anomaly/shock, 1 = normal
predicted_shock = (raw_pred == -1).astype(int)

true_shock = df.loc[test_idx, "is_demand_shock"].astype(int).values
print(classification_report(true_shock, predicted_shock, target_names=["No Shock", "Shock"]))
print("Confusion matrix:\n", confusion_matrix(true_shock, predicted_shock))


# ============================================================
# STEP 8: SHAP EXPLAINABILITY
# ============================================================
print("\n" + "=" * 70)
print("STEP 8: SHAP EXPLAINABILITY")
print("=" * 70)

explainer = shap.TreeExplainer(xgb_model)
sample = X_test.sample(min(2000, len(X_test)), random_state=RANDOM_STATE)  # sample for speed
shap_values = explainer.shap_values(sample)

plt.figure()
shap.summary_plot(shap_values, sample, show=False)
plt.tight_layout()
plt.savefig(SCRIPT_DIR / "shap_summary.png", dpi=120)
print("Saved: shap_summary.png")
plt.close()

plt.figure()
shap.summary_plot(shap_values, sample, plot_type="bar", show=False)
plt.tight_layout()
plt.savefig(SCRIPT_DIR / "shap_feature_importance.png", dpi=120)
print("Saved: shap_feature_importance.png")
plt.close()


# ============================================================
# STEP 9: BUSINESS INSIGHTS & RECOMMENDATIONS
# ============================================================
print("\n" + "=" * 70)
print("STEP 9: BUSINESS INSIGHTS")
print("=" * 70)

results = X_test.copy()
results["actual_units_sold"] = y_test.values
results["predicted_units_sold"] = y_pred
results["predicted_shock"] = predicted_shock
results["true_shock"] = true_shock
results["product_id"] = df.loc[test_idx, "product_id"].values
results["store_id"] = df.loc[test_idx, "store_id"].values
results["product_name"] = df.loc[test_idx, "product_name"].values

def recommend(row):
    if row["predicted_shock"] == 1 and row["predicted_units_sold"] > row["actual_units_sold"]:
        gain = (row["predicted_units_sold"] / max(row["actual_units_sold"], 1) - 1) * 100
        return f"Demand spike likely for {row['product_name']} — increase inventory by ~{min(gain,50):.0f}% and add extra staff."
    elif row["predicted_shock"] == 1:
        return f"Demand drop likely for {row['product_name']} — reduce next restock and reallocate staff elsewhere."
    return "Normal demand expected — maintain current stock levels."

results["recommendation"] = results.apply(recommend, axis=1)
print(results[results["predicted_shock"] == 1][
    ["product_name", "store_id", "actual_units_sold", "predicted_units_sold", "recommendation"]
].head(10).to_string(index=False))


# ============================================================
# STEP 10: EXPORT FOR DASHBOARD
# ============================================================
print("\n" + "=" * 70)
print("STEP 10: EXPORTING RESULTS")
print("=" * 70)

results.to_csv(SCRIPT_DIR / "dashboard_results.csv", index=False)
imp.reset_index().rename(columns={"index": "feature", 0: "importance"}).to_csv(
    SCRIPT_DIR / "feature_importance.csv", index=False
)
print("Saved: dashboard_results.csv, feature_importance.csv")

# ============================================================
# STEP 11: EXPORT MODELS FOR LIVE DASHBOARD
# ============================================================
print("\n" + "=" * 70)
print("STEP 11: EXPORTING MODELS")
print("=" * 70)

joblib.dump(xgb_model, SCRIPT_DIR / "xgb_model.pkl")
joblib.dump(iso_forest, SCRIPT_DIR / "iso_forest.pkl")
joblib.dump(encoders, SCRIPT_DIR / "encoders.pkl")
joblib.dump(feature_cols, SCRIPT_DIR / "feature_cols.pkl")

# Save raw test data for baseline in simulator
X_test_export = X_test.copy()
X_test_export["product_name"] = df.loc[test_idx, "product_name"].values
X_test_export["store_id"] = df.loc[test_idx, "store_id"].values
X_test_export.to_csv(SCRIPT_DIR / "x_test_baseline.csv", index=False)

print("Saved: xgb_model.pkl, iso_forest.pkl, encoders.pkl, feature_cols.pkl, x_test_baseline.csv")

print("\nPipeline complete.")