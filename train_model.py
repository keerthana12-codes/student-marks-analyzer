"""
train_model.py
---------------
Loads data/student_marks.csv, explores it, trains two regression models
(Linear Regression and Random Forest), compares them, and saves the
best-performing model plus evaluation plots.

Run:
    python train_model.py
Outputs:
    outputs/correlation_heatmap.png
    outputs/predicted_vs_actual.png
    outputs/feature_importance.png
    models/best_model.joblib
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = os.path.join("data", "student_marks.csv")
MODELS_DIR = "models"
OUTPUTS_DIR = "outputs"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# --- 1. Load data -----------------------------------------------------------
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"{DATA_PATH} not found. Run `python generate_data.py` first, "
        "or replace it with your own CSV using the same column names."
    )

df = pd.read_csv(DATA_PATH)
print("Loaded data:", df.shape)
print(df.describe(include="all"))

TARGET = "final_marks"
NUMERIC_FEATURES = [
    "study_hours_per_week",
    "attendance_percentage",
    "previous_marks",
    "sleep_hours",
    "assignments_completed_pct",
    "extracurricular_hours",
]
CATEGORICAL_FEATURES = ["parental_support"]

X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y = df[TARGET]

# --- 2. EDA: correlation heatmap --------------------------------------------
plt.figure(figsize=(8, 6))
corr = df[NUMERIC_FEATURES + [TARGET]].corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "correlation_heatmap.png"), dpi=150)
plt.close()
print("Saved outputs/correlation_heatmap.png")

# --- 3. Train/test split -----------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- 4. Preprocessing + model pipelines -------------------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", NUMERIC_FEATURES),
        ("cat", OneHotEncoder(drop="first"), CATEGORICAL_FEATURES),
    ]
)

models = {
    "Linear Regression": Pipeline([
        ("preprocess", preprocessor),
        ("model", LinearRegression()),
    ]),
    "Random Forest": Pipeline([
        ("preprocess", preprocessor),
        ("model", RandomForestRegressor(n_estimators=300, random_state=42)),
    ]),
}

results = {}
for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    results[name] = {"pipeline": pipe, "preds": preds, "mae": mae, "rmse": rmse, "r2": r2}
    print(f"\n{name}:")
    print(f"  MAE  = {mae:.2f}")
    print(f"  RMSE = {rmse:.2f}")
    print(f"  R^2  = {r2:.3f}")

# --- 5. Pick best model by R^2 ------------------------------------------------
best_name = max(results, key=lambda n: results[n]["r2"])
best = results[best_name]
print(f"\nBest model: {best_name} (R^2 = {best['r2']:.3f})")

joblib.dump(best["pipeline"], os.path.join(MODELS_DIR, "best_model.joblib"))
print(f"Saved models/best_model.joblib ({best_name})")

# --- 6. Plot predicted vs actual for best model ------------------------------
plt.figure(figsize=(6, 6))
plt.scatter(y_test, best["preds"], alpha=0.6, edgecolor="k")
lims = [0, 100]
plt.plot(lims, lims, "r--", label="Perfect prediction")
plt.xlabel("Actual final marks")
plt.ylabel("Predicted final marks")
plt.title(f"Predicted vs Actual ({best_name})")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "predicted_vs_actual.png"), dpi=150)
plt.close()
print("Saved outputs/predicted_vs_actual.png")

# --- 7. Feature importance (Random Forest only, if it's the best or for comparison) --
rf_pipe = models["Random Forest"]
rf_model = rf_pipe.named_steps["model"]
feature_names = NUMERIC_FEATURES + list(
    rf_pipe.named_steps["preprocess"]
    .named_transformers_["cat"]
    .get_feature_names_out(CATEGORICAL_FEATURES)
)
importances = rf_model.feature_importances_
order = np.argsort(importances)[::-1]

plt.figure(figsize=(8, 5))
plt.bar(range(len(importances)), importances[order])
plt.xticks(range(len(importances)), [feature_names[i] for i in order], rotation=45, ha="right")
plt.ylabel("Importance")
plt.title("Feature Importance (Random Forest)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUTS_DIR, "feature_importance.png"), dpi=150)
plt.close()
print("Saved outputs/feature_importance.png")

print("\nDone. Open the outputs/ folder to view the charts.")
