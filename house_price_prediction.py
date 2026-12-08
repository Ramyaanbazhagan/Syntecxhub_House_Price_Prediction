"""
Syntecxhub ML Internship - Task 1, Project 1: House Price Prediction
Linear Regression on the California Housing dataset.

Run:  python house_price_prediction.py
Tip:  the "# %%" markers let VS Code / Jupyter treat each section as a cell.
Note: target (MedHouseVal) is in units of $100,000.
"""

# %% 1. Imports and setup
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save plots to files; remove this line in a notebook
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
os.makedirs("outputs", exist_ok=True)

# %% 2. Load the dataset
# Downloads once and caches locally. If you prefer a CSV (e.g. from Kaggle),
# replace with: df = pd.read_csv("housing.csv") and adjust TARGET below.
data = fetch_california_housing(as_frame=True)
df = data.frame.copy()
TARGET = "MedHouseVal"

print("Shape:", df.shape)
print(df.head(), "\n")
print(df.describe().T, "\n")

# %% 3. Clean the data
print("Missing values per column:\n", df.isna().sum(), "\n")
before = len(df)
df = df.drop_duplicates()
print(f"Duplicates removed: {before - len(df)}")

# The target is capped at 5.0 ($500k) in this dataset, so those rows are
# censored values, not real prices. Remove them.
before = len(df)
df = df[df[TARGET] < 5.0]
print(f"Censored-price rows removed: {before - len(df)}")

# Extreme outliers in a few skewed features: drop beyond the 99.5th percentile.
for col in ["AveRooms", "AveBedrms", "AveOccup", "Population"]:
    df = df[df[col] <= df[col].quantile(0.995)]
print("Shape after cleaning:", df.shape, "\n")

# %% 4. Explore the data
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
df[TARGET].hist(bins=40, ax=axes[0])
axes[0].set(title="House value distribution", xlabel="Median house value ($100k)")
corr = df.corr()
im = axes[1].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
axes[1].set_xticks(range(len(corr)), corr.columns, rotation=90)
axes[1].set_yticks(range(len(corr)), corr.columns)
axes[1].set_title("Correlation matrix")
fig.colorbar(im, ax=axes[1])
plt.tight_layout()
plt.savefig("outputs/eda.png", dpi=150)
plt.close()

print("Correlation with target:\n",
      corr[TARGET].drop(TARGET).sort_values(ascending=False), "\n")

# %% 5. Split train/test (split BEFORE feature selection to avoid leakage)
X = df.drop(columns=TARGET)
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}\n")

# %% 6. Feature selection
# Rank features with univariate F-scores, then choose how many to keep (k)
# using 5-fold cross-validation on the TRAINING set only.
scores = pd.Series(
    f_regression(X_train, y_train)[0], index=X.columns
).sort_values(ascending=False)
print("F-scores:\n", scores, "\n")

cv_results = {}
for k in range(2, X.shape[1] + 1):
    pipe = Pipeline([
        ("select", SelectKBest(f_regression, k=k)),
        ("scale", StandardScaler()),
        ("model", LinearRegression()),
    ])
    cv_results[k] = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2").mean()
print("CV R² by number of features:", {k: round(v, 4) for k, v in cv_results.items()})

best_k = max(cv_results, key=cv_results.get)
selector = SelectKBest(f_regression, k=best_k).fit(X_train, y_train)
selected = list(X.columns[selector.get_support()])
print(f"Selected {best_k} features: {selected}\n")

# %% 7. Train Linear Regression
model = Pipeline([("scale", StandardScaler()), ("lr", LinearRegression())])
model.fit(X_train[selected], y_train)

# %% 8. Evaluate (RMSE and R²)
def evaluate(name, X_, y_):
    pred = model.predict(X_[selected])
    rmse = np.sqrt(mean_squared_error(y_, pred))
    r2 = r2_score(y_, pred)
    print(f"{name:5s} RMSE = {rmse:.4f} (~${rmse * 100_000:,.0f})   R² = {r2:.4f}")
    return pred

evaluate("Train", X_train, y_train)
test_pred = evaluate("Test", X_test, y_test)

# Baseline: always predict the mean price
base_rmse = np.sqrt(mean_squared_error(y_test, np.full(len(y_test), y_train.mean())))
print(f"Baseline (predict mean) RMSE = {base_rmse:.4f}\n")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].scatter(y_test, test_pred, alpha=0.3, s=8)
lims = [y_test.min(), y_test.max()]
axes[0].plot(lims, lims, "r--")
axes[0].set(title="Actual vs predicted", xlabel="Actual ($100k)", ylabel="Predicted ($100k)")
axes[1].scatter(test_pred, y_test - test_pred, alpha=0.3, s=8)
axes[1].axhline(0, color="r", linestyle="--")
axes[1].set(title="Residuals", xlabel="Predicted ($100k)", ylabel="Residual")
plt.tight_layout()
plt.savefig("outputs/predictions.png", dpi=150)
plt.close()

# %% 9. Interpret coefficients
scaler, lr = model.named_steps["scale"], model.named_steps["lr"]
coef_table = pd.DataFrame({
    "feature": selected,
    "std_coef": lr.coef_,                    # effect of +1 std dev (compare importance)
    "raw_coef": lr.coef_ / scaler.scale_,    # effect of +1 unit (original units)
}).sort_values("std_coef", key=abs, ascending=False)
print("Coefficients:\n", coef_table.to_string(index=False), "\n")
print("Reading it: raw_coef is the change in price (in $100k) for a one-unit "
      "increase in that feature, holding the others fixed. std_coef lets you "
      "compare which features matter most.\n")
coef_table.to_csv("outputs/coefficients.csv", index=False)

# %% 10. Save the model
joblib.dump({"model": model, "features": selected}, "house_price_model.joblib")
print("Saved model -> house_price_model.joblib")

# %% 11. Load the model and show example predictions
artifact = joblib.load("house_price_model.joblib")
loaded, feats = artifact["model"], artifact["features"]

samples = X_test.sample(5, random_state=RANDOM_STATE)
out = samples[feats].copy()
out["actual_$"] = (y_test.loc[samples.index] * 100_000).round(0)
out["predicted_$"] = (loaded.predict(samples[feats]) * 100_000).round(0)
print("\nExample predictions on test data:\n", out.to_string())

# Predict for a brand-new house (edit these values, keep to the selected features)
new_house = pd.DataFrame([{
    "MedInc": 5.0, "HouseAge": 20, "AveRooms": 5.5, "AveBedrms": 1.0,
    "Population": 1200, "AveOccup": 3.0, "Latitude": 34.05, "Longitude": -118.25,
}])[feats]
print(f"\nNew house prediction: ${loaded.predict(new_house)[0] * 100_000:,.0f}")
