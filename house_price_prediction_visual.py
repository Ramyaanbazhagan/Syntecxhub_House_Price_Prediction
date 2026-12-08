"""
Syntecxhub ML Internship - Task 1, Project 1: House Price Prediction
Linear Regression on the California Housing dataset, with on-screen matplotlib visuals.

Works in Google Colab / Jupyter (plots appear under each cell) and as a script
(plot windows pop up; close each window to continue). Plots are also saved to outputs/.
Note: target (MedHouseVal) is in units of $100,000.
"""

# %% 1. Imports and setup
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
try:  # Jupyter / Colab: force charts to render under the cell
    get_ipython().run_line_magic("matplotlib", "inline")
except NameError:
    pass
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})
RANDOM_STATE = 42
os.makedirs("outputs", exist_ok=True)

SAVED = []

def show(name):
    """Save the current figure to outputs/ and display it."""
    plt.tight_layout()
    plt.savefig(f"outputs/{name}.png", dpi=150)
    SAVED.append(name)
    plt.show()

# %% 2. Load the dataset
data = fetch_california_housing(as_frame=True)
df = data.frame.copy()
TARGET = "MedHouseVal"

print("Shape:", df.shape)
display(df.head()) if "display" in globals() else print(df.head())
print(df.describe().T, "\n")

# %% 3. Clean the data
print("Missing values per column:\n", df.isna().sum(), "\n")
raw = df.copy()  # keep for before/after plot

before = len(df)
df = df.drop_duplicates()
print(f"Duplicates removed: {before - len(df)}")

# Target is capped at 5.0 ($500k): those are censored values, not real prices.
before = len(df)
df = df[df[TARGET] < 5.0]
print(f"Censored-price rows removed: {before - len(df)}")

# Extreme outliers: drop beyond the 99.5th percentile.
for col in ["AveRooms", "AveBedrms", "AveOccup", "Population"]:
    df = df[df[col] <= df[col].quantile(0.995)]
print("Shape after cleaning:", df.shape, "\n")

# Visual: effect of cleaning on a skewed feature and on the target
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].hist(raw["AveRooms"], bins=60); axes[0].set(title="AveRooms BEFORE cleaning (outliers)")
axes[1].hist(df["AveRooms"], bins=60, color="tab:green"); axes[1].set(title="AveRooms AFTER cleaning")
axes[2].hist(raw[TARGET], bins=50, alpha=0.6, label="before")
axes[2].hist(df[TARGET], bins=50, alpha=0.6, label="after")
axes[2].set(title="House value: $500k cap removed"); axes[2].legend()
show("01_cleaning")

# %% 4. Explore the data
# 4a. Target distribution + correlation heatmap
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(df[TARGET], bins=40, color="tab:blue")
axes[0].set(title="House value distribution", xlabel="Median house value ($100k)", ylabel="Count")
corr = df.corr()
im = axes[1].imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
axes[1].set_xticks(range(len(corr)), corr.columns, rotation=90)
axes[1].set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        axes[1].text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
axes[1].set_title("Correlation matrix"); axes[1].grid(False)
fig.colorbar(im, ax=axes[1])
show("02_eda_overview")

# 4b. Correlation with target (bar chart)
target_corr = corr[TARGET].drop(TARGET).sort_values()
plt.figure(figsize=(7, 4))
target_corr.plot(kind="barh", color=np.where(target_corr > 0, "tab:green", "tab:red"))
plt.title("Correlation of each feature with house value"); plt.xlabel("Correlation")
show("03_target_correlation")

# 4c. Feature histograms
df.drop(columns=TARGET).hist(bins=40, figsize=(14, 8))
plt.suptitle("Feature distributions", y=1.02)
show("04_feature_distributions")

# 4d. Strongest feature vs price + map of prices
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].scatter(df["MedInc"], df[TARGET], alpha=0.15, s=6)
axes[0].set(title="Median income vs house value", xlabel="Median income ($10k)", ylabel="House value ($100k)")
sc = axes[1].scatter(df["Longitude"], df["Latitude"], c=df[TARGET], cmap="viridis", s=4, alpha=0.6)
axes[1].set(title="House value by location", xlabel="Longitude", ylabel="Latitude")
fig.colorbar(sc, ax=axes[1], label="House value ($100k)")
show("05_income_and_map")

# %% 5. Split train/test (split BEFORE feature selection to avoid leakage)
X = df.drop(columns=TARGET)
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}\n")

# %% 6. Feature selection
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

# Visuals: F-scores and CV curve
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
scores.sort_values().plot(kind="barh", ax=axes[0], color="tab:purple")
axes[0].set(title="Feature F-scores (higher = stronger link to price)")
axes[1].plot(list(cv_results), list(cv_results.values()), marker="o")
axes[1].axvline(best_k, color="r", linestyle="--", label=f"best k = {best_k}")
axes[1].set(title="Cross-validated R² vs number of features", xlabel="k", ylabel="CV R²")
axes[1].legend()
show("06_feature_selection")

# %% 7. Train Linear Regression
model = Pipeline([("scale", StandardScaler()), ("lr", LinearRegression())])
model.fit(X_train[selected], y_train)

# %% 8. Evaluate (RMSE and R²)
def evaluate(name, X_, y_):
    pred = model.predict(X_[selected])
    rmse = np.sqrt(mean_squared_error(y_, pred))
    r2 = r2_score(y_, pred)
    print(f"{name:5s} RMSE = {rmse:.4f} (~${rmse * 100_000:,.0f})   R² = {r2:.4f}")
    return pred, rmse, r2

_, train_rmse, train_r2 = evaluate("Train", X_train, y_train)
test_pred, test_rmse, test_r2 = evaluate("Test", X_test, y_test)

base_rmse = np.sqrt(mean_squared_error(y_test, np.full(len(y_test), y_train.mean())))
print(f"Baseline (predict mean) RMSE = {base_rmse:.4f}\n")

residuals = y_test - test_pred
fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
axes[0].scatter(y_test, test_pred, alpha=0.25, s=8)
lims = [y_test.min(), y_test.max()]
axes[0].plot(lims, lims, "r--", label="perfect prediction")
axes[0].set(title=f"Actual vs predicted (R² = {test_r2:.3f})",
            xlabel="Actual ($100k)", ylabel="Predicted ($100k)"); axes[0].legend()
axes[1].scatter(test_pred, residuals, alpha=0.25, s=8)
axes[1].axhline(0, color="r", linestyle="--")
axes[1].set(title="Residuals vs predicted", xlabel="Predicted ($100k)", ylabel="Residual")
axes[2].hist(residuals, bins=50, color="tab:orange")
axes[2].set(title="Residual distribution", xlabel="Residual ($100k)")
show("07_evaluation")

# Model vs baseline
plt.figure(figsize=(5, 4))
bars = plt.bar(["Baseline\n(mean)", "Train", "Test"], [base_rmse, train_rmse, test_rmse],
               color=["gray", "tab:blue", "tab:green"])
plt.bar_label(bars, fmt="%.3f"); plt.ylabel("RMSE ($100k)"); plt.title("RMSE comparison")
show("08_rmse_comparison")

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

ct = coef_table.sort_values("std_coef")
plt.figure(figsize=(8, 4.5))
plt.barh(ct["feature"], ct["std_coef"], color=np.where(ct["std_coef"] > 0, "tab:green", "tab:red"))
plt.title("Standardized coefficients (green raises price, red lowers it)")
plt.xlabel("Change in price ($100k) per +1 std dev of feature")
show("09_coefficients")

# %% 10. Save the model
joblib.dump({"model": model, "features": selected}, "house_price_model.joblib")
print("Saved model -> house_price_model.joblib")

# %% 11. Load the model and show example predictions
artifact = joblib.load("house_price_model.joblib")
loaded, feats = artifact["model"], artifact["features"]

samples = X_test.sample(8, random_state=RANDOM_STATE)
out = samples[feats].copy()
out["actual_$"] = (y_test.loc[samples.index] * 100_000).round(0)
out["predicted_$"] = (loaded.predict(samples[feats]) * 100_000).round(0)
print("Example predictions on test data:\n", out.to_string())

idx = np.arange(len(out)); w = 0.38
plt.figure(figsize=(9, 4.5))
plt.bar(idx - w / 2, out["actual_$"], w, label="Actual")
plt.bar(idx + w / 2, out["predicted_$"], w, label="Predicted")
plt.xticks(idx, [f"House {i + 1}" for i in idx]); plt.ylabel("Price ($)")
plt.title("Example predictions: actual vs predicted"); plt.legend()
show("10_example_predictions")

# Predict for a brand-new house (edit these values)
new_house = pd.DataFrame([{
    "MedInc": 5.0, "HouseAge": 20, "AveRooms": 5.5, "AveBedrms": 1.0,
    "Population": 1200, "AveOccup": 3.0, "Latitude": 34.05, "Longitude": -118.25,
}])[feats]
print(f"\nNew house prediction: ${loaded.predict(new_house)[0] * 100_000:,.0f}")


# %% 12. Build an HTML report with all charts (open outputs/report.html in any browser)
import base64
html = ["<html><head><meta charset='utf-8'><title>House Price Prediction</title>",
        "<style>body{font-family:Arial;max-width:1100px;margin:auto;padding:20px}"
        "img{max-width:100%;border:1px solid #ddd;margin:8px 0 28px}</style></head><body>",
        "<h1>House Price Prediction - Results</h1>",
        f"<p><b>Test RMSE:</b> {test_rmse:.4f} (~${test_rmse*100_000:,.0f}) &nbsp; "
        f"<b>Test R&sup2;:</b> {test_r2:.4f} &nbsp; <b>Baseline RMSE:</b> {base_rmse:.4f}</p>"]
for name in SAVED:
    with open(f"outputs/{name}.png", "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    html.append(f"<h3>{name.split('_', 1)[1].replace('_', ' ').title()}</h3>"
                f"<img src='data:image/png;base64,{b64}'>")
html.append("</body></html>")
with open("outputs/report.html", "w", encoding="utf-8") as f:
    f.write("\n".join(html))
print(f"Saved {len(SAVED)} charts to outputs/ and a combined report -> outputs/report.html")
