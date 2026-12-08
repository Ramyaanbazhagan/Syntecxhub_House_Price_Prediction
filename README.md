# Syntecxhub House Price Prediction

Task 1 (Project 1) of the Syntecxhub Machine Learning Internship.
A Linear Regression model that predicts median house value from the California Housing dataset.

## What it does
1. Loads and cleans the data (duplicates, censored $500k prices, outliers)
2. Explores it (target distribution, correlation matrix)
3. Splits train/test (80/20), then selects features with `SelectKBest`, choosing `k` by cross-validation on the training set only
4. Trains a scaled Linear Regression pipeline
5. Evaluates with RMSE and R² against a mean-prediction baseline
6. Interprets coefficients (standardized and original units)
7. Saves the model with joblib and shows example predictions

## Run it
```bash
pip install -r requirements.txt
python house_price_prediction.py
```
Outputs: `house_price_model.joblib`, plus plots and a coefficient table in `outputs/`.

## Results
| Metric | Train | Test |
|---|---|---|
| RMSE ($100k) | 0.5871 (~$58,712) | 0.5818 (~$58,184) |
| R² | 0.6352 | 0.6434 |

Baseline (always predict the mean): RMSE 0.9745. The model cuts the error by about 40%.

- Train and test scores are close, so the model is not overfitting.
- Cross-validation kept all 8 features.
- Strongest effects: Latitude and Longitude (location), then MedInc (higher income raises price).
- Full console output: `outputs/console_output.txt`. Charts: run `house_price_prediction_visual.py` or the notebook to generate `outputs/*.png` and `outputs/report.html`.

## Notes
- Target is in units of $100,000.
- Linear Regression is a simple, interpretable baseline. Location effects are non-linear, so tree-based models would likely score higher.

## Tech
Python, pandas, NumPy, scikit-learn, Matplotlib, joblib
