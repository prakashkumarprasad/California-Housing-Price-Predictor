# California Housing Price Predictor

Predicts median house values for California census districts. Built on the classic 1990 housing dataset, extended with custom feature engineering, hyperparameter tuning, and a deployed interactive app.

**🔗 Live demo:**(https://california-housing-price-predictor-cqntyvf99yf6t9fpck8mzh.streamlit.app/)

## Results

| Model | CV RMSE | Notes |
|---|---|---|
| Random Forest, default params | \$50,662 | Baseline |
| Random Forest, tuned | \$49,376 | `RandomizedSearchCV`, 20 iterations, 5-fold CV |
| **Tuned — held-out test set** | **\$47,111** | Final, unseen data |

Best params: `n_estimators=224, max_features=7, max_depth=19, min_samples_split=7`

![Feature importance](model/feature_importance.png)

Income and location dominate, as expected — but engineered features (`rooms_per_household`, `population_per_household`) outrank the raw counts they're built from.

## How it works

1. Stratified train/test split on income category (avoids sampling bias on the strongest predictor)
2. Preprocessing: median imputation → engineered ratio features → scaling (numeric), one-hot encoding (`ocean_proximity`)
3. Random Forest tuned via `RandomizedSearchCV`
4. Evaluated on cross-validation, confirmed on a held-out test set

## Project structure

```
├── data/               # housing.csv, generated input/output splits
├── model/              # model.pkl, pipeline.pkl, feature_importance.png
├── notebook/           # baseline model comparison
├── src/                # pipeline.py, train.py, predict.py
├── app.py              # Streamlit app
└── requirements.txt
```
## Tech stack

Python · pandas · NumPy · scikit-learn · Streamlit · matplotlib

## If I took this further

Data drift monitoring, automated retraining, Optuna-based tuning, and SHAP explanations per prediction.

## Note 

Try running this in Conda base environment in default python it gives error.
