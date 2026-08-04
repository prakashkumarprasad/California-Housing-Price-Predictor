import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedShuffleSplit, RandomizedSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from scipy.stats import randint

from pipeline import build_pipeline, FeatureEngineer  

DATA_FILE = "data/housing.csv"
TEST_FILE = "data/input.csv"          # held-out test split, written once here
MODEL_FILE = "model/model.pkl"
PIPELINE_FILE = "model/pipeline.pkl"
IMPORTANCE_PLOT = "model/feature_importance.png"


def load_and_split():
    housing = pd.read_csv(DATA_FILE)
    housing["income_cat"] = pd.cut(
        housing["median_income"],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5],
    )
    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for train_index, test_index in split.split(housing, housing["income_cat"]):
        test_set = housing.loc[test_index].drop("income_cat", axis=1)
        train_set = housing.loc[train_index].drop("income_cat", axis=1)

    os.makedirs("data", exist_ok=True)
    test_set.to_csv(TEST_FILE, index=False)
    return train_set, test_set


def main():
    train_set, test_set = load_and_split()

    housing_labels = train_set["median_house_value"].copy()
    housing_features = train_set.drop("median_house_value", axis=1)

    num_attribs = housing_features.drop("ocean_proximity", axis=1).columns.tolist()
    cat_attribs = ["ocean_proximity"]

    pipeline = build_pipeline(num_attribs, cat_attribs)
    housing_prepared = pipeline.fit_transform(housing_features)

    #Baseline (untuned) RMSE
    baseline_model = RandomForestRegressor(random_state=42)
    baseline_rmses = -cross_val_score(
        baseline_model, housing_prepared, housing_labels,
        scoring="neg_root_mean_squared_error", cv=5,
    )
    print(f"Baseline Random Forest CV RMSE: {baseline_rmses.mean():.0f} (+/- {baseline_rmses.std():.0f})")

    #Hyperparameter tuning
    param_distribs = {
        "n_estimators": randint(low=50, high=300),
        "max_features": randint(low=2, high=8),
        "max_depth": randint(low=5, high=30),
        "min_samples_split": randint(low=2, high=10),
    }
    rnd_search = RandomizedSearchCV(
        RandomForestRegressor(random_state=42),
        param_distributions=param_distribs,
        n_iter=20,
        cv=5,
        scoring="neg_root_mean_squared_error",
        random_state=42,
        n_jobs=-1,
    )
    rnd_search.fit(housing_prepared, housing_labels)

    print(f"Best params: {rnd_search.best_params_}")
    print(f"Tuned CV RMSE: {-rnd_search.best_score_:.0f}")

    best_model = rnd_search.best_estimator_

    #Final held-out test evaluation
    test_labels = test_set["median_house_value"].copy()
    test_features = test_set.drop("median_house_value", axis=1)
    test_prepared = pipeline.transform(test_features)
    test_predictions = best_model.predict(test_prepared)
    test_rmse = root_mean_squared_error(test_labels, test_predictions)
    print(f"Final TEST SET RMSE (tuned model): {test_rmse:.0f}")

    #Feature importance plot
    feature_names = pipeline.get_feature_names_out()
    importances = best_model.feature_importances_
    order = np.argsort(importances)[::-1]

    plt.figure(figsize=(8, 6))
    plt.barh(
        [feature_names[i] for i in order][:12][::-1],
        [importances[i] for i in order][:12][::-1],
    )
    plt.xlabel("Importance")
    plt.title("Random Forest — Top 12 Feature Importances")
    plt.tight_layout()
    os.makedirs("model", exist_ok=True)
    plt.savefig(IMPORTANCE_PLOT, dpi=150)
    print(f"Saved feature importance plot to {IMPORTANCE_PLOT}")

    #Save artifacts
    joblib.dump(best_model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    print(f"Saved tuned model to {MODEL_FILE} and pipeline to {PIPELINE_FILE}")


if __name__ == "__main__":
    main()
