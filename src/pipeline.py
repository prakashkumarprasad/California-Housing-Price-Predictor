import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Column indices for the engineered features. These match the order of
# num_attribs as built in train.py: the housing dataframe (minus target
# and ocean_proximity) keeps this fixed column order:
# 0 longitude, 1 latitude, 2 housing_median_age, 3 total_rooms,
# 4 total_bedrooms, 5 population, 6 households, 7 median_income
ROOMS_IX, BEDROOMS_IX, POP_IX, HOUSEHOLDS_IX = 3, 4, 5, 6


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds rooms_per_household, bedrooms_per_room, and
    population_per_household to the numeric feature array.

    Works on a NumPy array (as produced after SimpleImputer), so it must
    run *after* imputation and *before* scaling in the pipeline.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rooms_per_household = X[:, ROOMS_IX] / X[:, HOUSEHOLDS_IX]
        bedrooms_per_room = X[:, BEDROOMS_IX] / X[:, ROOMS_IX]
        population_per_household = X[:, POP_IX] / X[:, HOUSEHOLDS_IX]
        return np.c_[
            X,
            rooms_per_household,
            bedrooms_per_room,
            population_per_household,
        ]

    def get_feature_names_out(self, input_features=None):
        base = list(input_features) if input_features is not None else []
        return np.array(
            base
            + ["rooms_per_household", "bedrooms_per_room", "population_per_household"]
        )


def build_pipeline(num_attribs, cat_attribs):
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("feature_engineer", FeatureEngineer()),
        ("scaler", StandardScaler()),
    ])
    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs),
    ])
    return full_pipeline
