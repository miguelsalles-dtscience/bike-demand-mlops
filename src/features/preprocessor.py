from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 3. Preprocessing

# Categorical features
categorical_features = [
    "hr",
    "weekday",
    "workingday",
    "holiday",
    "season",
    "mnth",
    "yr"
]

# Numerical features for Model B
numerical_features = [
    "temp",
    "hum",
    "windspeed"
]

categorical_a = categorical_features
categorical_b = categorical_features + ["weathersit"]


def create_preprocessor_a():
    """Create the preprocessing pipeline for Model A."""

    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_a
            )
        ]
    )


def create_preprocessor_b():
    """Create the preprocessing pipeline for Model B."""

    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_b
            ),
            (
                "num",
                StandardScaler(),
                numerical_features
            )
        ]
    )

