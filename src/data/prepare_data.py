from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "hour.csv"

df = pd.read_csv(DATA_PATH)

# 1. Data Preparation

# Sorting the dataset by date and hour to ensure chronological order
df = df.sort_values(["dteday", "hr"]).reset_index(drop = True)

# Target variable for prediction
target = "cnt"

# Features selection for Model A
features_a = [
    "hr",
    "weekday",
    "workingday",
    "holiday",
    "mnth",
    "season",
    "yr"
]

# Features selection for Model B
features_b = features_a + [
    "temp",
    "hum",
    "windspeed",
    "weathersit"
]

print("\n--- FEATURES A ---")
print(df[features_a].head())

print("\n--- FEATURES B ---")
print(df[features_b].head())

print("\n--- TARGET ---")
print(df[target].head())

# 2. Splitting the dataset into training and testing sets

# Splitting the dataset into training and testing sets (80% train, 20% test)
split_index = int(len(df) * 0.8)

train = df.iloc[:split_index]
test = df.iloc[split_index:]

y_train = train[target]
y_test = test[target]

x_train_a = train[features_a]
x_test_a = test[features_a]

x_train_b = train[features_b]
x_test_b = test[features_b]

print("\n--- TRAINING SET ---")

print("Train: ", len(train))
print("Test: ", len(test))

print("Model A:")

print("Training features A shape:", x_train_a.shape)
print("Test features A shape:", x_test_a.shape)

print("Model B:")

print("Training features B shape:", x_train_b.shape)
print("Test features B shape:", x_test_b.shape)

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

# One-hot encoding (binary) for categorical features and standard scaling (normalization) for numerical features
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown = "ignore"), categorical_features),
        ("num", StandardScaler(), numerical_features)
    ]
)

print("\n--- PREPROCESSOR SUCCESSFULLY CREATED ---")

x_train_b_preprocessed = preprocessor.fit_transform(x_train_b)
x_test_b_preprocessed = preprocessor.transform(x_test_b)

print("\nDimensions of preprocessed data:")
print("Model B - Training:", x_train_b_preprocessed.shape)
print("Model B - Testing:", x_test_b_preprocessed.shape)

print("\n--- PREPROCESSING COMPLETED ---")