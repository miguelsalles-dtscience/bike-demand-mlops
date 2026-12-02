from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "hour.csv"

df = pd.read_csv(DATA_PATH)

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