from pathlib import Path
from numpy import test
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "hour.csv"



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


def load_and_split_data(test_size = 0.2):
    """Load and split the data set in cronological order into training and testing sets."""
    df = pd.read_csv(DATA_PATH)

    # 1. Data Preparation

    # Sorting the dataset by date and hour to ensure chronological order
    df = df.sort_values(["dteday", "hr"]).reset_index(drop = True)

    # 2. Splitting the dataset into training and testing sets

    # Splitting the dataset into training and testing sets (80% train, 20% test)
    split_index = int(len(df) * (1 - test_size))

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

    return x_train_a, x_test_a, y_train, y_test, x_train_b, x_test_b

if __name__ == "__main__":
    data = load_and_split_data()

    print("Preprocessing and splitting the data completed successfully.")

    print("Training set size:", len(data[0]))
    print("Testing set size:", len(data[1]))

    