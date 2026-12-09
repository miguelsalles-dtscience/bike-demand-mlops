from pathlib import Path
import joblib
from src.data.prepare_data import load_and_split_data

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"

# Load saved models
model_a = joblib.load(MODELS_DIR / "model_a.joblib")
model_b = joblib.load(MODELS_DIR / "model_b.joblib")

print("Model A and B loaded successfully!")

print("\nModel types:")
print(type(model_a))
print(type(model_b))

# Load the data
x_train_a, x_test_a, y_train, y_test, x_train_b, x_test_b = load_and_split_data()

# Generate predictions for both models
predictions_a = model_a.predict(x_test_a)
predictions_b = model_b.predict(x_test_b)

for i in range(5):
    print(f"\nSample {i + 1}:")
    print(f"Actual: {y_test.iloc[i]}")
    print(f"Model A Prediction: {predictions_a[i]}")
    print(f"Model B Prediction: {predictions_b[i]}")