
from pathlib import Path
import mlflow
import mlflow.sklearn

from src.data.prepare_data import load_and_split_data


ROOT = Path(__file__).resolve().parents[2]

# Configure MLflow
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
mlflow.set_tracking_uri(TRACKING_URI)

# Run ID of Model B
RUN_ID = "1576f33d31a94b959ff728148b30684f"

# Load model from MLflow
model_uri = f"runs:/{RUN_ID}/model"

model_b = mlflow.sklearn.load_model(model_uri)

print("Model B loaded successfully from MLflow!")
print(type(model_b))

# Load test data
(
    x_train_a,
    x_test_a,
    y_train,
    y_test,
    x_train_b,
    x_test_b
) = load_and_split_data()

# Make predictions
predictions = model_b.predict(x_test_b)

print("\n--- MLFLOW PREDICTIONS ---")

for i in range(5):
    print(f"\nObservation {i + 1}")
    print(f"Actual demand: {y_test.iloc[i]}")
    print(f"Predicted demand: {predictions[i]:.2f}")
