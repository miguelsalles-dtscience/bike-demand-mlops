from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.data.prepare_data import load_and_split_data
from src.features.preprocessor import create_preprocessor_a, create_preprocessor_b
from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"

# MLflow configuration
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment("bike-demand-mlops")

# Model evaluation function
def evaluate_model(model, x_test, y_test):
    """Evaluate the model using various metrics."""
    predictions = model.predict(x_test)
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = mse ** 0.5 # Bigger penalization for larger errors
    r2 = r2_score(y_test, predictions)

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }

# Model training function
def train_models():
    """Train and evaluate two models: Model A and Model B."""
    x_train_a, x_test_a, y_train, y_test, x_train_b, x_test_b = load_and_split_data()

    # Model A
    preprocessor_a = create_preprocessor_a()
    model_a = Pipeline(steps=[
        ("preprocessor", preprocessor_a),
        ("regressor", LinearRegression())
    ])
    model_a.fit(x_train_a, y_train)
    metrics_a = evaluate_model(model_a, x_test_a, y_test)

    # Model B
    preprocessor_b = create_preprocessor_b()
    model_b = Pipeline(steps=[
        ("preprocessor", preprocessor_b),
        ("regressor", LinearRegression())
    ])
    model_b.fit(x_train_b, y_train)
    metrics_b = evaluate_model(model_b, x_test_b, y_test)

    # Saving the intire Pipeline (preprocessor + model) for both models
    MODELS_DIR.mkdir(parents = True, exist_ok = True)
    joblib.dump(model_a, MODELS_DIR / "model_a.joblib")
    joblib.dump(model_b, MODELS_DIR / "model_b.joblib")

    # Track Model A with MLflow
    with mlflow.start_run(run_name = "Model A - Temporal Features"):
        mlflow.log_params({
            "model_type": "Linear Regression",
            "feature_set": "Temporal",
            "train_size": len(y_train),
            "test_size": len(y_test)
        })
        mlflow.log_metrics(metrics_a)
        mlflow.sklearn.log_model(sk_model = model_a, name = "model")

    # Track Model B with MLflow
    with mlflow.start_run(run_name = "Model B - Temporal + Weather Features"):
        mlflow.log_params({
            "model_type": "Linear Regression",
            "feature_set": "Temporal + Weather",
            "train_size": len(y_train),
            "test_size": len(y_test)
        })
        mlflow.log_metrics(metrics_b)
        mlflow.sklearn.log_model(sk_model = model_b, name = "model")

    print("\n--- MODEL EVALUATION ---")

    print("\nModel A - Temporal Features")
    print(f"MAE:  {metrics_a['MAE']:.2f}")
    print(f"RMSE: {metrics_a['RMSE']:.2f}")
    print(f"R²:   {metrics_a['R2']:.4f}")

    print("\nModel B - Temporal + Weather Features")
    print(f"MAE:  {metrics_b['MAE']:.2f}")
    print(f"RMSE: {metrics_b['RMSE']:.2f}")
    print(f"R²:   {metrics_b['R2']:.4f}")

    print("\n--- MLFLOW TRACKING COMPLETED ---")

    return metrics_a, metrics_b

if __name__ == "__main__":
    train_models()