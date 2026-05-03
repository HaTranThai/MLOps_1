import os
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

TRAIN_PATH = "data/processed/train.csv"
TEST_PATH = "data/processed/test.csv"
MODEL_DIR = "models"
MODEL_PATH = "models/model.pkl"

MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "classification-experiment"
REGISTERED_MODEL_NAME = "classification_model"


def train_model():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = train_df.drop("target", axis=1)
    y_train = train_df["target"]

    X_test = test_df.drop("target", axis=1)
    y_test = test_df["target"]

    n_estimators = 100
    max_depth = 5

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=42
    )

    with mlflow.start_run() as run:
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)

        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME
        )

        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(model, MODEL_PATH)

        client = MlflowClient()

        latest_versions = client.search_model_versions(
            f"name='{REGISTERED_MODEL_NAME}'"
        )

        newest_version = max(
            latest_versions,
            key=lambda v: int(v.version)
        )

        client.set_registered_model_alias(
            name=REGISTERED_MODEL_NAME,
            alias="champion",
            version=newest_version.version
        )

        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=newest_version.version,
            key="model_type",
            value="classification"
        )

        client.set_model_version_tag(
            name=REGISTERED_MODEL_NAME,
            version=newest_version.version,
            key="accuracy",
            value=str(accuracy)
        )

        print("Training completed.")
        print(f"Run ID: {run.info.run_id}")
        print(f"Accuracy: {accuracy}")
        print(f"F1 Score: {f1}")
        print(f"Registered model: {REGISTERED_MODEL_NAME}")
        print(f"Model version: {newest_version.version}")
        print("Alias: champion")


if __name__ == "__main__":
    train_model()