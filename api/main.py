import mlflow.pyfunc
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
MODEL_URI = "models:/classification_model@champion"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

app = FastAPI()

model = mlflow.pyfunc.load_model(MODEL_URI)


class InputData(BaseModel):
    feature_1: float
    feature_2: float
    feature_3: float


@app.get("/")
def home():
    return {
        "message": "Classification API is running",
        "model_uri": MODEL_URI
    }


@app.post("/predict")
def predict(data: InputData):
    input_df = pd.DataFrame([{
        "feature_1": data.feature_1,
        "feature_2": data.feature_2,
        "feature_3": data.feature_3
    }])

    prediction = model.predict(input_df)

    return {
        "prediction": int(prediction[0]),
        "model_uri": MODEL_URI
    }