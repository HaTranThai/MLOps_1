import os
import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = "models/model.pkl"

app = FastAPI(
    title="MLOps Basic API",
    description="API serving model prediction",
    version="1.0.0"
)


class InputData(BaseModel):
    feature_1: float
    feature_2: float
    feature_3: float


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Please train the model first.")
    return joblib.load(MODEL_PATH)


model = load_model()


@app.get("/")
def home():
    return {
        "message": "MLOps Basic API is running"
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
        "prediction": int(prediction[0])
    }