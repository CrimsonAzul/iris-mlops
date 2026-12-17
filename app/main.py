from functools import lru_cache

import joblib
from fastapi import FastAPI
from prometheus_client import Counter
from prometheus_fastapi_instrumentator import (
    Instrumentator,
)
from pydantic import BaseModel

app = FastAPI(title="Iris MLOps API")

Instrumentator().instrument(app).expose(app)

PREDICTIONS = Counter(
    "iris_predictions_total",
    "Number of Iris predictions",
    ["classe"],
)


class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@lru_cache
def get_model():
    return joblib.load("model.joblib")


@app.get("/")
def home():
    return {"message": "Iris API"}


@app.get("/health")
def health():
    get_model()
    return {"status": "UP"}


@app.post("/predict")
def predict(data: IrisInput):

    model = get_model()

    features = [
        [
            data.sepal_length,
            data.sepal_width,
            data.petal_length,
            data.petal_width,
        ]
    ]

    prediction = int(model.predict(features)[0])

    PREDICTIONS.labels(classe=str(prediction)).inc()

    return {"prediction": prediction}


@app.get("/model-info")
def model_info():
    model = get_model()
    name = type(model).__name__
    params = model.get_params()
    classes = [int(c) for c in getattr(model, "classes_", [])]
    labels = {0: "setosa", 1: "versicolor", 2: "virginica"}
    described = []
    for c in classes:
        described.append(
            {
                "id": c,
                "label": labels.get(c, "inconnue"),
            }
        )
    n_features = getattr(model, "n_features_in_", None)
    summary = {
        "model": name,
        "n_features": n_features,
        "classes": described,
        "max_iter": params.get("max_iter"),
        "n_estimators": params.get("n_estimators"),
    }
    return summary
