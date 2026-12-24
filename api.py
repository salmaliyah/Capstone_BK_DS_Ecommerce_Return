"""Optional REST API (host separately): uvicorn api:app"""
import io
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile
import service

app = FastAPI(title="Return Prediction API")


def run(frame):
    try:
        return service.predict(frame).to_dict("records")
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/predict")
def one(order: dict):
    return run(pd.DataFrame([order]))[0]


@app.post("/predict/batch")
def batch(file: UploadFile):
    return run(pd.read_csv(io.BytesIO(file.file.read()), dtype=str))


@app.get("/model/metrics")
def metrics():
    return service.metrics()


@app.get("/model/feature-importance")
def importance():
    return service.importance()
