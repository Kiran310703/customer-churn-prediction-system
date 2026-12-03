from fastapi import FastAPI
from fastapi.responses import FileResponse
import sys
import os

# 🔥 Fix import path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.predict import predict

app = FastAPI()
FRONTEND_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "frontend", "index.html")
)

@app.get("/")
def home():
    return FileResponse(FRONTEND_PATH)

@app.get("/health")
def health():
    return {"message": "Churn Prediction API Running"}

@app.post("/predict")
def predict_api(data: dict):
    return predict(data)
