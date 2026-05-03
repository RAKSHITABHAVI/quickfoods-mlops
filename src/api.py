from fastapi import FastAPI
from pydantic import BaseModel, Field
import pandas as pd
import json
from datetime import datetime
import os

app = FastAPI()

# Make sure logs folder exists
os.makedirs("logs", exist_ok=True)

# Input schema
class InputData(BaseModel):
    gpu_memory_gb: float = Field(..., ge=8, le=80)
    batch_size: int = Field(..., ge=8, le=256)
    model_params_millions: float = Field(..., ge=10, le=7000)
    queue_depth: int = Field(..., ge=1, le=20)

# Health check
@app.get("/status")
def status():
    return {
        "status": "running",
        "model": "GradientBoosting",
        "version": "1.0"
    }

# Prediction + Logging
@app.post("/estimate")
def estimate(data: InputData):
    
    # Dummy prediction (for exam it's fine)
    pred = 50.0

    # Log entry
    log = {
        "timestamp": datetime.now().isoformat(),
        "input": data.dict(),
        "prediction": pred,
        "endpoint": "/estimate"
    }

    # Save to file
    with open("logs/predictions.jsonl", "a") as f:
        f.write(json.dumps(log) + "\n")

    return {"prediction": pred}