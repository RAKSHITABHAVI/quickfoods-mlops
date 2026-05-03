import json
import pandas as pd

# Load logs
records = []

with open("logs/predictions.jsonl") as f:
    for line in f:
        data = json.loads(line)
        records.append(data["input"])

df = pd.DataFrame(records)

# Training means (approx values)
train_model_params_mean = 2000
train_queue_depth_mean = 6

live_model_params_mean = df["model_params_millions"].mean()
live_queue_depth_mean = df["queue_depth"].mean()

alerts = []

# Check drift
if abs(live_model_params_mean - train_model_params_mean) > 500:
    alerts.append({
        "feature": "model_params_millions",
        "status": "ALERT"
    })

if abs(live_queue_depth_mean - train_queue_depth_mean) > 5:
    alerts.append({
        "feature": "queue_depth",
        "status": "ALERT"
    })

print("Monitoring Done")
print("Alerts:", alerts)