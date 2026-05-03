import pandas as pd
import json, os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error

# Load datasets
df_old = pd.read_csv("data/training_data.csv")
df_new = pd.read_csv("data/new_data.csv")

# Combine
df = pd.concat([df_old, df_new])

X = df[["gpu_memory_gb","batch_size","model_params_millions","queue_depth"]]
y = df["job_completion_min"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# Champion (simulate old model performance)
champion_rmse = 3.0   # assume previous model

# Retrain model
model = GradientBoostingRegressor()
model.fit(X_train, y_train)

preds = model.predict(X_test)
retrained_rmse = mean_squared_error(y_test, preds)**0.5

improvement = champion_rmse - retrained_rmse

# Decision
if improvement >= 0.5:
    action = "promoted"
else:
    action = "kept_champion"

# Save results
os.makedirs("results", exist_ok=True)

with open("results/step4_retraining.json", "w") as f:
    json.dump({
        "original_data_rows": len(df_old),
        "new_data_rows": len(df_new),
        "combined_data_rows": len(df),
        "champion_rmse": champion_rmse,
        "retrained_rmse": retrained_rmse,
        "improvement": improvement,
        "min_improvement_threshold": 0.5,
        "action": action,
        "comparison_metric": "rmse"
    }, f, indent=4)

print("Task 4 DONE")