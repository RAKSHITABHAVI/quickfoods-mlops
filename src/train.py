import pandas as pd
import mlflow
import mlflow.sklearn
import json, os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load data
df = pd.read_csv("data/training_data.csv")

X = df[["gpu_memory_gb","batch_size","model_params_millions","queue_depth"]]
y = df["job_completion_min"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

mlflow.set_experiment("gpuforge-job-completion")

results = []

models = {
    "Ridge": Ridge(),
    "GradientBoosting": GradientBoostingRegressor()
}

for name, model in models.items():
    with mlflow.start_run(run_name=name):

        model.fit(X_train,y_train)
        preds = model.predict(X_test)

        mae = mean_absolute_error(y_test,preds)
        rmse = mean_squared_error(y_test,preds)**0.5
        r2 = r2_score(y_test,preds)
        mape = (abs((y_test-preds)/y_test)).mean()

        mlflow.log_param("model",name)
        mlflow.log_metric("mae",mae)
        mlflow.log_metric("rmse",rmse)
        mlflow.log_metric("r2",r2)
        mlflow.log_metric("mape",mape)

        results.append({
            "name":name,
            "mae":mae,
            "rmse":rmse,
            "r2":r2,
            "mape":mape
        })

best = min(results,key=lambda x:x["rmse"])

os.makedirs("results",exist_ok=True)

with open("results/step1_tracking.json","w") as f:
    json.dump({
        "experiment_name":"gpuforge-job-completion",
        "models":results,
        "best_model":best["name"],
        "best_metric_name":"rmse",
        "best_metric_value":best["rmse"]
    },f,indent=4)

print("Task 1 DONE")