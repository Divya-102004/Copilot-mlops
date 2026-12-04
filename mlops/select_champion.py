import json
import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")

client = MlflowClient()

# Get the existing champion run
run_id = "6ff49f0f2caa44c2a7fde044aeb07be3"

run = client.get_run(run_id)

# Mark it as champion
client.set_tag(run_id, "model_role", "champion")
client.set_tag(run_id, "selection_metric", "F1_score")

# Save champion information
champion = {
    "model_name": "Logistic-Regression",
    "run_id": run_id,
    "f1_score": run.data.metrics["F1_score"],
    "model_uri": f"runs:/{run_id}/model"
}

with open("mlops/champion.json", "w") as file:
    json.dump(champion, file, indent=4)

print("Champion model selected successfully!")
print(json.dumps(champion, indent=4))