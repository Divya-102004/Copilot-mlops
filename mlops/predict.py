import json
import mlflow
import mlflow.sklearn

from sklearn.datasets import load_breast_cancer

# Configure MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Load champion metadata
with open("mlops/champion.json", "r") as file:
    champion = json.load(file)

# Load selected model from MLflow
model = mlflow.sklearn.load_model(
    champion["model_uri"]
)

# Load valid sample
data = load_breast_cancer()

sample = data.data[0].reshape(1, -1)

# Make prediction
prediction = model.predict(sample)[0]

# Convert prediction to class name
predicted_class = data.target_names[prediction]

print("\n========== PREDICTION RESULT ==========")

print("Predicted class:", predicted_class)

print("Selected model:", champion["model_name"])

print("F1-score:", champion["f1_score"])

print("MLflow Run ID:", champion["run_id"])