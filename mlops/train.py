import mlflow
import mlflow.sklearn

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, f1_score


# 1. Load dataset
data = load_breast_cancer()

X = data.data
y = data.target

# 2. Reproducible train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 3. Configure MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Breast-Cancer-Classification")


def train_model(model_name, model, parameters):

    with mlflow.start_run(run_name=model_name) as run:

        # Log parameters
        mlflow.log_params(parameters)

        # Train model
        model.fit(X_train, y_train)

        # Predict
        predictions = model.predict(X_test)

        # Evaluate
        accuracy = accuracy_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)

        # Log metrics
        mlflow.log_metric("Accuracy", accuracy)
        mlflow.log_metric("F1_score", f1)

        # Log model artifact
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=["sklearn.tree._tree.Tree"]
)
        print(f"\nModel: {model_name}")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1-score: {f1:.4f}")
        print(f"Run ID: {run.info.run_id}")

        return {
            "name": model_name,
            "f1": f1,
            "run_id": run.info.run_id
        }


# 4. Model configurations

logistic_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42)
)

random_forest_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    random_state=42
)


# 5. Train both models

results = []

results.append(
    train_model(
        "Logistic-Regression",
        logistic_model,
        {
            "algorithm": "LogisticRegression",
            "max_iter": 1000,
            "scaling": True
        }
    )
)

results.append(
    train_model(
        "Random-Forest",
        random_forest_model,
        {
            "algorithm": "RandomForest",
            "n_estimators": 100,
            "max_depth": 5
        }
    )
)


# 6. Identify champion

champion = max(results, key=lambda x: x["f1"])

print("\n========== CHAMPION MODEL ==========")
print("Model:", champion["name"])
print("F1-score:", round(champion["f1"], 4))
print("Run ID:", champion["run_id"])