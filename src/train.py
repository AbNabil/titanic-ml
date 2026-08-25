import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
import mlflow

mlflow.set_experiment("titanic")

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]


def main():
    with mlflow.start_run():
        # 1. Load raw data
        df = pd.read_csv(ROOT / "data" / "train.csv")
        print(df.isna().sum())

        # 2. Clean: patch Age holes, convert Sex text -> numbers
        df["Age"] = df["Age"].fillna(df["Age"].median())
        df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

        # 3. Separate inputs (X) from answers (y)
        X = df[FEATURES]
        y = df["Survived"]

        # 4. Split: 80% training, 20% hidden quiz set
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")

        mlflow.log_params({
            "model": "LogisticRegression",
            "test_size": 0.2,
            "random_state": 42,
            "features": ",".join(FEATURES),
        })

        # 5. Train: algorithm adjusts weights to match known answers
        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)

        # 6. Evaluate on data the model never saw
        y_pred = model.predict(X_test)
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "baseline_accuracy": float((y_test == 0).mean()),
        }
        print()
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        # 7. Save artifacts: trained weights + scores
        (ROOT / "models").mkdir(exist_ok=True)
        (ROOT / "reports").mkdir(exist_ok=True)
        joblib.dump(model, ROOT / "models" / "model.joblib")
        metrics_path = ROOT / "reports" / "metrics.json"
        metrics_json = json.dumps(metrics, indent=2)
        metrics_path.write_text(metrics_json, encoding="utf-8")
        print("\nSaved models/model.joblib and reports/metrics.json")

        mlflow.log_metrics(metrics)
        mlflow.log_artifact(
            str(ROOT / "models" / "model.joblib"), artifact_path="model"
        )


if __name__ == "__main__":
    main()
