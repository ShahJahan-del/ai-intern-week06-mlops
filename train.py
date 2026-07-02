import os
import mlflow
import mlflow.sklearn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, RocCurveDisplay

# 1. Initialize MLflow experiment
mlflow.set_experiment("Wine_Quality_MLOps")

# 2. Download and prepare the dataset (Original logic preserved)
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
df = pd.read_csv(url, sep=';')
df['target'] = (df['quality'] >= 6).astype(int)

X = df.drop(columns=['quality', 'target'])
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Define the 5 requested hyperparameter configurations
experiment_configs = [
    {"type": "DecisionTree", "max_depth": 3, "criterion": "gini", "run_name": "Tree_Depth_3"},
    {"type": "DecisionTree", "max_depth": 5, "criterion": "entropy", "run_name": "Tree_Depth_5_Entropy"},
    {"type": "DecisionTree", "max_depth": None, "criterion": "gini", "run_name": "Tree_Unconstrained"},
    {"type": "LogisticRegression", "C": 0.1, "max_iter": 1000, "run_name": "LogReg_Regularized"},
    {"type": "LogisticRegression", "C": 1.0, "max_iter": 1000, "run_name": "LogReg_Default"}
]

# 4. Loop through configurations for training and tracking
for config in experiment_configs:
    with mlflow.start_run(run_name=config["run_name"]):

        # Set core tags for easy filtering in the UI
        mlflow.set_tag("model_type", config["type"])

        # Initialize model based on configuration type
        if config["type"] == "DecisionTree":
            params = {"max_depth": config["max_depth"], "criterion": config["criterion"]}
            model = DecisionTreeClassifier(**params, random_state=42)
        else:
            params = {"C": config["C"], "max_iter": config["max_iter"]}
            model = LogisticRegression(**params, random_state=42)

        # Log hyperparameters for the current run
        mlflow.log_params(params)

        # Train the model
        model.fit(X_train, y_train)

        # Evaluate model performance
        y_pred = model.predict(X_test)
        y_probs = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="binary")
        auc = roc_auc_score(y_test, y_probs)

        # Log validation metrics to the MLflow server
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)
        mlflow.log_metric("auc", auc)

        # Generate and save the ROC curve as a temporary image
        fig, ax = plt.subplots(figsize=(6, 5))
        RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
        ax.plot([0, 1], [0, 1], color="navy", linestyle="--")
        ax.set_title(f"ROC Curve - {config['run_name']}")
        ax.grid(True)

        plot_path = f"roc_{config['run_name']}.png"
        plt.savefig(plot_path, dpi=150)
        plt.close(fig)

        # Upload the chart file to MLflow artifacts store
        mlflow.log_artifact(plot_path)
        os.remove(plot_path) # Clean up local temporary file

        # Log the trained model object
        mlflow.sklearn.log_model(sk_model=model, artifact_path="model")

        print(f"Run '{config['run_name']}' completed. F1-Score: {f1:.3f}")

print("\nAll 5 run configurations have been successfully tracked to MLflow!")