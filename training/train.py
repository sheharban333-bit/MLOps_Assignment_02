import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
import sklearn

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, accuracy_score, roc_auc_score


def malignant_roc_auc(estimator, X, y):
    probabilities = estimator.predict_proba(X)
    malignant_index = list(estimator.classes_).index(0)

    actual_malignant = (np.array(y) == 0).astype(int)

    return roc_auc_score(
        actual_malignant,
        probabilities[:, malignant_index]
    )


def evaluate_model(model, X_train, y_train, X_test, y_test, cv):
    scoring = {
        "malignant_recall": lambda estimator, X, y:
            recall_score(y, estimator.predict(X), pos_label=0),

        "accuracy": "accuracy",

        "roc_auc": malignant_roc_auc
    }

    cv_results = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    malignant_index = list(model.classes_).index(0)
    actual_malignant = (np.array(y_test) == 0).astype(int)

    test_metrics = {
        "malignant_recall": float(
            recall_score(y_test, predictions, pos_label=0)
        ),
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),
        "roc_auc": float(
            roc_auc_score(
                actual_malignant,
                probabilities[:, malignant_index]
            )
        )
    }

    cv_metrics = {
        metric: float(np.mean(cv_results["test_" + metric]))
        for metric in scoring
    }

    return model, cv_metrics, test_metrics


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--data-path",
        default="data/raw/breast_cancer.csv"
    )

    parser.add_argument(
        "--output-dir",
        default="models"
    )

    parser.add_argument(
        "--model-version",
        default="1.0.0"
    )

    args = parser.parse_args()

    with open("params.yaml", "r") as file:
        params = yaml.safe_load(file)

    seed = params["seed"]

    df = pd.read_csv(args.data_path)

    X = df.drop(columns=["target"])
    y = df["target"]

    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=seed,
        stratify=y
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=params["models"]["logistic_regression"]["max_iter"],
                C=params["models"]["logistic_regression"]["C"],
                random_state=seed
            ))
        ]),

        "Random Forest": Pipeline([
            ("model", RandomForestClassifier(
                n_estimators=params["models"]["random_forest"]["n_estimators"],
                max_depth=params["models"]["random_forest"]["max_depth"],
                random_state=seed
            ))
        ])
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        print("\nTraining:", name)

        trained_model, cv_metrics, test_metrics = evaluate_model(
            model,
            X_train,
            y_train,
            X_test,
            y_test,
            cv
        )

        trained_models[name] = trained_model

        results[name] = {
            "cross_validation": cv_metrics,
            "test": test_metrics
        }

        print("Mean CV metrics:", cv_metrics)
        print("Test metrics:", test_metrics)

    selected_name = max(
        results,
        key=lambda name: results[name]["cross_validation"]["malignant_recall"]
    )

    selected_model = trained_models[selected_name]
    selected_test_metrics = results[selected_name]["test"]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "model.joblib"
    joblib.dump(selected_model, model_path)

    model_card = {
        "model_version": args.model_version,
        "model_family": selected_name,
        "feature_names": feature_names,
        "metrics": {
            "cross_validation": results[selected_name]["cross_validation"],
            "test": selected_test_metrics
        },
        "seed": seed,
        "sklearn_version": sklearn.__version__
    }

    with open(output_dir / "model_card.json", "w") as file:
        json.dump(model_card, file, indent=4)

    with open(output_dir / "metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    print("\nSelected model:", selected_name)
    print("Saved model:", model_path)
    print("Saved model card:", output_dir / "model_card.json")

    malignant_recall = selected_test_metrics["malignant_recall"]

    print("Selected model test malignant recall:", malignant_recall)

    if malignant_recall < 0.95:
        print("ERROR: Test malignant recall is below 0.95!")
        raise SystemExit(1)

    print("SUCCESS: Test malignant recall meets the 0.95 requirement.")


if __name__ == "__main__":
    main()