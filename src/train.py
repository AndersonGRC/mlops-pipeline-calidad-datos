"""Etapa 3: entrenar el modelo y registrarlo en MLflow.

Entreno un Random Forest de 100 árboles (semilla 42) con train.csv, hago una
validación cruzada de 5 pliegues para ver qué tan estable es, y lo pruebo con
test.csv, que el modelo nunca vio. Guardo el modelo en models/model.pkl y
registro parámetros, métricas, el contrato y el modelo en MLflow, en el
experimento "Proyecto_Final_Grado".

Aquí no se aprueba ni se rechaza el modelo: eso lo hace tests/test_model.py,
que exige accuracy >= 0.80 en test.
"""
from __future__ import annotations

import logging
import platform
import sys
import warnings
from importlib.metadata import version
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.utils import (ensure_parent, load_config, path_from_config, rel, require_inputs,
                       setup_logging, sha256_file, utc_now, write_json)
from src.validate_data import feature_fields, load_contract

LOGGER = logging.getLogger("pipeline.train")


def run(config: dict[str, Any]) -> dict[str, Any]:
    contract = load_contract(path_from_config(config, "contract"))
    train_path = path_from_config(config, "train_data")
    test_path = path_from_config(config, "test_data")
    require_inputs(train_path, test_path, hint="Primero corra las etapas prepare y validate.")

    features = [f["name"] for f in feature_fields(contract)]
    target = contract["training_data"]["target"]["name"]
    train, test = pd.read_csv(train_path), pd.read_csv(test_path)
    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]

    seed = config["project"]["random_seed"]
    n_trees = config["model"]["n_estimators"]
    model = RandomForestClassifier(n_estimators=n_trees, random_state=seed, n_jobs=1)

    folds = StratifiedKFold(n_splits=config["model"]["cv_folds"], shuffle=True, random_state=seed)
    cv = cross_val_score(model, X_train, y_train, cv=folds, scoring="accuracy")
    LOGGER.info("Validación cruzada (%d pliegues): accuracy %.4f ± %.4f",
                len(cv), cv.mean(), cv.std(ddof=1))

    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {
        "cv_accuracy_media": round(float(cv.mean()), 4),
        "cv_accuracy_desv": round(float(cv.std(ddof=1)), 4),
        "train_accuracy": round(float(model.score(X_train, y_train)), 4),
        "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "test_f1_macro": round(float(f1_score(y_test, pred, average="macro")), 4),
    }
    labels = contract["training_data"]["target"]["labels"]
    confusion = confusion_matrix(y_test, pred, labels=[0, 1, 2]).tolist()
    importances = dict(zip(features, (round(float(v), 4) for v in model.feature_importances_)))
    LOGGER.info("Accuracy en train = %.4f | accuracy en test = %.4f | F1 macro en test = %.4f",
                metrics["train_accuracy"], metrics["test_accuracy"], metrics["test_f1_macro"])
    LOGGER.info("Matriz de confusión en test (filas = real, columnas = predicha; %s): %s",
                ", ".join(labels.values()), confusion)

    model_path = ensure_parent(path_from_config(config, "model"))
    joblib.dump(model, model_path)
    LOGGER.info("Modelo guardado en %s", rel(model_path))

    run_id = None
    if config["mlflow"]["enabled"]:
        import mlflow

        mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
        mlflow.set_experiment(config["mlflow"]["experiment_name"])
        with mlflow.start_run(run_name=config["mlflow"]["run_name"]) as run:
            mlflow.log_params({"algoritmo": "RandomForestClassifier", "n_estimators": n_trees,
                               "random_state": seed, "test_size": config["split"]["test_size"],
                               "version_contrato": contract["version"]})
            mlflow.log_metrics(metrics)
            mlflow.set_tag("datos_train_sha256", sha256_file(train_path))
            mlflow.log_artifact(str(path_from_config(config, "contract")), artifact_path="contrato")
            with warnings.catch_warnings():  # aviso informativo de MLflow sobre la columna species (entera)
                warnings.simplefilter("ignore", UserWarning)
                mlflow.sklearn.log_model(
                    model, name="iris_model", input_example=X_train.head(3),
                    pip_requirements=[f"{p}=={version(p)}" for p in ("scikit-learn", "pandas", "numpy")],
                    skops_trusted_types=["sklearn.tree._tree.Tree"],  # MLflow 3 guarda el modelo con skops
                )
            run_id = run.info.run_id
        LOGGER.info("Run registrado en MLflow: experimento '%s', run_id=%s",
                    config["mlflow"]["experiment_name"], run_id)

    write_json(path_from_config(config, "metrics_report"), {
        "generated_at": utc_now(),
        "mlflow_run_id": run_id,
        "metrics": metrics,
        "confusion_matrix_test": confusion,
        "feature_importances": importances,
        "environment": {"python": platform.python_version(), "scikit-learn": version("scikit-learn")},
    })
    return {"test_accuracy": metrics["test_accuracy"], "mlflow_run_id": run_id}


if __name__ == "__main__":
    cfg = load_config()
    setup_logging(path_from_config(cfg, "log_file"))
    run(cfg)
