"""Etapa 'train': Random Forest con validación cruzada y registro en MLflow (experimento Proyecto_Final_Grado)."""
from __future__ import annotations

import logging
import platform
import statistics
import sys
from importlib.metadata import version
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from src.validate_data import feature_fields, load_contract, primary_key
from src.features import build_preprocessor, to_model_frame
from src.prepare import check_no_leakage
from src.utils import (ensure_parent, load_config, path_from_config, rel, require_inputs,
                       setup_logging, sha256_file, utc_now, write_json)

LOGGER = logging.getLogger("pipeline.train")
CV_SCORING = ["accuracy", "f1_macro", "precision_macro", "recall_macro"]


def build_pipeline(contract: dict[str, Any], config: dict[str, Any]) -> Pipeline:
    hp = config["model"]["hyperparameters"]
    return Pipeline([
        ("preprocesamiento", build_preprocessor(contract)),
        ("modelo", RandomForestClassifier(random_state=config["project"]["random_seed"], **hp)),
    ])


def _log_to_mlflow(config, contract, pipeline, X, params, cv_metrics, data_sha) -> str:
    import mlflow
    from mlflow.models import infer_signature

    ml = config["mlflow"]
    mlflow.set_tracking_uri(ml["tracking_uri"])
    mlflow.set_experiment(ml["experiment_name"])
    with mlflow.start_run(run_name=ml["run_name"]) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(cv_metrics)
        mlflow.set_tags({
            "etapa_curso": "Semana 2 - Pipeline y control de calidad",
            "contrato": contract["contract_name"],
            "version_contrato": contract["version"],
            "datos_train_sha256": data_sha,
            "python": platform.python_version(),
        })
        mlflow.log_artifact(str(path_from_config(config, "contract")), artifact_path="contrato")
        report = path_from_config(config, "validation_report")
        if report.exists():
            mlflow.log_artifact(str(report), artifact_path="calidad_datos")
        signature = infer_signature(X, pipeline.predict(X))
        mlflow.sklearn.log_model(
            pipeline,
            name=ml["registered_model_artifact"],
            signature=signature,
            input_example=X.head(3),
            pip_requirements=[f"{p}=={version(p)}" for p in ("scikit-learn", "pandas", "numpy", "joblib")],
            # MLflow 3 serializa con skops (formato seguro). El árbol de sklearn se declara
            # confiable de forma explícita porque el modelo lo genera este mismo pipeline.
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        return run.info.run_id


def run(config: dict[str, Any]) -> dict[str, Any]:
    contract = load_contract(path_from_config(config, "contract"))
    train_path = path_from_config(config, "train_data")
    require_inputs(train_path, hint="Ejecute primero: make prepare")
    seed = config["project"]["random_seed"]
    target = contract["training_data"]["target"]["name"]

    pk = primary_key(contract)
    df = pd.read_csv(train_path, dtype={pk: str})
    test_path = path_from_config(config, "test_data")
    if test_path.exists():  # fail-fast: no se entrena si hay fuga de datos train/test
        check_no_leakage(df, pd.read_csv(test_path, dtype={pk: str}), pk)
    X, y = to_model_frame(df, contract), df[target].astype(int)
    pipeline = build_pipeline(contract, config)

    folds = config["model"]["cv_folds"]
    LOGGER.info("Validación cruzada estratificada de %d pliegues sobre %d registros...", folds, len(X))
    scores = cross_validate(pipeline, X, y, scoring=CV_SCORING,
                            cv=StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed))
    cv_metrics: dict[str, float] = {}
    for metric in CV_SCORING:
        values = scores[f"test_{metric}"]
        cv_metrics[f"cv_{metric}_mean"] = round(statistics.fmean(values), 4)
        cv_metrics[f"cv_{metric}_std"] = round(statistics.stdev(values), 4)
        LOGGER.info("  CV %-9s = %.4f ± %.4f", metric, cv_metrics[f"cv_{metric}_mean"],
                    cv_metrics[f"cv_{metric}_std"])

    pipeline.fit(X, y)
    train_accuracy = round(float(pipeline.score(X, y)), 4)
    cv_metrics["train_accuracy"] = train_accuracy
    LOGGER.info("  accuracy en train = %.4f (se compara con test en la etapa evaluate)", train_accuracy)
    model_path = ensure_parent(path_from_config(config, "model"))
    joblib.dump(pipeline, model_path)
    LOGGER.info("Modelo entrenado y serializado -> %s", rel(model_path))

    params = {"algorithm": config["model"]["algorithm"], "random_seed": seed, "cv_folds": folds,
              "n_train": len(X), "n_features": X.shape[1],
              **config["model"]["hyperparameters"]}
    data_sha = sha256_file(train_path)
    run_id = None
    if config["mlflow"].get("enabled", True):
        run_id = _log_to_mlflow(config, contract, pipeline, X, params, cv_metrics, data_sha)
        LOGGER.info("Run de MLflow registrado: experimento '%s', run_id=%s",
                    config["mlflow"]["experiment_name"], run_id)

    metadata = {
        "trained_at": utc_now(),
        "model_path": rel(model_path),
        "mlflow_run_id": run_id,
        "mlflow_tracking_uri": config["mlflow"]["tracking_uri"],
        "contract": {"name": contract["contract_name"], "version": contract["version"]},
        "features": [f["name"] for f in feature_fields(contract)],
        "target": target,
        "params": params,
        "cv_metrics": cv_metrics,
        "train_data": {"path": rel(train_path), "sha256": data_sha, "rows": len(X),
                       "class_distribution": {str(k): int(v) for k, v in y.value_counts().sort_index().items()}},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        **{p: version(p) for p in ("scikit-learn", "pandas", "numpy", "joblib")}},
    }
    write_json(path_from_config(config, "model_metadata"), metadata)
    return {"cv_accuracy": cv_metrics["cv_accuracy_mean"], "cv_f1_macro": cv_metrics["cv_f1_macro_mean"],
            "mlflow_run_id": run_id}


if __name__ == "__main__":
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    setup_logging(path_from_config(cfg, "log_file"))
    run(cfg)
