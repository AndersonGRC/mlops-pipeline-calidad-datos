"""Etapa 'evaluate': métricas en el conjunto de prueba y puertas de calidad del modelo.

"Validar no es probar": la validación (etapa validate) revisa los DATOS contra
el contrato antes de entrenar; esta etapa prueba el MODELO entrenado contra
umbrales de desempeño. Si no los alcanza, el pipeline se detiene y el modelo
no se aprueba.
"""
from __future__ import annotations

import logging
import sys
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score)

from src.validate_data import load_contract, primary_key
from src.features import to_model_frame
from src.utils import (QualityGateError, load_config, path_from_config, read_json, rel,
                       require_inputs, setup_logging, utc_now, write_json)

LOGGER = logging.getLogger("pipeline.evaluate")


def compute_metrics(y_true: pd.Series, y_pred, classes: list[int]) -> dict[str, Any]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=classes).tolist(),
    }


def top_importances(model, n: int = 10) -> list[dict[str, Any]]:
    names = model.named_steps["preprocesamiento"].get_feature_names_out()
    importances = model.named_steps["modelo"].feature_importances_
    ranked = sorted(zip(names, importances), key=lambda kv: -kv[1])[:n]
    return [{"variable": str(k), "importancia": round(float(v), 4)} for k, v in ranked]


def run(config: dict[str, Any]) -> dict[str, Any]:
    contract = load_contract(path_from_config(config, "contract"))
    model_path = path_from_config(config, "model")
    test_path = path_from_config(config, "test_data")
    train_path = path_from_config(config, "train_data")
    meta_path = path_from_config(config, "model_metadata")
    require_inputs(model_path, test_path, meta_path, hint="Ejecute primero: make train")

    target_spec = contract["training_data"]["target"]
    target, classes = target_spec["name"], target_spec["allowed_values"]
    pk = primary_key(contract)
    model = joblib.load(model_path)
    metadata = read_json(meta_path)
    test_df = pd.read_csv(test_path, dtype={pk: str})
    train_df = pd.read_csv(train_path, dtype={pk: str})
    X_test, y_test = to_model_frame(test_df, contract), test_df[target].astype(int)

    metrics = compute_metrics(y_test, model.predict(X_test), classes)
    majority = int(train_df[target].mode()[0])
    baseline_acc = round(float((y_test == majority).mean()), 4)
    train_acc = metadata.get("cv_metrics", {}).get("train_accuracy")

    q = config["quality_gates"]
    gates = [
        ("accuracy", metrics["accuracy"], q["min_accuracy"]),
        ("f1_macro", metrics["f1_macro"], q["min_f1_macro"]),
        ("accuracy_vs_linea_base", metrics["accuracy"],
         round(baseline_acc + q["min_accuracy_lift_over_baseline"], 4)),
    ]
    LOGGER.info("Métricas en test (n=%d flores nunca vistas en el entrenamiento):", len(y_test))
    for name in ("accuracy", "f1_macro", "precision_macro", "recall_macro"):
        LOGGER.info("  %-16s = %.4f", name, metrics[name])
    LOGGER.info("  matriz de confusión (filas=real, columnas=predicho, orden %s) = %s",
                classes, metrics["confusion_matrix"])
    if train_acc is not None:
        LOGGER.info("  accuracy train=%.4f vs test=%.4f (diferencia %.4f; una diferencia grande "
                    "sugiere sobreajuste)", train_acc, metrics["accuracy"], train_acc - metrics["accuracy"])
    LOGGER.info("Puertas de calidad del modelo:")
    gate_results = []
    for name, value, limit in gates:
        passed = value >= limit
        gate_results.append({"gate": name, "value": value, "operator": ">=", "threshold": limit,
                             "status": "PASS" if passed else "FAIL"})
        (LOGGER.info if passed else LOGGER.error)("  [%s] %-24s %.4f >= %.4f",
                                                  "PASS" if passed else "FAIL", name, value, limit)

    report = {
        "generated_at": utc_now(),
        "model": rel(model_path),
        "mlflow_run_id": metadata.get("mlflow_run_id"),
        "contract_version": contract["version"],
        "test_rows": len(y_test),
        "classes": {str(c): target_spec["labels"][str(c)] for c in classes},
        "metrics": metrics,
        "train_accuracy": train_acc,
        "baseline": {"strategy": "clase mayoritaria del train", "majority_class": majority,
                     "accuracy": baseline_acc},
        "cv_metrics": metadata.get("cv_metrics", {}),
        "feature_importances": top_importances(model),
        "quality_gates": gate_results,
        "gate_passed": all(g["status"] == "PASS" for g in gate_results),
    }
    report_path = write_json(path_from_config(config, "metrics_report"), report)
    LOGGER.info("Reporte de métricas: %s", rel(report_path))

    if config["mlflow"].get("enabled", True) and metadata.get("mlflow_run_id"):
        import mlflow
        mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
        with mlflow.start_run(run_id=metadata["mlflow_run_id"]):
            mlflow.log_metrics({f"test_{k}": v for k, v in metrics.items() if isinstance(v, float)})
            mlflow.log_metric("test_baseline_accuracy", baseline_acc)
            mlflow.set_tag("quality_gate", "PASS" if report["gate_passed"] else "FAIL")
            mlflow.log_artifact(str(report_path), artifact_path="evaluacion")

    if not report["gate_passed"]:
        failed = [g["gate"] for g in gate_results if g["status"] == "FAIL"]
        raise QualityGateError(f"El modelo NO supera las puertas de calidad: {failed}. "
                               "No se aprueba el modelo.")
    return {"accuracy": metrics["accuracy"], "f1_macro": metrics["f1_macro"]}


if __name__ == "__main__":
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    setup_logging(path_from_config(cfg, "log_file"))
    run(cfg)
