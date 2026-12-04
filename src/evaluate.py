"""Etapa 'evaluate': métricas en el conjunto de prueba y puertas de calidad del modelo."""
from __future__ import annotations

import logging
import sys
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from src.data_validation import load_contract, primary_key
from src.features import to_model_frame
from src.utils import (QualityGateError, load_config, path_from_config, read_json, rel,
                       require_inputs, setup_logging, utc_now, write_json)

LOGGER = logging.getLogger("pipeline.evaluate")


def compute_metrics(y_true: pd.Series, proba, threshold: float) -> dict[str, Any]:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "average_precision": round(average_precision_score(y_true, proba), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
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

    target = contract["training_data"]["target"]["name"]
    pk = primary_key(contract)
    model = joblib.load(model_path)
    metadata = read_json(meta_path)
    test_df = pd.read_csv(test_path, dtype={pk: str})
    train_df = pd.read_csv(train_path, dtype={pk: str})
    X_test, y_test = to_model_frame(test_df, contract), test_df[target].astype(int)

    threshold = config["model"]["decision_threshold"]
    metrics = compute_metrics(y_test, model.predict_proba(X_test)[:, 1], threshold)
    majority = int(train_df[target].mode()[0])
    baseline_acc = round(float((y_test == majority).mean()), 4)

    gates_cfg = config["quality_gates"]
    # ROC-AUC >= 0.70 equivale a discriminación "aceptable" (Hosmer et al., 2013). La exactitud
    # no se exige en valor absoluto porque depende del balance de clases: se compara contra la
    # línea base de clase mayoritaria.
    gates = [
        ("roc_auc", metrics["roc_auc"], ">=", gates_cfg["min_roc_auc"]),
        ("f1", metrics["f1"], ">=", gates_cfg["min_f1"]),
        ("accuracy_vs_linea_base", metrics["accuracy"], ">=",
         round(baseline_acc + gates_cfg["min_accuracy_lift_over_baseline"], 4)),
    ]
    gate_results = []
    LOGGER.info("Métricas en test (n=%d, umbral=%.2f):", len(y_test), threshold)
    for name in ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"):
        LOGGER.info("  %-18s = %.4f", name, metrics[name])
    LOGGER.info("  matriz de confusión = %s", metrics["confusion_matrix"])
    LOGGER.info("Puertas de calidad del modelo:")
    for name, value, op, limit in gates:
        passed = value >= limit if op == ">=" else value > limit
        gate_results.append({"gate": name, "value": value, "operator": op, "threshold": limit,
                             "status": "PASS" if passed else "FAIL"})
        (LOGGER.info if passed else LOGGER.error)("  [%s] %-24s %.4f %s %.4f",
                                                  "PASS" if passed else "FAIL", name, value, op, limit)

    report = {
        "generated_at": utc_now(),
        "model": rel(model_path),
        "mlflow_run_id": metadata.get("mlflow_run_id"),
        "contract_version": contract["version"],
        "test_rows": len(y_test),
        "decision_threshold": threshold,
        "metrics": metrics,
        "baseline": {"strategy": "clase mayoritaria del train", "majority_class": majority,
                     "accuracy": baseline_acc},
        "cv_metrics": metadata.get("cv_metrics", {}),
        "feature_importances_top10": top_importances(model),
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
        raise QualityGateError(f"El modelo NO supera las puertas de calidad: {failed}")
    return {"roc_auc": metrics["roc_auc"], "f1": metrics["f1"], "accuracy": metrics["accuracy"]}


if __name__ == "__main__":
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    setup_logging(path_from_config(cfg, "log_file"))
    run(cfg)
