"""Pruebas de los artefactos del pipeline (estructura de la Semana 2 del curso).

Se ejecutan después del entrenamiento (`make all`). Si los artefactos aún no
existen, se omiten con un mensaje claro en vez de fallar.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.data_validation import load_contract
from src.utils import load_config, path_from_config

pd = pytest.importorskip("pandas")
joblib = pytest.importorskip("joblib")

ROOT = Path(__file__).resolve().parent.parent
CONFIG = load_config()
CONTRACT = load_contract(path_from_config(CONFIG, "contract"))
TARGET = CONTRACT["training_data"]["target"]["name"]
MODEL = path_from_config(CONFIG, "model")
TRAIN = path_from_config(CONFIG, "train_data")
TEST = path_from_config(CONFIG, "test_data")

needs_artifacts = pytest.mark.skipif(
    not (MODEL.exists() and TRAIN.exists() and TEST.exists()),
    reason="Artefactos no generados: ejecute `make all` (o `python run_pipeline.py`)",
)


@needs_artifacts
def test_data_loading():
    train, test = pd.read_csv(TRAIN), pd.read_csv(TEST)
    assert len(train) > 0 and len(test) > 0
    assert TARGET in train.columns and TARGET in test.columns
    assert not train.isna().any().any(), "los datos procesados no deben tener nulos"


@needs_artifacts
def test_split_is_stratified_and_disjoint():
    train, test = pd.read_csv(TRAIN), pd.read_csv(TEST)
    assert set(train["id_oportunidad"]).isdisjoint(test["id_oportunidad"]), "fuga de datos train/test"
    assert abs(train[TARGET].mean() - test[TARGET].mean()) < 0.02


@needs_artifacts
def test_model_exists():
    assert joblib.load(MODEL) is not None


@needs_artifacts
def test_model_meets_quality_gates():
    from src.evaluate import compute_metrics
    from src.features import to_model_frame

    test = pd.read_csv(TEST, dtype={"id_oportunidad": str})
    model = joblib.load(MODEL)
    metrics = compute_metrics(test[TARGET], model.predict_proba(to_model_frame(test, CONTRACT))[:, 1],
                              CONFIG["model"]["decision_threshold"])
    gates = CONFIG["quality_gates"]
    majority_rate = max(test[TARGET].mean(), 1 - test[TARGET].mean())
    assert metrics["roc_auc"] >= gates["min_roc_auc"]
    assert metrics["f1"] >= gates["min_f1"]
    assert metrics["accuracy"] >= majority_rate + gates["min_accuracy_lift_over_baseline"]


@needs_artifacts
@pytest.mark.parametrize("kind, status", [("valid", "accepted"), ("invalid", "rejected")])
def test_inference_respects_contract(kind, status):
    from src.predict import predict

    model = joblib.load(MODEL)
    for example in CONTRACT["examples"][kind]:
        response = predict(example["payload"], CONTRACT, model, 0.5)
        assert response["status"] == status, example["id"]
        if status == "accepted":
            p = response["predicciones"][0]["probabilidad_conversion"]
            assert 0.0 <= p <= 1.0
        else:
            assert response["http_status"] == 422 and response["errores"]


@needs_artifacts
def test_reports_were_written():
    report = json.loads(path_from_config(CONFIG, "validation_report").read_text(encoding="utf-8"))
    assert report["gate_passed"] is True
    assert {c["check"] for c in report["dataset_checks"]} >= {
        "esquema_columnas", "volumen_minimo", "proporcion_invalidos", "claves_duplicadas", "balance_clases"}
