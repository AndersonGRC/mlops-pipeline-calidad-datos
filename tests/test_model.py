"""Pruebas de los artefactos del pipeline (equivalente a tests/test_model.py de la clase).

Se ejecutan después del entrenamiento (`make all`). Si los artefactos aún no
existen, se omiten con un mensaje claro en vez de fallar.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.validate_data import load_contract
from src.utils import load_config, path_from_config

pd = pytest.importorskip("pandas")
joblib = pytest.importorskip("joblib")

ROOT = Path(__file__).resolve().parent.parent
CONFIG = load_config()
CONTRACT = load_contract(path_from_config(CONFIG, "contract"))
TARGET = CONTRACT["training_data"]["target"]["name"]
CLASSES = set(CONTRACT["training_data"]["target"]["allowed_values"])
FEATURES = [f["name"] for f in CONTRACT["fields"] if f["role"] == "feature"]
MODEL = path_from_config(CONFIG, "model")
TRAIN = path_from_config(CONFIG, "train_data")
TEST = path_from_config(CONFIG, "test_data")

needs_artifacts = pytest.mark.skipif(
    not (MODEL.exists() and TRAIN.exists() and TEST.exists()),
    reason="Artefactos no generados: ejecute `make all` (o `python run_pipeline.py`)",
)


@needs_artifacts
def test_processed_files_exist_and_are_not_empty():
    train, test = pd.read_csv(TRAIN), pd.read_csv(TEST)
    assert len(train) == 120 and len(test) == 30


@needs_artifacts
def test_processed_data_has_contract_columns_and_no_nulls():
    for df in (pd.read_csv(TRAIN), pd.read_csv(TEST)):
        assert set(FEATURES + [TARGET]) <= set(df.columns)
        assert not df.isna().any().any(), "los datos procesados no deben tener nulos"


@needs_artifacts
def test_target_domain():
    for df in (pd.read_csv(TRAIN), pd.read_csv(TEST)):
        assert set(df[TARGET].unique()) <= CLASSES


@needs_artifacts
def test_split_is_stratified_and_has_no_leakage():
    train, test = pd.read_csv(TRAIN), pd.read_csv(TEST)
    assert set(train["id_muestra"]).isdisjoint(test["id_muestra"]), "fuga de datos train/test"
    assert set(train[TARGET].value_counts()) == {40} and set(test[TARGET].value_counts()) == {10}


@needs_artifacts
def test_model_exists_and_loads():
    model = joblib.load(MODEL)
    assert hasattr(model, "predict") and sorted(int(c) for c in model.classes_) == sorted(CLASSES)


@needs_artifacts
def test_model_accuracy_meets_minimum():
    """Umbral de la clase: accuracy en test >= 0.80 (y F1 macro >= 0.80)."""
    from src.evaluate import compute_metrics
    from src.features import to_model_frame

    test = pd.read_csv(TEST, dtype={"id_muestra": str})
    y_pred = joblib.load(MODEL).predict(to_model_frame(test, CONTRACT))
    metrics = compute_metrics(test[TARGET], y_pred, sorted(CLASSES))
    assert metrics["accuracy"] >= CONFIG["quality_gates"]["min_accuracy"]
    assert metrics["f1_macro"] >= CONFIG["quality_gates"]["min_f1_macro"]


@needs_artifacts
@pytest.mark.parametrize("kind, status", [("valid", "accepted"), ("invalid", "rejected")])
def test_inference_respects_contract(kind, status):
    from src.predict import predict

    model = joblib.load(MODEL)
    labels = set(CONTRACT["training_data"]["target"]["labels"].values())
    for example in CONTRACT["examples"][kind]:
        response = predict(example["payload"], CONTRACT, model)
        assert response["status"] == status, example["id"]
        if status == "accepted":
            p = response["predicciones"][0]
            assert p["especie"] in labels and 0.0 <= p["probabilidad"] <= 1.0
        else:
            assert response["http_status"] == 422 and response["errores"]


@needs_artifacts
def test_reports_were_written():
    report = json.loads(path_from_config(CONFIG, "validation_report").read_text(encoding="utf-8"))
    assert report["gate_passed"] is True
    assert {c["check"] for c in report["dataset_checks"]} >= {
        "esquema_columnas", "volumen_minimo", "proporcion_invalidos", "claves_duplicadas", "balance_clases"}
