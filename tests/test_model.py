"""Pruebas automatizadas del modelo (etapa 4 del pipeline).

Son los mismos 10 chequeos que se mostraron en clase: que existan los
archivos, que los datos estén bien, que el modelo exista y cargue, que tenga
la accuracy mínima y que el contrato funcione.
"""
from __future__ import annotations

import json

import joblib
import pandas as pd
import pytest

from src.utils import load_config, path_from_config
from src.validate_data import feature_fields, load_contract, verify_contract_examples

CONFIG = load_config()
CONTRACT = load_contract(path_from_config(CONFIG, "contract"))
FEATURES = [f["name"] for f in feature_fields(CONTRACT)]
TARGET = CONTRACT["training_data"]["target"]["name"]
TRAIN = path_from_config(CONFIG, "train_data")
TEST = path_from_config(CONFIG, "test_data")
MODEL = path_from_config(CONFIG, "model")

pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="Primero corra: python run_pipeline.py")


def test_01_archivos_de_procesamiento_existen():
    assert TRAIN.exists() and TEST.exists()


def test_02_datos_no_estan_vacios():
    assert len(pd.read_csv(TRAIN)) > 0 and len(pd.read_csv(TEST)) > 0


def test_03_tienen_las_columnas_del_contrato():
    for path in (TRAIN, TEST):
        assert set(FEATURES + [TARGET]) <= set(pd.read_csv(path).columns)


def test_04_no_hay_valores_nulos():
    for path in (TRAIN, TEST):
        assert not pd.read_csv(path)[FEATURES + [TARGET]].isna().any().any()


def test_05_especie_solo_toma_valores_validos():
    allowed = set(CONTRACT["training_data"]["target"]["allowed_values"])
    for path in (TRAIN, TEST):
        assert set(pd.read_csv(path)[TARGET].unique()) <= allowed


def test_06_archivo_del_modelo_existe():
    assert MODEL.exists()


def test_07_modelo_se_puede_cargar():
    model = joblib.load(MODEL)
    assert hasattr(model, "predict")


def test_08_accuracy_minima_en_test():
    test = pd.read_csv(TEST)
    accuracy = joblib.load(MODEL).score(test[FEATURES], test[TARGET])
    minimo = CONFIG["quality_gates"]["min_accuracy"]
    assert accuracy >= minimo, f"accuracy {accuracy:.2f} < {minimo}"


def test_09_datos_pasaron_la_validacion_del_contrato():
    report = json.loads(path_from_config(CONFIG, "validation_report").read_text(encoding="utf-8"))
    assert report["passed"] is True


def test_10_contrato_funciona_con_el_modelo_en_inferencia():
    """Los ejemplos inválidos del contrato se rechazan y los válidos llegan al modelo
    y dan una especie que existe: el contrato es coherente con el modelo."""
    for example in verify_contract_examples(CONTRACT):
        assert example["status"] == "PASS", example
    model = joblib.load(MODEL)
    for example in CONTRACT["examples"]["valid"]:
        flor = pd.DataFrame([{f: example["payload"][f] for f in FEATURES}])
        especie = int(model.predict(flor)[0])
        assert str(especie) in CONTRACT["training_data"]["target"]["labels"], example["id"]
