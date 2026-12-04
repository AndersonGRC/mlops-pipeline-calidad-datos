"""Cada sabotaje de la clase ("romper el pipeline") debe ser detenido por la validación,
salvo los que solo se notan al entrenar o probar el modelo (casos 6 y 7)."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.validate_data import load_contract, validate_dataset
from src.romper_datos import CASOS
from src.utils import load_config

ROOT = Path(__file__).resolve().parent.parent
CONTRACT = load_contract(ROOT / "data_contract.json")
SETTINGS = load_config()["validation"]


def _iris_rows():
    pytest.importorskip("sklearn")
    from src.prepare import load_iris_rows

    return [{k: str(v) for k, v in r.items()} for r in load_iris_rows()]


@pytest.mark.parametrize("caso", [c for c in CASOS if c.sabotaje], ids=lambda c: f"caso{c.numero}")
def test_validation_stops_exactly_the_cases_it_should(caso):
    rows = caso.sabotaje(_iris_rows())
    result = validate_dataset(list(rows[0]), rows, CONTRACT, SETTINGS)
    assert result["gate_passed"] is (caso.esperado != "validate"), caso.descripcion


def test_leakage_is_detected_before_training():
    pd = pytest.importorskip("pandas")
    from src.prepare import check_no_leakage
    from src.utils import QualityGateError

    train = pd.DataFrame({"id_muestra": ["IRIS-001", "IRIS-002"]})
    test = pd.DataFrame({"id_muestra": ["IRIS-002"]})
    with pytest.raises(QualityGateError, match="Fuga de datos"):
        check_no_leakage(train, test, "id_muestra")
    check_no_leakage(train.iloc[:1], test, "id_muestra")  # sin fuga: no falla
