"""Pruebas del Contrato de Datos (contract testing): el contrato, el validador,
los datos de Iris y el modelo deben coincidir."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.validate_data import (feature_fields, load_contract, validate_dataset, validate_record,
                                 verify_contract_examples)
from src.utils import load_config

ROOT = Path(__file__).resolve().parent.parent
CONTRACT = load_contract(ROOT / "data_contract.json")


def test_contract_has_valid_and_invalid_examples():
    assert len(CONTRACT["examples"]["valid"]) >= 1
    assert len(CONTRACT["examples"]["invalid"]) >= 1
    for example in CONTRACT["examples"]["invalid"]:
        assert example["expected_errors"], f"{example['id']} debe declarar sus errores esperados"


@pytest.mark.parametrize("result", verify_contract_examples(CONTRACT), ids=lambda r: r["id"])
def test_each_contract_example_behaves_as_declared(result):
    assert result["status"] == "PASS", result["detail"]


def test_every_field_is_fully_specified():
    for spec in CONTRACT["fields"]:
        assert {"name", "role", "type", "required", "nullable", "description"} <= spec.keys(), spec["name"]
        if spec["type"] in {"integer", "number"}:
            assert "min" in spec and "max" in spec, f"{spec['name']} necesita un rango lógico"


def test_field_examples_satisfy_their_own_field_rules():
    record = {f["name"]: f["example"] for f in CONTRACT["fields"]}
    _, issues = validate_record(record, CONTRACT)
    assert issues == []


def test_iris_schema_matches_contract():
    pytest.importorskip("sklearn")
    from src.prepare import load_iris_rows

    rows = load_iris_rows()
    expected = [f["name"] for f in CONTRACT["fields"]] + [CONTRACT["training_data"]["target"]["name"]]
    assert len(rows) == 150 and list(rows[0]) == expected


def test_all_150_real_iris_flowers_satisfy_the_contract():
    """Los rangos y reglas del contrato no rechazan ninguna flor real de Iris."""
    pytest.importorskip("sklearn")
    from src.prepare import load_iris_rows

    rows = [{k: str(v) for k, v in r.items()} for r in load_iris_rows()]
    result = validate_dataset(list(rows[0]), rows, CONTRACT, load_config()["validation"])
    assert result["summary"]["invalid_rows"] == 0 and result["gate_passed"] is True


def test_model_features_follow_contract_order():
    pytest.importorskip("sklearn")
    from src.features import build_preprocessor

    pre = build_preprocessor(CONTRACT)
    used = [col for _, _, cols in pre.transformers for col in cols]
    assert used == [f["name"] for f in feature_fields(CONTRACT)]
