"""Pruebas del Contrato de Datos (contract testing): el contrato, el validador,
el generador de datos y el modelo deben coincidir."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.data_validation import feature_fields, load_contract, verify_contract_examples
from src.generate_data import COLUMNS, generate_dataset

ROOT = Path(__file__).resolve().parent.parent
CONTRACT = load_contract(ROOT / "contracts" / "data_contract.json")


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
        if spec["type"] == "string" and spec["role"] == "feature":
            assert spec.get("allowed_values"), f"{spec['name']} necesita un dominio"


def test_field_examples_satisfy_their_own_field_rules():
    from src.data_validation import validate_record

    record = {f["name"]: f["example"] for f in CONTRACT["fields"]}
    _, issues = validate_record(record, CONTRACT)
    assert issues == []


def test_generator_schema_matches_contract():
    expected = [f["name"] for f in CONTRACT["fields"]] + [CONTRACT["training_data"]["target"]["name"]]
    assert COLUMNS == expected


def test_generator_is_deterministic():
    a, _ = generate_dataset(50, 0.1, 2, seed=7)
    b, _ = generate_dataset(50, 0.1, 2, seed=7)
    assert a == b


def test_model_features_follow_contract_order():
    pytest.importorskip("sklearn")
    from src.features import build_preprocessor

    pre = build_preprocessor(CONTRACT)
    used = [col for _, _, cols in pre.transformers for col in cols]
    assert sorted(used) == sorted(f["name"] for f in feature_fields(CONTRACT))
