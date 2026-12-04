"""Pruebas del validador y del contrato. Prueban que cada regla atrape lo que debe
(y que no rechace flores que están bien)."""
from __future__ import annotations

import ast
import copy
import sys
from pathlib import Path

import pytest

from src.validate_data import (check_contract_structure, is_null, load_contract, parse_text,
                               validate_dataset, validate_record, verify_contract_examples)

ROOT = Path(__file__).resolve().parent.parent
CONTRACT = load_contract(ROOT / "data_contract.json")
VALID = CONTRACT["examples"]["valid"][0]["payload"]
SETTINGS = {"min_rows": 1, "max_invalid_ratio": 0.5, "max_duplicate_ratio": 0.5,
            "min_class_ratio": 0.0, "max_issues_in_report": 10}


def checks(issues):
    return {(i.field, i.check) for i in issues}


def with_changes(**changes):
    record = copy.deepcopy(VALID)
    record.update(changes)
    return record


# ---------------------------------------------------------------- independencia
def test_validator_uses_only_standard_library():
    """Requisito de la actividad: la validación no usa librerías externas."""
    tree = ast.parse((ROOT / "src" / "validate_data.py").read_text(encoding="utf-8"))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            modules.add(node.module.split(".")[0])
    external = {m for m in modules if m not in sys.stdlib_module_names and m not in {"src", "__future__"}}
    assert external == set(), f"imports externos en el validador: {external}"


# ---------------------------------------------------------------- nulos
@pytest.mark.parametrize("token", [None, "", "  ", "NA", "n/a", "null", "None", "NaN", float("nan")])
def test_null_tokens_are_detected(token):
    assert is_null(token)


@pytest.mark.parametrize("value", [0, 0.0, False, "0", "texto"])
def test_falsy_values_are_not_null(value):
    assert not is_null(value)


def test_null_in_required_field_is_rejected():
    _, issues = validate_record(with_changes(petal_width=None), CONTRACT)
    assert checks(issues) == {("petal_width", "not_null")}


# ---------------------------------------------------------------- tipos
@pytest.mark.parametrize("raw, ftype, expected", [
    ("12", "integer", (True, 12)),
    ("-3", "integer", (True, -3)),
    ("12.0", "integer", (False, None)),
    ("doce", "integer", (False, None)),
    ("3.5", "number", (True, 3.5)),
    ("1e3", "number", (True, 1000.0)),
    ("nan", "number", (False, None)),
    ("inf", "number", (False, None)),
    ("1_000", "number", (False, None)),
    ("3,5", "number", (False, None)),
    ("true", "boolean", (True, True)),
    ("0", "boolean", (True, False)),
    ("si", "boolean", (False, None)),
])
def test_strict_text_parsing(raw, ftype, expected):
    assert parse_text(raw, ftype) == expected


@pytest.mark.parametrize("field, value", [
    ("sepal_length", "5.1"),             # número entre comillas en JSON
    ("sepal_length", "cinco"),           # palabra en vez de número (caso de la clase)
    ("petal_length", "1,4"),             # coma decimal
    ("sepal_width", True),               # bool no es número
    ("petal_width", float("inf")),
    ("sepal_width", [3.5]),
])
def test_wrong_native_types_are_rejected(field, value):
    _, issues = validate_record(with_changes(**{field: value}), CONTRACT)
    assert (field, "type") in checks(issues)


def test_integer_is_accepted_for_number_field():
    _, issues = validate_record(with_changes(sepal_length=6), CONTRACT)
    assert issues == []


# ---------------------------------------------------------------- rangos lógicos
@pytest.mark.parametrize("field, value, check", [
    ("sepal_length", 3.9, "min"),
    ("sepal_length", 8.1, "max"),
    ("sepal_width", -3.0, "min"),        # medida negativa
    ("petal_length", 45.0, "max"),       # digitado en milímetros
    ("petal_width", 0.0, "min"),
    ("id_muestra", "IRIS-1", "pattern"),
    ("id_muestra", "iris-001", "pattern"),
])
def test_out_of_range_values_are_rejected(field, value, check):
    _, issues = validate_record(with_changes(**{field: value}), CONTRACT)
    assert (field, check) in checks(issues)


@pytest.mark.parametrize("field, value", [
    ("sepal_length", 8.0), ("sepal_width", 2.0), ("sepal_width", 4.5),
    ("petal_width", 0.1), ("petal_width", 2.5),
])
def test_range_limits_are_inclusive(field, value):
    """Prueba de valores extremos recomendada en clase: los límites se aceptan."""
    _, issues = validate_record(with_changes(**{field: value}), CONTRACT)
    assert issues == []


# ---------------------------------------------------------------- reglas entre campos
def test_rule_r01_petal_wider_than_long():
    _, issues = validate_record(with_changes(petal_length=1.2, petal_width=2.0), CONTRACT)
    assert checks(issues) == {("petal_width", "R01_ancho_petalo_vs_largo")}


def test_rule_r02_petal_longer_than_sepal():
    _, issues = validate_record(with_changes(sepal_length=4.2, petal_length=5.0), CONTRACT)
    assert checks(issues) == {("petal_length", "R02_petalo_vs_sepalo")}


def test_rules_are_skipped_when_a_field_is_already_invalid():
    """Un campo inválido no genera además un error de regla en cascada."""
    _, issues = validate_record(with_changes(petal_length="x", petal_width=2.0), CONTRACT)
    assert checks(issues) == {("petal_length", "type")}


# ---------------------------------------------------------------- estructura
def test_missing_and_unexpected_fields():
    record = with_changes(color="morado")
    del record["petal_length"]
    _, issues = validate_record(record, CONTRACT)
    assert checks(issues) == {("petal_length", "required"), ("color", "unexpected_field")}


def test_target_is_not_accepted_at_inference():
    """La variable objetivo pertenece al entrenamiento, no a la inferencia."""
    _, issues = validate_record(with_changes(species=1), CONTRACT)
    assert ("species", "unexpected_field") in checks(issues)


def test_identifier_is_optional_at_inference_but_checked_when_present():
    assert validate_record(with_changes(id_muestra="IRIS-150"), CONTRACT)[1] == []
    assert validate_record(VALID, CONTRACT)[1] == []


# ---------------------------------------------------------------- conjunto de datos
def _csv_row(**changes):
    row = {"id_muestra": "IRIS-010", **{k: str(v) for k, v in VALID.items()}, "species": "1"}
    row.update(changes)
    return row


def test_dataset_quarantines_bad_rows_and_duplicates():
    header = list(_csv_row())
    rows = [_csv_row(id_muestra="IRIS-010"),
            _csv_row(id_muestra="IRIS-011", species="0"),
            _csv_row(id_muestra="IRIS-011", species="0"),        # duplicado
            _csv_row(id_muestra="IRIS-012", petal_width="NA"),   # nulo
            _csv_row(id_muestra="IRIS-013", species="3")]        # especie inexistente
    result = validate_dataset(header, rows, CONTRACT, SETTINGS)
    assert result["summary"]["valid_rows"] == 2
    assert result["summary"]["invalid_rows"] == 3
    assert result["summary"]["duplicate_keys"] == 1
    assert result["issues_by_check"] == {"duplicate_key": 1, "not_null": 1, "allowed_values": 1}
    assert [r["linea_origen"] for r in result["_rejected_rows"]] == [4, 5, 6]


def test_dataset_gate_fails_when_schema_is_broken():
    header = [c for c in _csv_row() if c != "petal_length"]
    rows = [{k: v for k, v in _csv_row().items() if k != "petal_length"}]
    result = validate_dataset(header, rows, CONTRACT, SETTINGS)
    gate = {c["check"]: c["status"] for c in result["dataset_checks"]}
    assert gate["esquema_columnas"] == "FAIL" and result["gate_passed"] is False


# ---------------------------------------------------------------- contrato
def test_contract_structure_detects_inconsistencies():
    broken = copy.deepcopy(CONTRACT)
    broken["fields"][3]["type"] = "decimal"
    broken["rules"][0]["right_field"] = "campo_inexistente"
    errors = check_contract_structure(broken)
    assert any("tipo no soportado" in e for e in errors)
    assert any("campo desconocido" in e for e in errors)


# ---------------------------------------------------------------- contrato completo
@pytest.mark.parametrize("result", verify_contract_examples(CONTRACT), ids=lambda r: r["id"])
def test_each_contract_example_behaves_as_declared(result):
    assert result["status"] == "PASS", result["detail"]


def test_every_numeric_field_has_a_logical_range():
    for spec in CONTRACT["fields"]:
        if spec["type"] == "number":
            assert "min" in spec and "max" in spec, spec["name"]


def test_all_150_real_iris_flowers_satisfy_the_contract():
    """El contrato no debe rechazar ninguna flor real de Iris."""
    from src.prepare import cargar_iris

    df = cargar_iris()
    rows = [{k: str(v) for k, v in r.items()} for r in df.to_dict("records")]
    settings = {"min_rows": 150, "max_invalid_ratio": 0.0, "max_duplicate_ratio": 0.0,
                "min_class_ratio": 0.2, "max_issues_in_report": 10}
    result = validate_dataset(list(df.columns), rows, CONTRACT, settings)
    assert result["summary"]["invalid_rows"] == 0 and result["gate_passed"] is True
