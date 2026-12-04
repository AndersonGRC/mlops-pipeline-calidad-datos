"""Pruebas unitarias del validador (sin dependencias externas en el código bajo prueba)."""
from __future__ import annotations

import ast
import copy
import sys
from pathlib import Path

import pytest

from src.data_validation import (check_contract_structure, is_null, load_contract, parse_text,
                                 validate_dataset, validate_payload, validate_record)

ROOT = Path(__file__).resolve().parent.parent
CONTRACT = load_contract(ROOT / "contracts" / "data_contract.json")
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
    tree = ast.parse((ROOT / "src" / "data_validation.py").read_text(encoding="utf-8"))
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
    _, issues = validate_record(with_changes(valor_estimado_cop=None), CONTRACT)
    assert checks(issues) == {("valor_estimado_cop", "not_null")}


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
    ("dias_sin_movimiento", "4"),        # entero como texto en JSON
    ("dias_sin_movimiento", 4.0),        # decimal en campo entero
    ("numero_interacciones", True),      # bool no es entero
    ("valor_estimado_cop", float("inf")),
    ("es_cliente_recurrente", 1),        # 1 no es booleano en JSON estricto
    ("canal_origen", 5),
])
def test_wrong_native_types_are_rejected(field, value):
    _, issues = validate_record(with_changes(**{field: value}), CONTRACT)
    assert (field, "type") in checks(issues)


def test_integer_is_accepted_for_number_field():
    _, issues = validate_record(with_changes(valor_estimado_cop=1500000), CONTRACT)
    assert issues == []


# ---------------------------------------------------------------- rangos y dominios
@pytest.mark.parametrize("field, value, check", [
    ("dias_sin_movimiento", -1, "min"),
    ("dias_sin_movimiento", 366, "max"),
    ("descuento_ofrecido_pct", 60.01, "max"),
    ("valor_estimado_cop", 9999, "min"),
    ("tiempo_respuesta_horas", 721, "max"),
    ("canal_origen", "telegram", "allowed_values"),
    ("tipo_cliente", "Pyme", "allowed_values"),
    ("id_oportunidad", "OP-1234567", "pattern"),
    ("id_oportunidad", "op-000123", "pattern"),
])
def test_out_of_range_values_are_rejected(field, value, check):
    _, issues = validate_record(with_changes(**{field: value}), CONTRACT)
    assert (field, check) in checks(issues)


@pytest.mark.parametrize("field, value", [
    ("dias_sin_movimiento", 0), ("dias_sin_movimiento", 365),
    ("descuento_ofrecido_pct", 60), ("valor_estimado_cop", 200000000),
])
def test_range_limits_are_inclusive(field, value):
    _, issues = validate_record(with_changes(**{field: value}), CONTRACT)
    assert issues == []


# ---------------------------------------------------------------- reglas de negocio
def test_rule_r01_more_quotes_than_interactions():
    _, issues = validate_record(with_changes(numero_interacciones=1, numero_cotizaciones=2), CONTRACT)
    assert checks(issues) == {("numero_cotizaciones", "R01_cotizaciones_vs_interacciones")}


def test_rule_r02_discount_without_quote():
    _, issues = validate_record(with_changes(numero_cotizaciones=0, descuento_ofrecido_pct=5), CONTRACT)
    assert checks(issues) == {("numero_cotizaciones", "R02_descuento_requiere_cotizacion")}


def test_rules_are_skipped_when_a_field_is_already_invalid():
    """Un campo inválido no genera además un error de regla en cascada."""
    _, issues = validate_record(with_changes(numero_interacciones="x", numero_cotizaciones=5), CONTRACT)
    assert checks(issues) == {("numero_interacciones", "type")}


# ---------------------------------------------------------------- estructura
def test_missing_and_unexpected_fields():
    record = with_changes(correo_cliente="a@b.co")
    del record["tipo_cliente"]
    _, issues = validate_record(record, CONTRACT)
    assert checks(issues) == {("tipo_cliente", "required"), ("correo_cliente", "unexpected_field")}


def test_target_is_not_accepted_at_inference():
    """La variable objetivo pertenece al entrenamiento, no a la inferencia."""
    _, issues = validate_record(with_changes(convirtio=1), CONTRACT)
    assert ("convirtio", "unexpected_field") in checks(issues)


# ---------------------------------------------------------------- inferencia por lotes
def test_payload_accepts_single_list_and_records():
    for payload in (VALID, [VALID], {"records": [VALID, VALID]}):
        valid, errors = validate_payload(payload, CONTRACT)
        assert errors == [] and len(valid) >= 1


def test_payload_is_atomic_when_one_record_fails():
    bad = with_changes(dias_sin_movimiento=-5)
    valid, errors = validate_payload({"records": [VALID, bad]}, CONTRACT)
    assert valid == [] and {e["index"] for e in errors} == {1}


@pytest.mark.parametrize("payload", ["texto", [1, 2], [], {"records": []}])
def test_payload_structure_errors(payload):
    valid, errors = validate_payload(payload, CONTRACT)
    assert valid == [] and errors


# ---------------------------------------------------------------- conjunto de datos
def _csv_row(**changes):
    row = {k: str(v).lower() if isinstance(v, bool) else str(v) for k, v in VALID.items()}
    row["convirtio"] = "1"
    row.update(changes)
    return row


def test_dataset_quarantines_bad_rows_and_duplicates():
    header = list(_csv_row())
    rows = [_csv_row(id_oportunidad="OP-000010"),
            _csv_row(id_oportunidad="OP-000011", convirtio="0"),
            _csv_row(id_oportunidad="OP-000011", convirtio="0"),       # duplicado
            _csv_row(id_oportunidad="OP-000012", valor_estimado_cop="NA"),
            _csv_row(id_oportunidad="OP-000013", convirtio="2")]
    result = validate_dataset(header, rows, CONTRACT, SETTINGS)
    assert result["summary"]["valid_rows"] == 2
    assert result["summary"]["invalid_rows"] == 3
    assert result["summary"]["duplicate_keys"] == 1
    assert result["issues_by_check"] == {"duplicate_key": 1, "not_null": 1, "allowed_values": 1}
    assert [r["linea_origen"] for r in result["_rejected_rows"]] == [4, 5, 6]


def test_dataset_gate_fails_when_schema_is_broken():
    header = [c for c in _csv_row() if c != "tipo_cliente"]
    rows = [{k: v for k, v in _csv_row().items() if k != "tipo_cliente"}]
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
