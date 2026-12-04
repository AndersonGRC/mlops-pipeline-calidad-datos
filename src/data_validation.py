"""Validación de datos de entrada guiada por el Contrato de Datos.

Este módulo usa solo la biblioteca estándar de Python; no depende de pandas,
Great Expectations ni Pydantic. Todas las reglas salen de
``contracts/data_contract.json``, la única fuente de verdad: si cambia el
contrato, cambia la validación sin tocar el código.

Controles por registro:
    required          el campo obligatorio está presente
    unexpected_field  no llegan campos fuera del contrato
    not_null          el campo no admite nulos (None, NaN, "", "NA", ...)
    type              tipo correcto: integer, number, boolean o string; no
                      acepta bool como entero ni NaN/inf como número
    min / max         rango lógico (inclusivo)
    allowed_values    dominio de las categorías
    pattern           formato con expresión regular (p. ej. el ID)
    R0x_*             reglas de negocio entre campos

Controles de conjunto (lote de entrenamiento):
    esquema de columnas, claves duplicadas, volumen mínimo, proporción de
    registros inválidos y balance de clases del objetivo.

Uso:
    python -m src.data_validation              # valida el CSV crudo (etapa validate)
    python -m src.data_validation --contract   # verifica los ejemplos del contrato
"""
from __future__ import annotations

import argparse
import csv
import logging
import math
import operator
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from src.utils import (
    PipelineError,
    QualityGateError,
    ensure_parent,
    load_config,
    path_from_config,
    read_json,
    rel,
    require_inputs,
    setup_logging,
    sha256_file,
    utc_now,
    write_json,
)

LOGGER = logging.getLogger("pipeline.validation")

SUPPORTED_TYPES = {"integer", "number", "boolean", "string"}
OPERATORS = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
    "!=": operator.ne,
}
DEFAULT_NULL_TOKENS = ("", "NA", "N/A", "null", "None", "NaN")
_INT_RE = re.compile(r"^[+-]?\d+$")
_NUMBER_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
_TRUE_TOKENS = {"true", "1"}
_FALSE_TOKENS = {"false", "0"}


# --------------------------------------------------------------------------- #
# Estructuras de resultado
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ValidationIssue:
    """Un incumplimiento concreto del contrato."""

    field: str
    check: str
    message: str
    value: Any = None

    def key(self) -> tuple[str, str]:
        return (self.field, self.check)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Contrato
# --------------------------------------------------------------------------- #
def load_contract(path: Path) -> dict[str, Any]:
    """Carga el contrato y revisa que sea coherente antes de usarlo."""
    if not path.exists():
        raise PipelineError(f"No existe el Contrato de Datos: {path}")
    contract = read_json(path)
    errors = check_contract_structure(contract)
    if errors:
        raise PipelineError("Contrato de Datos inválido: " + "; ".join(errors))
    return contract


def check_contract_structure(contract: dict[str, Any]) -> list[str]:
    """Revisa la sintaxis del contrato. Devuelve una lista de errores (vacía si está bien)."""
    errors: list[str] = []
    for key in ("contract_name", "version", "fields", "rules", "examples", "training_data"):
        if key not in contract:
            errors.append(f"falta la clave '{key}'")
    if errors:
        return errors

    names: set[str] = set()
    for spec in contract["fields"] + [contract["training_data"]["target"]]:
        name = spec.get("name")
        if not name:
            errors.append("hay un campo sin 'name'")
            continue
        if name in names:
            errors.append(f"campo duplicado '{name}'")
        names.add(name)
        if spec.get("type") not in SUPPORTED_TYPES:
            errors.append(f"'{name}': tipo no soportado {spec.get('type')!r}")
        if "min" in spec and "max" in spec and spec["min"] > spec["max"]:
            errors.append(f"'{name}': min > max")
        if "pattern" in spec:
            try:
                re.compile(spec["pattern"])
            except re.error as exc:
                errors.append(f"'{name}': patrón inválido ({exc})")

    for rule in contract["rules"]:
        rid = rule.get("id", "<sin id>")
        if rule.get("type") == "comparison":
            refs = [rule.get("left"), rule.get("right_field")]
            ops = [rule.get("operator")]
        elif rule.get("type") == "conditional":
            refs = [rule.get("if", {}).get("field"), rule.get("then", {}).get("field")]
            ops = [rule.get("if", {}).get("operator"), rule.get("then", {}).get("operator")]
        else:
            errors.append(f"regla {rid}: tipo desconocido {rule.get('type')!r}")
            continue
        errors += [f"regla {rid}: campo desconocido {r!r}" for r in refs if r not in names]
        errors += [f"regla {rid}: operador inválido {o!r}" for o in ops if o not in OPERATORS]
    return errors


def feature_fields(contract: dict[str, Any]) -> list[dict[str, Any]]:
    return [f for f in contract["fields"] if f.get("role") == "feature"]


def primary_key(contract: dict[str, Any]) -> str:
    return contract["training_data"]["primary_key"]


# --------------------------------------------------------------------------- #
# Primitivas de validación
# --------------------------------------------------------------------------- #
def is_null(value: Any, null_tokens: Iterable[str] = DEFAULT_NULL_TOKENS) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str):
        token = value.strip().lower()
        return token in {t.lower() for t in null_tokens}
    return False


def parse_text(raw: str, ftype: str) -> tuple[bool, Any]:
    """Convierte un valor de texto (CSV) al tipo del contrato, de forma estricta."""
    text = raw.strip()
    if ftype == "integer":
        return (True, int(text)) if _INT_RE.match(text) else (False, None)
    if ftype == "number":
        if not _NUMBER_RE.match(text):  # rechaza 'nan', 'inf', '1_000', '3,5'
            return False, None
        value = float(text)
        return (True, value) if math.isfinite(value) else (False, None)
    if ftype == "boolean":
        token = text.lower()
        if token in _TRUE_TOKENS:
            return True, True
        if token in _FALSE_TOKENS:
            return True, False
        return False, None
    return True, text  # string


def check_native_type(value: Any, ftype: str) -> bool:
    """Revisión estricta para JSON: no hay coerción implícita."""
    if ftype == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if ftype == "number":
        return (isinstance(value, (int, float)) and not isinstance(value, bool)
                and math.isfinite(value))
    if ftype == "boolean":
        return isinstance(value, bool)
    if ftype == "string":
        return isinstance(value, str)
    return False


def _check_constraints(name: str, value: Any, spec: dict[str, Any]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    if "min" in spec and value < spec["min"]:
        issues.append(ValidationIssue(name, "min", f"{value} < mínimo {spec['min']}", value))
    if "max" in spec and value > spec["max"]:
        issues.append(ValidationIssue(name, "max", f"{value} > máximo {spec['max']}", value))
    if "allowed_values" in spec and value not in spec["allowed_values"]:
        issues.append(ValidationIssue(
            name, "allowed_values", f"{value!r} no pertenece a {spec['allowed_values']}", value))
    if "pattern" in spec and not re.fullmatch(spec["pattern"], value):
        issues.append(ValidationIssue(
            name, "pattern", f"{value!r} no cumple el patrón {spec['pattern']}", value))
    return issues


def _evaluate_rule(rule: dict[str, Any], rec: dict[str, Any]) -> tuple[bool | None, str]:
    """Evalúa una regla entre campos.

    Devuelve (cumple, campo_reportado). ``cumple`` es None si la regla no se
    puede evaluar porque algún campo involucrado ya es inválido; ese error ya
    quedó reportado.
    """
    if rule["type"] == "comparison":
        left, right = rule["left"], rule["right_field"]
        if left not in rec or right not in rec or rec[left] is None or rec[right] is None:
            return None, left
        return OPERATORS[rule["operator"]](rec[left], rec[right]), left

    cond, then = rule["if"], rule["then"]
    if any(rec.get(f) is None for f in (cond["field"], then["field"])):
        return None, then["field"]
    if not OPERATORS[cond["operator"]](rec[cond["field"]], cond["value"]):
        return True, then["field"]  # el antecedente no aplica: la regla se cumple
    return OPERATORS[then["operator"]](rec[then["field"]], then["value"]), then["field"]


# --------------------------------------------------------------------------- #
# Validación de un registro
# --------------------------------------------------------------------------- #
def validate_record(
    record: dict[str, Any],
    contract: dict[str, Any],
    *,
    from_text: bool = False,
    include_target: bool = False,
) -> tuple[dict[str, Any], list[ValidationIssue]]:
    """Valida un registro contra el contrato.

    Args:
        record: diccionario campo -> valor.
        contract: Contrato de Datos ya cargado.
        from_text: True para valores leídos de CSV, que se convierten con
            reglas estrictas; False para JSON (tipos nativos, sin coerción).
        include_target: True para datos de entrenamiento, que traen la
            variable objetivo.

    Returns:
        (registro_tipado, lista_de_errores). Si la lista está vacía, el
        registro cumple el contrato.
    """
    specs = list(contract["fields"])
    if include_target:
        specs.append(contract["training_data"]["target"])
    null_tokens = contract["training_data"].get("null_tokens", DEFAULT_NULL_TOKENS)

    issues: list[ValidationIssue] = []
    clean: dict[str, Any] = {}

    if contract["inference"].get("unknown_fields_policy", "reject") == "reject":
        allowed = {s["name"] for s in specs}
        for name in record:
            if name not in allowed:
                issues.append(ValidationIssue(
                    name, "unexpected_field", "campo no definido en el contrato", record[name]))

    for spec in specs:
        name, ftype = spec["name"], spec["type"]
        if name not in record:
            if spec.get("required", True):
                issues.append(ValidationIssue(name, "required", "campo obligatorio ausente"))
            continue
        raw = record[name]
        if is_null(raw, null_tokens):
            if not spec.get("nullable", False):
                issues.append(ValidationIssue(name, "not_null", "valor nulo no permitido", raw))
            clean[name] = None
            continue

        if from_text and isinstance(raw, str):
            ok, value = parse_text(raw, ftype)
        else:
            ok, value = check_native_type(raw, ftype), raw
        if not ok:
            issues.append(ValidationIssue(
                name, "type", f"se esperaba {ftype}, llegó {type(raw).__name__} {raw!r}", raw))
            clean[name] = None
            continue

        field_issues = _check_constraints(name, value, spec)
        issues.extend(field_issues)
        clean[name] = None if field_issues else value

    for rule in contract["rules"]:
        ok, field = _evaluate_rule(rule, clean)
        if ok is False:
            issues.append(ValidationIssue(field, rule["id"], rule["description"]))

    return clean, issues


def validate_payload(
    payload: dict[str, Any] | list[dict[str, Any]],
    contract: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Valida la entrada de inferencia (JSON): un registro, una lista o {"records": [...]}.

    Returns:
        (registros_validos, errores). La política es atómica: si hay al menos
        un error, la solicitud entera se rechaza.
    """
    if isinstance(payload, dict) and "records" in payload:
        records = payload["records"]
    elif isinstance(payload, dict):
        records = [payload]
    else:
        records = payload
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        return [], [{"index": None, "field": None, "check": "structure",
                     "message": "se esperaba un objeto JSON o una lista de objetos"}]
    max_batch = contract["inference"].get("max_batch_size", 1000)
    if not records or len(records) > max_batch:
        return [], [{"index": None, "field": None, "check": "batch_size",
                     "message": f"el lote debe tener entre 1 y {max_batch} registros"}]

    valid, errors = [], []
    for idx, record in enumerate(records):
        clean, issues = validate_record(record, contract, from_text=False)
        if issues:
            errors += [{"index": idx, **issue.to_dict()} for issue in issues]
        else:
            valid.append(clean)
    return (valid if not errors else []), errors


# --------------------------------------------------------------------------- #
# Validación de un conjunto de datos (CSV de entrenamiento)
# --------------------------------------------------------------------------- #
def validate_dataset(
    header: list[str],
    rows: Iterable[dict[str, str]],
    contract: dict[str, Any],
    settings: dict[str, Any],
) -> dict[str, Any]:
    """Valida un lote completo y separa los registros válidos de los rechazados."""
    pk = primary_key(contract)
    target = contract["training_data"]["target"]["name"]
    expected_cols = [f["name"] for f in contract["fields"]] + [target]

    missing_cols = [c for c in expected_cols if c not in header]
    unexpected_cols = [c for c in header if c not in expected_cols]

    valid_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    issue_counter: Counter[tuple[str, str]] = Counter()
    null_counter: Counter[str] = Counter()
    sample_issues: list[dict[str, Any]] = []
    seen_keys: dict[Any, int] = {}
    duplicates = 0
    total = 0

    for line_no, row in enumerate(rows, start=2):  # la línea 1 es el encabezado
        total += 1
        clean, issues = validate_record(row, contract, from_text=True, include_target=True)
        for issue in issues:
            if issue.check == "not_null":
                null_counter[issue.field] += 1

        key = clean.get(pk)
        if key is not None:
            if key in seen_keys:
                duplicates += 1
                issues.append(ValidationIssue(
                    pk, "duplicate_key", f"clave repetida (primera aparición en línea {seen_keys[key]})", key))
            else:
                seen_keys[key] = line_no

        if issues:
            for issue in issues:
                issue_counter[issue.key()] += 1
                if len(sample_issues) < settings.get("max_issues_in_report", 50):
                    sample_issues.append({"linea": line_no, **issue.to_dict()})
            rejected_rows.append({
                **{k: v for k, v in row.items() if k is not None},
                "linea_origen": line_no,
                "motivos_rechazo": ";".join(f"{i.field}:{i.check}" for i in issues),
            })
        else:
            valid_rows.append(clean)

    invalid = len(rejected_rows)
    invalid_ratio = invalid / total if total else 1.0
    duplicate_ratio = duplicates / total if total else 0.0
    class_counts = Counter(r[target] for r in valid_rows)
    n_valid = len(valid_rows)
    class_ratios = {str(c): class_counts.get(c, 0) / n_valid if n_valid else 0.0
                    for c in contract["training_data"]["target"]["allowed_values"]}

    # ---- Puertas de calidad del conjunto ------------------------------------
    checks = [
        _gate("esquema_columnas", not missing_cols and not unexpected_cols,
              f"faltantes={missing_cols or 'ninguna'}; inesperadas={unexpected_cols or 'ninguna'}"),
        _gate("volumen_minimo", n_valid >= settings["min_rows"],
              f"{n_valid} registros válidos (mínimo {settings['min_rows']})"),
        _gate("proporcion_invalidos", invalid_ratio <= settings["max_invalid_ratio"],
              f"{invalid_ratio:.2%} inválidos (máximo {settings['max_invalid_ratio']:.0%})"),
        _gate("claves_duplicadas", duplicate_ratio <= settings["max_duplicate_ratio"],
              f"{duplicates} duplicados = {duplicate_ratio:.2%} (máximo {settings['max_duplicate_ratio']:.0%})"),
        _gate("balance_clases", n_valid > 0 and min(class_ratios.values()) >= settings["min_class_ratio"],
              "proporciones " + ", ".join(f"{k}={v:.1%}" for k, v in class_ratios.items())
              + f" (mínimo por clase {settings['min_class_ratio']:.0%})"),
    ]

    # ---- Controles por campo (lo que el log debe mostrar) --------------------
    field_checks = []
    specs = contract["fields"] + [contract["training_data"]["target"]]
    for spec in specs:
        applicable = ["required", "not_null", "type"]
        applicable += [c for c in ("min", "max", "allowed_values", "pattern") if c in spec]
        if spec["name"] == pk:
            applicable.append("duplicate_key")
        for check in applicable:
            failures = issue_counter.get((spec["name"], check), 0)
            field_checks.append({"field": spec["name"], "check": check,
                                 "failures": failures, "status": "PASS" if failures == 0 else "FAIL"})
    for rule in contract["rules"]:
        failures = sum(n for (f, c), n in issue_counter.items() if c == rule["id"])
        field_checks.append({"field": "*", "check": rule["id"], "failures": failures,
                             "status": "PASS" if failures == 0 else "FAIL"})
    for (field, check), n in issue_counter.items():
        if check == "unexpected_field":
            field_checks.append({"field": field, "check": check, "failures": n, "status": "FAIL"})

    return {
        "summary": {
            "total_rows": total,
            "valid_rows": n_valid,
            "invalid_rows": invalid,
            "invalid_ratio": round(invalid_ratio, 6),
            "duplicate_keys": duplicates,
            "class_distribution": {str(k): v for k, v in sorted(class_counts.items())},
        },
        "dataset_checks": checks,
        "field_checks": field_checks,
        "nulls_by_field": dict(null_counter),
        "issues_by_check": _group_counts(issue_counter, by="check"),
        "issues_by_field": _group_counts(issue_counter, by="field"),
        "sample_issues": sample_issues,
        "gate_passed": all(c["status"] == "PASS" for c in checks),
        "_valid_rows": valid_rows,
        "_rejected_rows": rejected_rows,
    }


def _gate(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"check": name, "status": "PASS" if passed else "FAIL", "detail": detail}


def _group_counts(counter: Counter[tuple[str, str]], by: str) -> dict[str, int]:
    grouped: defaultdict[str, int] = defaultdict(int)
    for (field, check), n in counter.items():
        grouped[check if by == "check" else field] += n
    return dict(sorted(grouped.items(), key=lambda kv: -kv[1]))


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    ensure_parent(path)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------- #
# Verificación de los ejemplos del contrato (contract testing)
# --------------------------------------------------------------------------- #
def verify_contract_examples(contract: dict[str, Any]) -> list[dict[str, Any]]:
    """Comprueba que el validador y el contrato coincidan.

    Cada ejemplo válido debe pasar sin errores. Cada ejemplo inválido debe
    fallar exactamente con los errores declarados en ``expected_errors``.
    """
    results = []
    for example in contract["examples"]["valid"]:
        _, issues = validate_record(example["payload"], contract)
        results.append({
            "id": example["id"], "expected": "valid",
            "status": "PASS" if not issues else "FAIL",
            "detail": "sin errores" if not issues else [i.to_dict() for i in issues],
        })
    for example in contract["examples"]["invalid"]:
        _, issues = validate_record(example["payload"], contract)
        found = {i.key() for i in issues}
        expected = {(e["field"], e["check"]) for e in example["expected_errors"]}
        results.append({
            "id": example["id"], "expected": "invalid",
            "status": "PASS" if found == expected else "FAIL",
            "detail": {
                "detectados": sorted(f"{f}:{c}" for f, c in found),
                "esperados": sorted(f"{f}:{c}" for f, c in expected),
            },
        })
    return results


# --------------------------------------------------------------------------- #
# Etapas del pipeline
# --------------------------------------------------------------------------- #
def run_contract_check(config: dict[str, Any]) -> dict[str, Any]:
    """Etapa 'contract': valida la estructura del contrato y sus ejemplos."""
    contract_path = path_from_config(config, "contract")
    contract = load_contract(contract_path)
    LOGGER.info("Contrato %s v%s cargado (%d campos, %d reglas)",
                contract["contract_name"], contract["version"],
                len(contract["fields"]), len(contract["rules"]))
    results = verify_contract_examples(contract)
    for r in results:
        log = LOGGER.info if r["status"] == "PASS" else LOGGER.error
        log("[%s] ejemplo %-6s (se espera %-7s) -> %s", r["status"], r["id"], r["expected"],
            r["detail"] if r["expected"] == "invalid" else "sin errores")
    passed = all(r["status"] == "PASS" for r in results)
    report = {
        "generated_at": utc_now(),
        "contract": {"name": contract["contract_name"], "version": contract["version"],
                     "sha256": sha256_file(contract_path)},
        "examples": results,
        "passed": passed,
    }
    write_json(path_from_config(config, "contract_report"), report)
    if not passed:
        raise QualityGateError("El contrato y el validador no coinciden (revise reports/contract_check.json)")
    return {"ejemplos_verificados": len(results), "version_contrato": contract["version"]}


def run(config: dict[str, Any]) -> dict[str, Any]:
    """Etapa 'validate': valida el CSV crudo y aplica la puerta de calidad."""
    contract_path = path_from_config(config, "contract")
    raw_path = path_from_config(config, "raw_data")
    require_inputs(raw_path, hint="Ejecute primero: make data")
    contract = load_contract(contract_path)
    settings = config["validation"]

    with raw_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = list(reader.fieldnames or [])
        result = validate_dataset(header, reader, contract, settings)

    valid_rows = result.pop("_valid_rows")
    rejected_rows = result.pop("_rejected_rows")
    target = contract["training_data"]["target"]["name"]
    columns = [f["name"] for f in contract["fields"]] + [target]
    valid_path = path_from_config(config, "validated_data")
    quarantine_path = path_from_config(config, "quarantine_data")
    _write_csv(valid_path, valid_rows, columns)
    _write_csv(quarantine_path, rejected_rows, header + ["linea_origen", "motivos_rechazo"])

    # Comparar contra las anomalías inyectadas a propósito (verdad conocida).
    anomaly_path = path_from_config(config, "injected_anomalies")
    if anomaly_path.exists():
        injected = read_json(anomaly_path)["anomalies"]
        rejected_lines = {r["linea_origen"] for r in rejected_rows}
        detected = sum(1 for a in injected if a["linea"] in rejected_lines)
        recall = detected / len(injected) if injected else 1.0
        min_recall = config["quality_gates"]["min_injected_anomaly_recall"]
        result["dataset_checks"].append(_gate(
            "deteccion_anomalias_inyectadas", recall >= min_recall,
            f"{detected}/{len(injected)} anomalías inyectadas detectadas (recall={recall:.0%})"))
        result["gate_passed"] = all(c["status"] == "PASS" for c in result["dataset_checks"])

    # ---- Log: qué validaciones pasaron y cuáles fallaron --------------------
    LOGGER.info("Controles por campo (contrato %s v%s):", contract["contract_name"], contract["version"])
    for fc in result["field_checks"]:
        log = LOGGER.info if fc["status"] == "PASS" else LOGGER.warning
        log("  [%s] %-24s %-36s fallas=%d", fc["status"], fc["field"], fc["check"], fc["failures"])
    LOGGER.info("Puertas de calidad del conjunto:")
    for c in result["dataset_checks"]:
        log = LOGGER.info if c["status"] == "PASS" else LOGGER.error
        log("  [%s] %-30s %s", c["status"], c["check"], c["detail"])
    s = result["summary"]
    LOGGER.info("Registros: %d totales | %d válidos -> %s | %d en cuarentena -> %s",
                s["total_rows"], s["valid_rows"], rel(valid_path), s["invalid_rows"], rel(quarantine_path))

    report = {
        "generated_at": utc_now(),
        "input": {"path": rel(raw_path), "sha256": sha256_file(raw_path)},
        "contract": {"name": contract["contract_name"], "version": contract["version"]},
        "thresholds": settings,
        **result,
        "outputs": {"validated": rel(valid_path), "quarantine": rel(quarantine_path)},
    }
    report_path = write_json(path_from_config(config, "validation_report"), report)
    LOGGER.info("Reporte de validación: %s", rel(report_path))

    if not result["gate_passed"]:
        failed = [c["check"] for c in result["dataset_checks"] if c["status"] == "FAIL"]
        raise QualityGateError(f"Puerta de calidad de datos NO superada: {failed}. "
                               "El pipeline se detiene para no entrenar con datos defectuosos.")
    return {"validos": s["valid_rows"], "cuarentena": s["invalid_rows"],
            "proporcion_invalidos": f"{s['invalid_ratio']:.2%}"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default=None, help="ruta de pipeline_config.json")
    parser.add_argument("--contract", action="store_true",
                        help="solo verificar los ejemplos válidos/inválidos del contrato")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    setup_logging(path_from_config(config, "log_file"))
    try:
        (run_contract_check if args.contract else run)(config)
    except QualityGateError as exc:
        LOGGER.error(str(exc))
        return 1
    except PipelineError as exc:
        LOGGER.error(str(exc))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
