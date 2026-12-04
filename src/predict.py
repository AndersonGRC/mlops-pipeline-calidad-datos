"""Inferencia protegida por el Contrato de Datos.

Toda solicitud se valida contra ``contracts/data_contract.json`` antes de
llegar al modelo. Si no cumple, se rechaza completa y se devuelven los
errores; equivale a un HTTP 422 en la futura API REST.

Uso:
    python -m src.predict --example VAL-01        # ejemplo del contrato
    python -m src.predict --example INV-02        # ejemplo inválido: se rechaza
    python -m src.predict --input solicitud.json  # archivo propio (objeto, lista o {"records": [...]})

Código de salida: 0 si la solicitud se acepta, 2 si se rechaza.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any

from src.data_validation import load_contract, validate_payload
from src.utils import (PROJECT_ROOT, PipelineError, QualityGateError, load_config, path_from_config,
                       read_json, rel, require_inputs, resolve_path, setup_logging, utc_now, write_json)

LOGGER = logging.getLogger("pipeline.predict")


def predict(payload: Any, contract: dict[str, Any], model, threshold: float) -> dict[str, Any]:
    """Valida la entrada y, si cumple el contrato, devuelve las predicciones."""
    valid, errors = validate_payload(payload, contract)
    if errors:
        return {"status": "rejected", "http_status": 422, "version_contrato": contract["version"],
                "errores": errors}

    from src.features import to_model_frame  # import diferido: la validación no requiere pandas

    proba = model.predict_proba(to_model_frame(valid, contract))[:, 1]
    predictions = []
    for record, p in zip(valid, proba):
        label = int(p >= threshold)
        predictions.append({
            "id_oportunidad": record["id_oportunidad"],
            "probabilidad_conversion": round(float(p), 4),
            "prediccion": label,
            "etiqueta": "convierte" if label else "no_convierte",
            "umbral_decision": threshold,
            "version_contrato": contract["version"],
        })
    return {"status": "accepted", "http_status": 200, "version_contrato": contract["version"],
            "predicciones": predictions}


def _load_model(config: dict[str, Any]):
    import joblib

    model_path = path_from_config(config, "model")
    require_inputs(model_path, hint="Ejecute primero: make train")
    return joblib.load(model_path)


def _example(contract: dict[str, Any], example_id: str) -> dict[str, Any]:
    for kind in ("valid", "invalid"):
        for ex in contract["examples"][kind]:
            if ex["id"] == example_id:
                return ex["payload"]
    ids = [e["id"] for k in ("valid", "invalid") for e in contract["examples"][k]]
    raise PipelineError(f"Ejemplo '{example_id}' no existe. Disponibles: {ids}")


def run(config: dict[str, Any]) -> dict[str, Any]:
    """Etapa 'predict': prueba de humo de la inferencia con los ejemplos del contrato."""
    contract = load_contract(path_from_config(config, "contract"))
    model = _load_model(config)
    threshold = config["model"]["decision_threshold"]
    cases, failures = [], []

    for kind, expected in (("valid", "accepted"), ("invalid", "rejected")):
        for ex in contract["examples"][kind]:
            response = predict(ex["payload"], contract, model, threshold)
            ok = response["status"] == expected
            cases.append({"example": ex["id"], "expected": expected, "obtained": response["status"],
                          "status": "PASS" if ok else "FAIL", "response": response})
            if response["status"] == "accepted":
                p = response["predicciones"][0]
                detail = f"P(conversión)={p['probabilidad_conversion']:.3f} -> {p['etiqueta']}"
            else:
                detail = f"{len(response['errores'])} errores -> HTTP 422"
            (LOGGER.info if ok else LOGGER.error)("  [%s] %-6s esperado=%-8s obtenido=%-8s %s",
                                                  "PASS" if ok else "FAIL", ex["id"], expected,
                                                  response["status"], detail)
            if not ok:
                failures.append(ex["id"])

    batch = {"records": [ex["payload"] for ex in contract["examples"]["valid"]]}
    batch_response = predict(batch, contract, model, threshold)
    LOGGER.info("  Lote de %d registros válidos -> %s", len(batch["records"]), batch_response["status"])

    report_path = write_json(path_from_config(config, "prediction_report"), {
        "generated_at": utc_now(), "contract_version": contract["version"],
        "cases": cases, "batch_example": {"request": batch, "response": batch_response},
    })
    LOGGER.info("Reporte de inferencia: %s", rel(report_path))
    if failures or batch_response["status"] != "accepted":
        raise QualityGateError(f"La inferencia no respeta el contrato en: {failures or ['lote']}")
    return {"casos": len(cases), "aceptados": sum(c["obtained"] == "accepted" for c in cases)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inferencia validada por el Contrato de Datos")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", help="archivo JSON con la solicitud")
    group.add_argument("--example", help="ID de un ejemplo del contrato (p. ej. VAL-01, INV-03)")
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)

    os.chdir(PROJECT_ROOT)
    config = load_config(args.config)
    setup_logging(None, level=logging.WARNING)
    contract = load_contract(path_from_config(config, "contract"))
    payload = (_example(contract, args.example) if args.example
               else read_json(resolve_path(args.input)))
    response = predict(payload, contract, _load_model(config), config["model"]["decision_threshold"])
    print(json.dumps(response, ensure_ascii=False, indent=2, default=str))
    return 0 if response["status"] == "accepted" else 2


if __name__ == "__main__":
    sys.exit(main())
