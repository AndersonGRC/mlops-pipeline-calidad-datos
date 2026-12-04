#!/usr/bin/env python
"""Orquestador del pipeline: corre todo con un solo comando.

    python run_pipeline.py

Etapas, en este orden:
    1. prepare   carga Iris y genera train.csv y test.csv (80/20)   -> src/prepare.py
    2. validate  revisa los datos contra data_contract.json          -> src/validate_data.py
    3. train     entrena el Random Forest y lo registra en MLflow    -> src/train.py
    4. test      pruebas automatizadas con pytest                    -> tests/

Si una etapa falla, el pipeline se detiene ahí (no tiene sentido entrenar con
datos malos), el log explica el motivo y el programa termina con código 1.

Otras opciones:
    python run_pipeline.py --stages validate,train   # solo algunas etapas
    python run_pipeline.py --clean                   # borra lo generado
"""
from __future__ import annotations

import argparse
import importlib
import logging
import os
import shutil
import subprocess
import sys
import time
from typing import Any

from src.utils import (PROJECT_ROOT, PipelineError, QualityGateError, load_config,
                       path_from_config, setup_logging, utc_now, write_json)

LOGGER = logging.getLogger("pipeline")


def run_tests(config: dict[str, Any]) -> dict[str, Any]:
    """Etapa 4: corre pytest y copia su salida en el log."""
    env = {**os.environ, "PIPELINE_CONFIG": config["_config_path"], "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                          cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
    for line in (proc.stdout + proc.stderr).strip().splitlines():
        LOGGER.info("  pytest | %s", line)
    if proc.returncode != 0:
        raise QualityGateError("Las pruebas automatizadas fallaron: el modelo no se aprueba.")
    return {"pytest": proc.stdout.strip().splitlines()[-1]}


STAGES = {
    "prepare": ("src.prepare", "Carga Iris y genera train.csv y test.csv (80/20 estratificado)"),
    "validate": ("src.validate_data", "Revisa los datos contra el contrato"),
    "train": ("src.train", "Entrena Random Forest y registra el run en MLflow"),
    "test": (None, "Verifica archivos, modelo y accuracy mínima (pytest)"),
}


def run_pipeline(config: dict[str, Any], stages: list[str]) -> bool:
    LOGGER.info("=" * 70)
    LOGGER.info("PIPELINE IRIS | etapas: %s", " -> ".join(stages))
    LOGGER.info("=" * 70)
    results, start = [], time.perf_counter()
    for i, name in enumerate(stages, start=1):
        module, description = STAGES[name]
        LOGGER.info("ETAPA %d/%d - %s: %s", i, len(stages), name.upper(), description)
        t0, status, detail = time.perf_counter(), "OK", {}
        try:
            func = run_tests if module is None else importlib.import_module(module).run
            detail = func(config) or {}
        except QualityGateError as exc:
            status, detail = "FALLÓ", {"error": str(exc)}
            LOGGER.error("%s", exc)
        except PipelineError as exc:
            status, detail = "ERROR", {"error": str(exc)}
            LOGGER.error("%s", exc)
        except Exception as exc:  # noqa: BLE001
            status, detail = "ERROR", {"error": repr(exc)}
            LOGGER.exception("Error inesperado en la etapa %s", name)
        seconds = round(time.perf_counter() - t0, 2)
        results.append({"stage": name, "status": status, "seconds": seconds, "detail": detail})
        LOGGER.info("  -> %s %s (%.2f s)", name, status, seconds)
        if status != "OK":
            LOGGER.error("El pipeline se detuvo en la etapa '%s'. Las siguientes no se ejecutan.", name)
            break

    ok = len(results) == len(stages) and all(r["status"] == "OK" for r in results)
    LOGGER.info("-" * 70)
    for r in results:
        LOGGER.info("  %-9s %-6s %6.2f s", r["stage"], r["status"], r["seconds"])
    for name in stages[len(results):]:
        LOGGER.info("  %-9s %-6s", name, "no se ejecutó")
    LOGGER.info("RESULTADO: %s en %.2f s", "EXITOSO" if ok else "FALLIDO", time.perf_counter() - start)
    LOGGER.info("-" * 70)
    write_json(path_from_config(config, "pipeline_summary"),
               {"finished_at": utc_now(), "success": ok, "stages": results})
    return ok


def clean() -> None:
    for name in ("data", "models", "reports", "logs", "mlruns", "mlflow.db", "experimento", ".pytest_cache"):
        path = PROJECT_ROOT / name
        if path.is_dir():
            shutil.rmtree(path)
        elif path.is_file():
            path.unlink()
    for cache in PROJECT_ROOT.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)
    print("Listo: se borraron datos, modelos, reportes, logs y el historial de MLflow.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pipeline de Iris con un solo comando")
    parser.add_argument("--config", default=None, help="archivo de configuración (por defecto config.json)")
    parser.add_argument("--stages", help="etapas separadas por coma, p. ej. validate,train")
    parser.add_argument("--clean", action="store_true", help="borra todo lo generado")
    args = parser.parse_args(argv)

    os.chdir(PROJECT_ROOT)
    if args.clean:
        clean()
        return 0
    stages = [s.strip() for s in args.stages.split(",")] if args.stages else list(STAGES)
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        print(f"Etapas desconocidas: {unknown}. Opciones: {list(STAGES)}", file=sys.stderr)
        return 2
    config = load_config(args.config)
    setup_logging(path_from_config(config, "log_file"))
    return 0 if run_pipeline(config, [s for s in STAGES if s in stages]) else 1


if __name__ == "__main__":
    sys.exit(main())
