#!/usr/bin/env python
"""Orquestador del pipeline: ingesta -> contrato -> validación -> preparación ->
entrenamiento -> evaluación -> inferencia -> pruebas.

Es el equivalente multiplataforma de ``make all``: el Makefile solo delega
aquí, así que el orden, el registro y el manejo de errores viven en un solo
lugar. Si una etapa falla (fail-fast), el pipeline se detiene, queda el motivo
en ``logs/pipeline.log`` y el proceso termina con código 1.

Uso:
    python run_pipeline.py                        # flujo completo (un solo comando)
    python run_pipeline.py --stages validate      # una o varias etapas: a,b,c
    python run_pipeline.py --until train          # desde el inicio hasta 'train'
    python run_pipeline.py --list                 # lista de etapas
    python run_pipeline.py --clean                # borra artefactos generados
"""
from __future__ import annotations

import argparse
import importlib
import logging
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable

from src.utils import (PROJECT_ROOT, PipelineError, QualityGateError, load_config,
                       path_from_config, rel, setup_logging, utc_now, write_json)

LOGGER = logging.getLogger("pipeline.orchestrator")


def run_tests(config: dict[str, Any]) -> dict[str, Any]:
    """Etapa 'test': ejecuta pytest y vuelca su salida en el log."""
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                          cwd=PROJECT_ROOT, capture_output=True, text=True, encoding="utf-8")
    for line in (proc.stdout + proc.stderr).strip().splitlines():
        LOGGER.info("  pytest | %s", line)
    if proc.returncode != 0:
        raise QualityGateError(f"Las pruebas automatizadas fallaron (código {proc.returncode})")
    return {"pytest": proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "ok"}


@dataclass(frozen=True)
class Stage:
    name: str
    target: str | Callable[[dict[str, Any]], dict[str, Any]]
    description: str

    def resolve(self) -> Callable[[dict[str, Any]], dict[str, Any]]:
        if callable(self.target):
            return self.target
        module, func = self.target.split(":")  # import diferido: cada etapa carga sus dependencias
        return getattr(importlib.import_module(module), func)


STAGES: tuple[Stage, ...] = (
    Stage("data", "src.prepare:ingest", "Carga Iris con sklearn.load_iris() (src/prepare.py) -> data/raw/iris.csv"),
    Stage("contract", "src.validate_data:run_contract_check",
          "Verificación del Contrato de Datos con sus ejemplos válidos e inválidos"),
    Stage("validate", "src.validate_data:run",
          "Validación de tipos, nulos, rangos, dominios y reglas + cuarentena + puerta de calidad"),
    Stage("prepare", "src.prepare:run", "Partición 80/20 estratificada -> train.csv y test.csv"),
    Stage("train", "src.train:run", "Entrenamiento + validación cruzada + registro en MLflow"),
    Stage("evaluate", "src.evaluate:run", "Métricas en test + puertas de calidad del modelo"),
    Stage("predict", "src.predict:run", "Inferencia de prueba protegida por el contrato"),
    Stage("test", run_tests, "Pruebas automatizadas (pytest)"),
)
STAGE_NAMES = [s.name for s in STAGES]
GENERATED = ("data", "models", "reports", "logs", ".pytest_cache")
MLFLOW_ARTIFACTS = ("mlruns", "mlartifacts", "mlflow.db")


def select_stages(stages: str | None, until: str | None) -> list[Stage]:
    if stages and until:
        raise PipelineError("Use --stages o --until, no ambos")
    if until:
        if until not in STAGE_NAMES:
            raise PipelineError(f"Etapa desconocida '{until}'. Opciones: {STAGE_NAMES}")
        return list(STAGES[: STAGE_NAMES.index(until) + 1])
    if stages:
        wanted = [s.strip() for s in stages.split(",") if s.strip()]
        unknown = [s for s in wanted if s not in STAGE_NAMES]
        if unknown:
            raise PipelineError(f"Etapas desconocidas {unknown}. Opciones: {STAGE_NAMES}")
        return [s for s in STAGES if s.name in wanted]  # siempre en el orden canónico
    return list(STAGES)


def clean(include_mlflow: bool) -> None:
    targets = GENERATED + (MLFLOW_ARTIFACTS if include_mlflow else ())
    for name in targets:
        path = PROJECT_ROOT / name
        if path.is_dir():
            shutil.rmtree(path)
            print(f"eliminado  {name}/")
        elif path.is_file():
            path.unlink()
            print(f"eliminado  {name}")
    for cache in PROJECT_ROOT.rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)


def run_pipeline(config: dict[str, Any], selected: list[Stage]) -> bool:
    LOGGER.info("=" * 78)
    LOGGER.info("PIPELINE %s | %s", config["project"]["name"], utc_now())
    LOGGER.info("Python %s | %s | semilla=%d | config=%s", platform.python_version(),
                platform.system(), config["project"]["random_seed"], rel(PROJECT_ROOT / config["_config_path"]))
    LOGGER.info("Etapas: %s", " -> ".join(s.name for s in selected))
    LOGGER.info("=" * 78)

    results: list[dict[str, Any]] = []
    t_total = time.perf_counter()
    for i, stage in enumerate(selected, start=1):
        LOGGER.info("==> [%d/%d] %s: %s", i, len(selected), stage.name.upper(), stage.description)
        t0 = time.perf_counter()
        status, detail = "OK", {}
        try:
            detail = stage.resolve()(config) or {}
        except QualityGateError as exc:
            status, detail = "FAIL", {"error": str(exc)}
            LOGGER.error("Puerta de calidad no superada en '%s': %s", stage.name, exc)
        except PipelineError as exc:
            status, detail = "ERROR", {"error": str(exc)}
            LOGGER.error("Error en '%s': %s", stage.name, exc)
        except Exception as exc:  # noqa: BLE001 - se registra con traza completa
            status, detail = "ERROR", {"error": repr(exc)}
            LOGGER.exception("Error inesperado en '%s'", stage.name)
        elapsed = time.perf_counter() - t0
        results.append({"stage": stage.name, "status": status, "seconds": round(elapsed, 2), "detail": detail})
        LOGGER.info("<== %s %s (%.2f s) %s", stage.name, status, elapsed,
                    detail if status == "OK" else "")
        if status != "OK":
            LOGGER.error("Pipeline detenido (fail-fast). Revise %s y los reportes JSON.",
                         config["paths"]["log_file"])
            break

    ok = len(results) == len(selected) and all(r["status"] == "OK" for r in results)
    total = time.perf_counter() - t_total
    LOGGER.info("-" * 78)
    LOGGER.info("RESUMEN %-10s %-6s %8s", "etapa", "estado", "tiempo")
    for r in results:
        LOGGER.info("        %-10s %-6s %7.2fs", r["stage"], r["status"], r["seconds"])
    for stage in selected[len(results):]:
        LOGGER.info("        %-10s %-6s %8s", stage.name, "SKIP", "-")
    LOGGER.info("RESULTADO: %s en %.2f s", "EXITOSO" if ok else "FALLIDO", total)
    LOGGER.info("-" * 78)

    write_json(path_from_config(config, "pipeline_summary"), {
        "finished_at": utc_now(), "success": ok, "total_seconds": round(total, 2),
        "stages": results,
        "skipped": [s.name for s in selected[len(results):]],
    })
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Orquestador del pipeline MLOps (equivalente a `make all`).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Etapas: " + ", ".join(STAGE_NAMES),
    )
    parser.add_argument("--config", default="config/pipeline_config.json")
    parser.add_argument("--stages", help="etapas separadas por coma (p. ej. validate,train)")
    parser.add_argument("--until", help="ejecuta desde el inicio hasta esta etapa (inclusive)")
    parser.add_argument("--list", action="store_true", help="lista las etapas y termina")
    parser.add_argument("--clean", action="store_true", help="borra los artefactos generados")
    parser.add_argument("--include-mlflow", action="store_true",
                        help="con --clean, también borra mlruns/ y mlflow.db")
    args = parser.parse_args(argv)

    os.chdir(PROJECT_ROOT)  # rutas relativas (incluida sqlite:///mlflow.db) contra la raíz
    if args.list:
        for i, s in enumerate(STAGES, start=1):
            print(f"{i}. {s.name:<9} {s.description}")
        return 0
    if args.clean:
        clean(args.include_mlflow)
        return 0

    try:
        config = load_config(args.config)
        selected = select_stages(args.stages, args.until)
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    setup_logging(path_from_config(config, "log_file"))
    return 0 if run_pipeline(config, selected) else 1


if __name__ == "__main__":
    sys.exit(main())
