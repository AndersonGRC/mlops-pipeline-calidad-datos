"""Utilidades compartidas del pipeline.

Solo usa la biblioteca estándar, así que las etapas de ingesta y validación
corren sin dependencias externas.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Privacidad: ninguna dependencia (p. ej. MLflow 3) envía telemetría de uso a terceros.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "pipeline_config.json"

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-22s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class PipelineError(RuntimeError):
    """Error controlado de una etapa: entradas faltantes, contrato inválido, etc."""


class QualityGateError(PipelineError):
    """Una puerta de calidad (de datos o del modelo) no se cumplió."""


def resolve_path(path: str | Path) -> Path:
    """Resuelve rutas relativas contra la raíz del proyecto, no contra el cwd."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    config_path = resolve_path(path) if path else DEFAULT_CONFIG
    if not config_path.exists():
        raise PipelineError(f"No existe el archivo de configuración: {config_path}")
    with config_path.open(encoding="utf-8") as fh:
        config = json.load(fh)
    config["_config_path"] = str(config_path)
    return config


def path_from_config(config: dict[str, Any], key: str) -> Path:
    try:
        return resolve_path(config["paths"][key])
    except KeyError as exc:
        raise PipelineError(f"La configuración no define paths.{key}") from exc


def require_inputs(*paths: Path, hint: str = "") -> None:
    """Falla con un mensaje claro si falta un insumo de la etapa."""
    missing = [str(p.relative_to(PROJECT_ROOT)) if p.is_relative_to(PROJECT_ROOT) else str(p)
               for p in paths if not p.exists()]
    if missing:
        extra = f" {hint}" if hint else ""
        raise PipelineError(f"Faltan insumos: {', '.join(missing)}.{extra}")


def ensure_parent(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Any) -> Path:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)
        fh.write("\n")
    return path


def read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path: Path) -> str:
    """Ruta relativa a la raíz del proyecto (para logs y reportes portables)."""
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def setup_logging(log_file: Path | None = None, level: int = logging.INFO) -> None:
    """Configura el logging en consola y en archivo. Es idempotente."""
    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        root.removeHandler(handler)
    formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)

    try:  # La consola de Windows (cp1252) no siempre soporta UTF-8.
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    root.addHandler(console)

    if log_file is not None:
        ensure_parent(log_file)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    # Silenciar bibliotecas ruidosas sin ocultar sus advertencias importantes.
    for noisy in ("mlflow", "alembic", "urllib3", "git", "sqlalchemy"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
