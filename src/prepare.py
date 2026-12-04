"""Carga de Iris y partición estratificada train/test (80/20).

Este archivo cumple dos etapas del pipeline:

* ``ingest`` (etapa 'data'): carga el dataset Iris oficial con
  ``sklearn.datasets.load_iris()``. Los datos NO se inventan: es la copia del
  conjunto de Fisher (1936) del UCI Machine Learning Repository que trae
  scikit-learn, el mismo que usan las Semanas 1 y 2 del portal MLOps Santoto.
  Se guarda en ``data/raw/iris.csv`` con los nombres del Contrato de Datos y
  un ``id_muestra`` (IRIS-001 ... IRIS-150 = fila del dataset original) que
  solo sirve para trazabilidad y para detectar fuga de datos.
* ``run`` (etapa 'prepare'): toma las flores que ya pasaron la validación y
  genera ``train.csv`` y ``test.csv`` con partición 80/20 estratificada y
  semilla 42.

Entre las dos etapas corre ``src/validate_data.py``: los datos se revisan
contra el contrato antes de partirlos y entrenar (fallar rápido).
"""
from __future__ import annotations

import csv
import logging
import sys
from collections import Counter
from importlib.metadata import version
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.validate_data import load_contract, primary_key
from src.utils import (QualityGateError, ensure_parent, load_config, path_from_config, rel,
                       require_inputs, setup_logging, sha256_file)

LOGGER = logging.getLogger("pipeline.prepare")
LOGGER_INGEST = logging.getLogger("pipeline.ingest")

# Nombres de sklearn -> nombres del Contrato de Datos (sin espacios ni unidades).
COLUMN_MAP = {
    "sepal length (cm)": "sepal_length",
    "sepal width (cm)": "sepal_width",
    "petal length (cm)": "petal_length",
    "petal width (cm)": "petal_width",
}


def load_iris_rows() -> list[dict[str, Any]]:
    """Devuelve las 150 flores de Iris como diccionarios con los nombres del contrato."""
    from sklearn.datasets import load_iris

    iris = load_iris()
    names = [COLUMN_MAP[n] for n in iris.feature_names]
    rows = []
    for i, (features, target) in enumerate(zip(iris.data, iris.target), start=1):
        row = {"id_muestra": f"IRIS-{i:03d}"}
        row.update({name: round(float(v), 1) for name, v in zip(names, features)})
        row["species"] = int(target)
        rows.append(row)
    return rows


def write_rows(path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    ensure_parent(path)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def ingest(config: dict[str, Any]) -> dict[str, Any]:
    """Etapa 'data': carga Iris con load_iris() y lo guarda en data/raw/iris.csv."""
    contract = load_contract(path_from_config(config, "contract"))
    target = contract["training_data"]["target"]["name"]
    columns = [f["name"] for f in contract["fields"]] + [target]
    rows = load_iris_rows()
    raw_path = path_from_config(config, "raw_data")
    write_rows(raw_path, rows, columns)

    labels = contract["training_data"]["target"]["labels"]
    counts = Counter(r[target] for r in rows)
    LOGGER_INGEST.info("Fuente: sklearn.datasets.load_iris() (Iris de Fisher, UCI) | scikit-learn %s",
                version("scikit-learn"))
    LOGGER_INGEST.info("  %d filas x %d columnas -> %s", len(rows), len(columns), rel(raw_path))
    LOGGER_INGEST.info("  Clases: %s", ", ".join(f"{k}={labels[str(k)]}:{v}" for k, v in sorted(counts.items())))
    LOGGER_INGEST.info("  SHA-256 del CSV crudo: %s", sha256_file(raw_path))
    return {"filas": len(rows), "fuente": "sklearn.datasets.load_iris"}


def check_no_leakage(train_df: pd.DataFrame, test_df: pd.DataFrame, pk: str) -> None:
    """Falla si alguna flor de prueba también está en entrenamiento (fuga de datos).

    Con fuga, el modelo "recuerda" las flores de prueba y la exactitud sube a
    100 % sin haber aprendido nada; ninguna regla del contrato lo detecta porque
    cada registro es válido por sí solo.
    """
    shared = sorted(set(train_df[pk]) & set(test_df[pk]))
    if shared:
        raise QualityGateError(
            f"Fuga de datos: {len(shared)} flores de test también están en train "
            f"(p. ej. {shared[:5]}). No se entrena para no reportar métricas infladas.")


def _distribution(df: pd.DataFrame, target: str) -> str:
    counts = df[target].value_counts().sort_index()
    return ", ".join(f"{k}:{v}" for k, v in counts.items())


def run(config: dict[str, Any]) -> dict[str, Any]:
    contract = load_contract(path_from_config(config, "contract"))
    validated = path_from_config(config, "validated_data")
    require_inputs(validated, hint="Ejecute primero: make validate")

    target = contract["training_data"]["target"]["name"]
    df = pd.read_csv(validated, dtype={primary_key(contract): str})
    split = config["split"]
    train_df, test_df = train_test_split(
        df,
        test_size=split["test_size"],
        random_state=config["project"]["random_seed"],
        stratify=df[target] if split.get("stratify", True) else None,
    )
    train_path = ensure_parent(path_from_config(config, "train_data"))
    test_path = ensure_parent(path_from_config(config, "test_data"))
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    LOGGER.info("Partición estratificada %.0f/%.0f (semilla %d)",
                100 * (1 - split["test_size"]), 100 * split["test_size"], config["project"]["random_seed"])
    check_no_leakage(train_df, test_df, primary_key(contract))
    LOGGER.info("  train: %d filas, flores por especie {%s} -> %s",
                len(train_df), _distribution(train_df, target), rel(train_path))
    LOGGER.info("  test : %d filas, flores por especie {%s} -> %s",
                len(test_df), _distribution(test_df, target), rel(test_path))
    LOGGER.info("  [PASS] sin fuga de datos: ningún id_muestra está en train y test a la vez")
    return {"train": len(train_df), "test": len(test_df)}


if __name__ == "__main__":
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    setup_logging(path_from_config(cfg, "log_file"))
    ingest(cfg)
    run(cfg)
