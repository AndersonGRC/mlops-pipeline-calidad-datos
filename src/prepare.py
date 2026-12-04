"""Etapa 1: preparar los datos.

Cargo el dataset Iris directamente de scikit-learn con load_iris(), así que no
hay que descargar ni inventar nada. Lo guardo en data/raw/iris.csv y lo parto
en entrenamiento (80 %) y prueba (20 %), de forma estratificada para que las
tres especies queden en la misma proporción en los dos archivos.

Le agrego la columna id_muestra (IRIS-001 a IRIS-150, el número de fila del
dataset original). No la usa el modelo; me sirve para saber exactamente qué
flor falla en la validación y para revisar que ninguna flor quede a la vez en
train y en test.
"""
from __future__ import annotations

import logging
import sys
from typing import Any

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from src.utils import ensure_parent, load_config, path_from_config, rel, setup_logging, sha256_file

LOGGER = logging.getLogger("pipeline.prepare")

# Nombres de scikit-learn -> nombres que usa el contrato (sin espacios ni unidades)
COLUMNAS = {
    "sepal length (cm)": "sepal_length",
    "sepal width (cm)": "sepal_width",
    "petal length (cm)": "petal_length",
    "petal width (cm)": "petal_width",
}


def cargar_iris() -> pd.DataFrame:
    iris = load_iris(as_frame=True)
    df = iris.data.rename(columns=COLUMNAS).round(1)
    df.insert(0, "id_muestra", [f"IRIS-{i:03d}" for i in range(1, len(df) + 1)])
    df["species"] = iris.target.astype(int)
    return df


def run(config: dict[str, Any]) -> dict[str, Any]:
    df = cargar_iris()
    raw_path = ensure_parent(path_from_config(config, "raw_data"))
    df.to_csv(raw_path, index=False)
    LOGGER.info("Iris cargado con sklearn.datasets.load_iris(): %d flores, %d por especie -> %s",
                len(df), df["species"].value_counts().iloc[0], rel(raw_path))
    LOGGER.info("  huella SHA-256 del CSV: %s", sha256_file(raw_path))

    seed = config["project"]["random_seed"]
    train, test = train_test_split(df, test_size=config["split"]["test_size"],
                                   random_state=seed, stratify=df["species"])
    train_path = ensure_parent(path_from_config(config, "train_data"))
    test_path = ensure_parent(path_from_config(config, "test_data"))
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    LOGGER.info("Partición 80/20 estratificada (semilla %d):", seed)
    LOGGER.info("  train: %d flores -> %s", len(train), rel(train_path))
    LOGGER.info("  test : %d flores -> %s", len(test), rel(test_path))
    return {"train": len(train), "test": len(test)}


if __name__ == "__main__":
    cfg = load_config()
    setup_logging(path_from_config(cfg, "log_file"))
    run(cfg)
