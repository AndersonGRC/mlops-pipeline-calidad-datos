"""Preprocesamiento compartido por entrenamiento e inferencia.

Las columnas, su orden y las categorías del one-hot salen del Contrato de
Datos. El preprocesador forma parte del mismo ``sklearn.Pipeline`` que se
serializa en ``models/model.pkl``, así que la inferencia aplica exactamente
las mismas transformaciones que el entrenamiento y no hay training-serving
skew.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from src.validate_data import feature_fields


def split_feature_types(contract: dict[str, Any]) -> tuple[list[dict], list[str], list[str]]:
    categorical, numeric, boolean = [], [], []
    for spec in feature_fields(contract):
        if spec["type"] == "string":
            categorical.append(spec)
        elif spec["type"] == "boolean":
            boolean.append(spec["name"])
        else:
            numeric.append(spec["name"])
    return categorical, numeric, boolean


def build_preprocessor(contract: dict[str, Any]) -> ColumnTransformer:
    categorical, numeric, boolean = split_feature_types(contract)
    encoder = OneHotEncoder(
        categories=[spec["allowed_values"] for spec in categorical],  # dominio fijado por contrato
        handle_unknown="error",  # una categoría fuera de contrato es un error y no se ignora
        sparse_output=False,
    )
    transformers = [("numericas", "passthrough", numeric + boolean)]
    if categorical:  # Iris solo tiene medidas numéricas; el one-hot queda listo por si el contrato crece
        transformers.insert(0, ("categoricas", encoder, [spec["name"] for spec in categorical]))
    return ColumnTransformer(transformers=transformers, verbose_feature_names_out=False)


def to_model_frame(data: pd.DataFrame | list[dict[str, Any]], contract: dict[str, Any]) -> pd.DataFrame:
    """Selecciona y tipa las variables del modelo en el orden del contrato."""
    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    frame = pd.DataFrame(index=df.index)
    for spec in feature_fields(contract):
        name = spec["name"]
        if spec["type"] == "string":
            frame[name] = df[name].astype(str)
        elif spec["type"] == "boolean":
            frame[name] = df[name].astype(bool).astype(float)  # 0.0 / 1.0
        else:
            frame[name] = df[name].astype(float)
    return frame
