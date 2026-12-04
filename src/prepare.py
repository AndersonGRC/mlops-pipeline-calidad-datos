"""Etapa 'prepare': partición estratificada de los datos ya validados."""
from __future__ import annotations

import logging
import sys
from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_validation import load_contract, primary_key
from src.utils import (ensure_parent, load_config, path_from_config, rel, require_inputs,
                       setup_logging)

LOGGER = logging.getLogger("pipeline.prepare")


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
    LOGGER.info("  train: %d filas, tasa de conversión %.1f%% -> %s",
                len(train_df), 100 * train_df[target].mean(), rel(train_path))
    LOGGER.info("  test : %d filas, tasa de conversión %.1f%% -> %s",
                len(test_df), 100 * test_df[target].mean(), rel(test_path))
    return {"train": len(train_df), "test": len(test_df)}


if __name__ == "__main__":
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    setup_logging(path_from_config(cfg, "log_file"))
    run(cfg)
