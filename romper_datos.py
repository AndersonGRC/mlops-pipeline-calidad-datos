"""Romper el pipeline a propósito: los 7 casos que vimos en clase.

Para cada caso hago esto:
    1. corro la etapa prepare para tener datos limpios,
    2. daño train.csv (y test.csv cuando el caso lo necesita),
    3. corro el resto del pipeline sin volver a preparar (validate -> train -> test)
    4. miro en qué etapa se detuvo y lo comparo con lo que esperaba.

Todo se hace en una copia aparte (carpeta experimento/, sin MLflow), así que
los datos y el modelo "buenos" no se tocan.

Uso:
    python romper_datos.py            # los 7 casos + el caso 0 con los datos originales
    python romper_datos.py --caso 3   # un solo caso
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXP_CONFIG = ROOT / "experimento" / "config.json"

CASOS = {
    0: ("Datos originales, sin daño", "ninguna"),
    1: ("Alguien escribió la palabra 'cinco' en lugar de un número", "validate"),
    2: ("Un sensor falló y dejó una celda vacía en petal_width", "validate"),
    3: ("Un registro se digitó en milímetros y no en centímetros", "validate"),
    4: ("Aparece una especie con código 3, que no existe", "validate"),
    5: ("La extracción olvidó traer todas las flores virginica", "validate"),
    6: ("El 40 % de las etiquetas quedó mal asignado", "test"),
    7: ("Las 30 flores de prueba también se copiaron en entrenamiento", "validate"),
}


def crear_config_experimento() -> dict:
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    for key, value in config["paths"].items():
        if key != "contract":
            config["paths"][key] = "experimento/" + value
    config["mlflow"]["enabled"] = False
    EXP_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    EXP_CONFIG.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


def leer(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames), list(reader)


def escribir(path: Path, header: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


def danar(caso: int, train: list[dict], test: list[dict]) -> tuple[list[dict], list[dict]]:
    """Aplica el daño del caso. Las filas se cuentan como en el CSV (la 1 es el encabezado)."""
    if caso == 1:
        train[0]["sepal_length"] = "cinco"                       # línea 2
    elif caso == 2:
        train[5]["petal_width"] = ""                             # línea 7
    elif caso == 3:
        for col in ("sepal_length", "sepal_width", "petal_length", "petal_width"):
            train[7][col] = f"{float(train[7][col]) * 10:.1f}"  # línea 9
    elif caso == 4:
        train[10]["species"] = "3"                               # línea 12
    elif caso == 5:
        train = [r for r in train if r["species"] != "2"]
        test = [r for r in test if r["species"] != "2"]
    elif caso == 6:
        rng = random.Random(42)
        for rows in (train, test):
            for i in rng.sample(range(len(rows)), k=int(0.4 * len(rows))):
                rows[i]["species"] = str((int(rows[i]["species"]) + rng.randint(1, 2)) % 3)
    elif caso == 7:
        train = train + test
    return train, test


def pipeline(*args: str) -> int:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([sys.executable, "run_pipeline.py", "--config", str(EXP_CONFIG), *args],
                          cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8").returncode


def probar(caso: int, config: dict) -> dict:
    paths = {k: ROOT / v for k, v in config["paths"].items()}
    pipeline("--stages", "prepare")
    header, train = leer(paths["train_data"])
    _, test = leer(paths["test_data"])
    train, test = danar(caso, train, test)
    escribir(paths["train_data"], header, train)
    escribir(paths["test_data"], header, test)
    codigo = pipeline("--stages", "validate,train,test")

    resumen = json.loads(paths["pipeline_summary"].read_text(encoding="utf-8"))
    fallo = next((s for s in resumen["stages"] if s["status"] != "OK"), None)
    descripcion, esperada = CASOS[caso]
    obtenida = fallo["stage"] if fallo else "ninguna"
    return {"caso": caso, "descripcion": descripcion, "se_esperaba": esperada, "se_detuvo_en": obtenida,
            "codigo_salida": codigo, "coincide": obtenida == esperada}


def main() -> int:
    parser = argparse.ArgumentParser(description="Romper el pipeline a propósito (7 casos de la clase)")
    parser.add_argument("--caso", type=int, choices=sorted(CASOS))
    args = parser.parse_args()
    config = crear_config_experimento()
    casos = [args.caso] if args.caso is not None else sorted(CASOS)

    print(f"{'caso':<6}{'esperaba que se detuviera en':<30}{'se detuvo en':<14}resultado")
    resultados = []
    for caso in casos:
        r = probar(caso, config)
        resultados.append(r)
        print(f"{caso:<6}{r['se_esperaba']:<30}{r['se_detuvo_en']:<14}"
              f"{'OK' if r['coincide'] else 'NO COINCIDE'}  | {r['descripcion']}")
    salida = ROOT / "experimento" / "resultado_romper_datos.json"
    salida.write_text(json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")
    print("El detalle de cada caso queda en experimento/logs/pipeline.log")
    return 0 if all(r["coincide"] for r in resultados) else 1


if __name__ == "__main__":
    sys.exit(main())
