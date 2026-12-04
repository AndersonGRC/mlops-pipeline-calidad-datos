"""Experimento "romper el pipeline": los 7 casos de sabotaje de la clase de la Semana 4.

Cada caso daña a propósito una copia aislada de los datos de Iris
(``config/experimento_romper_datos.json``: rutas bajo data/experimento/,
reports/experimento/ y sin MLflow) y ejecuta el pipeline real con
``run_pipeline.py``. Se registra en qué etapa se detuvo y se compara con la
etapa esperada. Los datos y artefactos principales no se tocan.

Uso:
    python -m src.romper_datos              # los 7 casos + el caso 0 (datos originales)
    python -m src.romper_datos --caso 1     # un solo caso
    make experimento                        # equivalente al primer comando
    make romper CASO=3                      # equivalente al segundo

Código de salida: 0 si cada caso se detuvo en la etapa esperada; 1 si no.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from src.utils import PROJECT_ROOT, load_config, path_from_config

CONFIG = "config/experimento_romper_datos.json"
SEED = 42
Rows = list[dict[str, str]]


def _read(path: Path) -> tuple[list[str], Rows]:
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames or []), list(reader)


def _write(path: Path, header: list[str], rows: Rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------- #
# Sabotajes sobre el CSV crudo (data/experimento/raw/iris.csv)
# --------------------------------------------------------------------------- #
def palabra_en_vez_de_numero(rows: Rows) -> Rows:
    rows[1]["sepal_length"] = "cinco"
    return rows


def celda_vacia(rows: Rows) -> Rows:
    rows[6]["petal_width"] = ""
    return rows


def milimetros_en_vez_de_cm(rows: Rows) -> Rows:
    for col in ("sepal_length", "sepal_width", "petal_length", "petal_width"):
        rows[8][col] = f"{float(rows[8][col]) * 10:.1f}"
    return rows


def especie_inexistente(rows: Rows) -> Rows:
    rows[20]["species"] = "3"
    return rows


def falta_una_especie(rows: Rows) -> Rows:
    return [r for r in rows if r["species"] != "2"]  # se pierden las 50 virginica


def etiquetas_mal_asignadas(rows: Rows) -> Rows:
    rng = random.Random(SEED)
    for i in rng.sample(range(len(rows)), k=int(0.4 * len(rows))):
        rows[i]["species"] = str((int(rows[i]["species"]) + rng.randint(1, 2)) % 3)
    return rows


@dataclass(frozen=True)
class Caso:
    numero: int
    descripcion: str
    esperado: str            # etapa donde el pipeline debe detenerse ("ninguna" = termina bien)
    sabotaje: Callable[[Rows], Rows] | None = None
    fuga: bool = False       # caso 7: se daña train.csv después de la partición


CASOS = (
    Caso(0, "Datos originales de Iris, sin daño", "ninguna"),
    Caso(1, "Alguien escribió la palabra 'cinco' en lugar de un número", "validate", palabra_en_vez_de_numero),
    Caso(2, "Un sensor falló y dejó una celda vacía en petal_width", "validate", celda_vacia),
    Caso(3, "Un registro se digitó en milímetros y no en centímetros", "validate", milimetros_en_vez_de_cm),
    Caso(4, "Aparece una especie con código 3, que no existe", "validate", especie_inexistente),
    Caso(5, "La extracción olvidó traer todas las flores virginica", "validate", falta_una_especie),
    Caso(6, "El 40 % de las etiquetas quedó mal asignado", "evaluate", etiquetas_mal_asignadas),
    Caso(7, "Las 30 flores de prueba también se copiaron en entrenamiento", "train", fuga=True),
)


def _pipeline(*args: str) -> int:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run([sys.executable, "run_pipeline.py", "--config", CONFIG, *args],
                          cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
    return proc.returncode


def ejecutar(caso: Caso) -> dict[str, object]:
    config = load_config(CONFIG)
    summary_path = path_from_config(config, "pipeline_summary")

    if caso.fuga:
        _pipeline("--until", "prepare")  # datos limpios y partición correcta
        train_path = path_from_config(config, "train_data")
        header, train = _read(train_path)
        _, test = _read(path_from_config(config, "test_data"))
        _write(train_path, header, train + test)
        code = _pipeline("--stages", "train,evaluate,predict")
    else:
        _pipeline("--stages", "data")  # copia limpia de Iris
        raw_path = path_from_config(config, "raw_data")
        if caso.sabotaje:
            header, rows = _read(raw_path)
            _write(raw_path, header, caso.sabotaje(rows))
        code = _pipeline("--stages", "contract,validate,prepare,train,evaluate,predict")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    fallida = next((s for s in summary["stages"] if s["status"] != "OK"), None)
    obtenido = fallida["stage"] if fallida else "ninguna"
    motivo = (fallida or {}).get("detail", {}).get("error", "pipeline EXITOSO")
    return {"caso": caso.numero, "descripcion": caso.descripcion, "esperado": caso.esperado,
            "obtenido": obtenido, "codigo_salida": code, "motivo": motivo,
            "resultado": "OK" if obtenido == caso.esperado else "NO COINCIDE"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Romper el pipeline a propósito (7 casos de la clase)")
    parser.add_argument("--caso", type=int, choices=[c.numero for c in CASOS],
                        help="ejecuta un solo caso (por defecto, todos)")
    args = parser.parse_args(argv)
    os.chdir(PROJECT_ROOT)
    casos = [c for c in CASOS if args.caso is None or c.numero == args.caso]

    resultados = []
    print(f"{'caso':<5}{'se espera detener en':<22}{'se detuvo en':<14}{'salida':<8}resultado")
    for caso in casos:
        r = ejecutar(caso)
        resultados.append(r)
        print(f"{r['caso']:<5}{r['esperado']:<22}{r['obtenido']:<14}{r['codigo_salida']:<8}{r['resultado']}"
              f"  | {r['descripcion']}")
        print(f"     motivo: {str(r['motivo'])[:150]}")

    out = PROJECT_ROOT / "reports" / "experimento" / "romper_datos.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Detalle: {out.relative_to(PROJECT_ROOT).as_posix()} | log: logs/experimento_romper_datos.log")
    return 0 if all(r["resultado"] == "OK" for r in resultados) else 1


if __name__ == "__main__":
    sys.exit(main())
