"""Etapa 'data': ingesta del conjunto de datos crudo.

Genera de forma determinista (semilla fija) un extracto sintético de
oportunidades del CRM de CyberShop. Se usan datos sintéticos por la Ley 1581
de 2012 (Habeas Data) y por el principio de minimización: el repositorio no
contiene datos personales reales. En producción, esta etapa se reemplaza por
una consulta SQL a la base PostgreSQL del cliente que conserve el mismo
esquema del contrato.

A propósito, se inyecta un porcentaje de anomalías (nulos, tipos erróneos,
valores fuera de rango, categorías inválidas, IDs mal formados, violaciones
de reglas de negocio y duplicados). Sus líneas quedan registradas en
``data/raw/anomalias_inyectadas.json`` para medir qué porcentaje detecta el
validador.

Solo usa la biblioteca estándar.
"""
from __future__ import annotations

import csv
import logging
import math
import random
import sys
from typing import Any

from src.utils import ensure_parent, load_config, path_from_config, rel, setup_logging, utc_now, write_json

LOGGER = logging.getLogger("pipeline.data")

COLUMNS = [
    "id_oportunidad", "canal_origen", "tipo_cliente", "valor_estimado_cop",
    "dias_sin_movimiento", "numero_interacciones", "numero_cotizaciones",
    "descuento_ofrecido_pct", "tiempo_respuesta_horas", "es_cliente_recurrente",
    "convirtio",
]
CANALES = {"chat_web": 0.0, "whatsapp": 0.25, "tienda_fisica": 0.55, "referido": 0.9, "redes_sociales": -0.45}
CANAL_PESOS = [0.28, 0.30, 0.14, 0.10, 0.18]
TIPOS = {"persona_natural": (13.3, 0.7), "pyme": (15.1, 0.8), "empresa": (16.8, 0.9)}  # lognormal(mu, sigma)
TIPO_PESOS = [0.50, 0.35, 0.15]

# Cada anomalía invalida el registro con certeza; el validador debe detectarlas todas.
ANOMALIES = [
    ("nulo_valor", lambda r, g: r.update(valor_estimado_cop="")),
    ("nulo_token_NA", lambda r, g: r.update(tipo_cliente="NA")),
    ("tipo_texto_en_entero", lambda r, g: r.update(dias_sin_movimiento="quince")),
    ("tipo_decimal_en_entero", lambda r, g: r.update(numero_interacciones="7.5")),
    ("tipo_booleano_invalido", lambda r, g: r.update(es_cliente_recurrente="si")),
    ("numero_no_finito", lambda r, g: r.update(tiempo_respuesta_horas="inf")),
    ("rango_dias_negativo", lambda r, g: r.update(dias_sin_movimiento=str(-g.randint(1, 30)))),
    ("rango_descuento_excesivo", lambda r, g: r.update(descuento_ofrecido_pct=str(g.randint(61, 95)))),
    ("rango_valor_minimo", lambda r, g: r.update(valor_estimado_cop="5000")),
    ("dominio_canal_invalido", lambda r, g: r.update(canal_origen=g.choice(["telegram", "TikTok", "email"]))),
    ("patron_id_invalido", lambda r, g: r.update(id_oportunidad=r["id_oportunidad"].replace("OP-", "OP"))),
    ("regla_R01", lambda r, g: r.update(numero_interacciones="1", numero_cotizaciones="3")),
    ("regla_R02", lambda r, g: r.update(numero_cotizaciones="0", descuento_ofrecido_pct="15")),
    ("objetivo_fuera_de_dominio", lambda r, g: r.update(convirtio="2")),
]


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def generate_record(idx: int, rng: random.Random) -> dict[str, Any]:
    canal = rng.choices(list(CANALES), weights=CANAL_PESOS)[0]
    tipo = rng.choices(list(TIPOS), weights=TIPO_PESOS)[0]
    mu, sigma = TIPOS[tipo]
    valor = round(_clip(rng.lognormvariate(mu, sigma), 10_000, 200_000_000), -3)
    interacciones = int(_clip(rng.expovariate(1 / 6), 0, 200))
    cotizaciones = 0 if interacciones == 0 else rng.randint(0, min(interacciones, 6))
    descuento = 0.0 if cotizaciones == 0 else rng.choice([0, 0, 5, 10, 10, 15, 20, 25, 30])
    dias = int(_clip(rng.expovariate(1 / 11), 0, 365))
    respuesta = round(_clip(rng.expovariate(1 / (3 if canal == "tienda_fisica" else 9)), 0, 720), 1)
    recurrente = rng.random() < (0.25 if tipo == "persona_natural" else 0.40)

    # Proceso generador (desconocido para el modelo) con efectos plausibles de negocio.
    logit = (
        -0.9
        + CANALES[canal]
        + 1.0 * recurrente
        + 0.45 * min(cotizaciones, 4)
        + 0.07 * min(interacciones, 15)
        - 0.11 * min(dias, 40)
        + 0.03 * descuento
        - 0.04 * min(respuesta, 48)
        - 0.30 * math.log10(valor / 1_000_000)
    )
    prob = 1 / (1 + math.exp(-logit))
    return {
        "id_oportunidad": f"OP-{idx:06d}",
        "canal_origen": canal,
        "tipo_cliente": tipo,
        "valor_estimado_cop": f"{valor:.0f}",
        "dias_sin_movimiento": str(dias),
        "numero_interacciones": str(interacciones),
        "numero_cotizaciones": str(cotizaciones),
        "descuento_ofrecido_pct": f"{descuento:g}",
        "tiempo_respuesta_horas": f"{respuesta:g}",
        "es_cliente_recurrente": "true" if recurrente else "false",
        "convirtio": "1" if rng.random() < prob else "0",
    }


def generate_dataset(n_records: int, anomaly_rate: float, n_duplicates: int, seed: int
                     ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    rows = [generate_record(i + 1, rng) for i in range(n_records)]

    n_anomalies = round(n_records * anomaly_rate)
    anomaly_idx = sorted(rng.sample(range(n_records), n_anomalies))
    injected = []
    for k, idx in enumerate(anomaly_idx):
        name, mutate = ANOMALIES[k % len(ANOMALIES)]
        mutate(rows[idx], rng)
        injected.append({"linea": idx + 2, "tipo": name})  # +2: encabezado y base 1

    anomalous = set(anomaly_idx)
    clean_idx = [i for i in range(n_records) if i not in anomalous]
    for idx in rng.sample(clean_idx, n_duplicates):
        rows.append(dict(rows[idx]))
        injected.append({"linea": len(rows) + 1, "tipo": "clave_duplicada"})
    return rows, injected


def run(config: dict[str, Any]) -> dict[str, Any]:
    params = config["data_generation"]
    seed = config["project"]["random_seed"]
    rows, injected = generate_dataset(params["n_records"], params["anomaly_rate"],
                                      params["n_duplicates"], seed)
    out = ensure_parent(path_from_config(config, "raw_data"))
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    write_json(path_from_config(config, "injected_anomalies"), {
        "generated_at": utc_now(), "seed": seed, "total": len(injected), "anomalies": injected,
    })
    positives = sum(r["convirtio"] == "1" for r in rows)
    LOGGER.info("Dataset crudo: %d filas (%d anomalías y duplicados inyectados) -> %s",
                len(rows), len(injected), rel(out))
    LOGGER.info("Tasa de conversión cruda: %.1f%%", 100 * positives / len(rows))
    return {"filas": len(rows), "anomalias_inyectadas": len(injected)}


if __name__ == "__main__":
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    setup_logging(path_from_config(cfg, "log_file"))
    run(cfg)
