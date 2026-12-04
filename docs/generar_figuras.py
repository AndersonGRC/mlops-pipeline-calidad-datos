"""Genera las figuras del informe a partir de los resultados del pipeline.

Antes hay que correr:  python run_pipeline.py  y  python romper_datos.py
Uso:                   python docs/generar_figuras.py
Las imágenes quedan en docs/figuras/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.prepare import cargar_iris  # noqa: E402

OUT = ROOT / "docs" / "figuras"
OUT.mkdir(parents=True, exist_ok=True)
ESPECIES = ["setosa", "versicolor", "virginica"]
COLORES = ["#2b6cb0", "#dd8a2c", "#3a9d5d"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})


def guardar(fig, nombre):
    fig.savefig(OUT / nombre, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("figura:", nombre)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    ax.axis("off")
    etapas = [("1. prepare", "carga Iris y\nparte 80/20"), ("2. validate", "revisa train y test\ncontra el contrato"),
              ("3. train", "Random Forest\n+ MLflow"), ("4. test", "10 chequeos\naccuracy >= 0.80")]
    for i, (titulo, texto) in enumerate(etapas):
        x = 0.2 + i * 2.5
        ax.add_patch(FancyBboxPatch((x, 1.2), 2.0, 1.5, boxstyle="round,pad=0.05", fc="#eef2f8", ec="#1f3a68", lw=1.5))
        ax.text(x + 1.0, 2.3, titulo, ha="center", va="center", fontweight="bold", color="#1f3a68")
        ax.text(x + 1.0, 1.65, texto, ha="center", va="center", fontsize=9)
        if i < 3:
            ax.annotate("", xy=(x + 2.45, 1.95), xytext=(x + 2.05, 1.95),
                        arrowprops=dict(arrowstyle="->", lw=1.8, color="#1f3a68"))
    for x, texto in ((3.7, "si los datos no cumplen:\nse detiene y no entrena"),
                     (8.7, "si no llega a 0.80:\nel modelo no se aprueba")):
        ax.annotate(texto, xy=(x, 1.15), xytext=(x, 0.25), ha="center", fontsize=8.5, color="#b02a2a",
                    arrowprops=dict(arrowstyle="<-", color="#b02a2a", lw=1.2))
    guardar(fig, "01_pipeline.png")


def fig_datos():
    df = cargar_iris()
    contrato = json.loads((ROOT / "data_contract.json").read_text(encoding="utf-8"))
    rangos = {f["name"]: (f["min"], f["max"]) for f in contrato["fields"] if "min" in f}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, (x, y) in zip(axes, (("sepal_length", "sepal_width"), ("petal_length", "petal_width"))):
        for k, (nombre, color) in enumerate(zip(ESPECIES, COLORES)):
            sub = df[df["species"] == k]
            ax.scatter(sub[x], sub[y], s=18, alpha=0.75, color=color, label=nombre)
        (x0, x1), (y0, y1) = rangos[x], rangos[y]
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls="--", ec="gray", lw=1))
        ax.set_xlabel(f"{x} (cm)")
        ax.set_ylabel(f"{y} (cm)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    axes[1].text(1.05, 2.42, "límites del contrato", fontsize=8, color="gray")
    guardar(fig, "02_datos_iris.png")


def fig_modelo():
    metricas = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    cm = metricas["confusion_matrix_test"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    ax.imshow(cm, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i][j], ha="center", va="center", fontsize=12,
                    color="white" if cm[i][j] > 5 else "black")
    ax.set_xticks(range(3), ESPECIES)
    ax.set_yticks(range(3), ESPECIES)
    ax.set_xlabel("especie predicha")
    ax.set_ylabel("especie real")
    ax.set_title("Matriz de confusión (30 flores de test)", fontsize=10)
    ax.spines[:].set_visible(False)
    imp = pd.Series(metricas["feature_importances"]).sort_values()
    axes[1].barh(imp.index, imp.values, color="#2b6cb0")
    for i, v in enumerate(imp.values):
        axes[1].text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=9)
    axes[1].set_xlim(0, 0.55)
    axes[1].set_title("Importancia de cada medida", fontsize=10)
    fig.tight_layout()
    guardar(fig, "03_modelo.png")


def fig_accuracy():
    metricas = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))["metrics"]
    nombres = ["validación cruzada\n(5 pliegues)", "entrenamiento", "test"]
    valores = [metricas["cv_accuracy_media"], metricas["train_accuracy"], metricas["test_accuracy"]]
    fig, ax = plt.subplots(figsize=(6, 3))
    barras = ax.bar(nombres, valores, color=["#7aa6d6", "#7aa6d6", "#1f3a68"], width=0.55)
    ax.axhline(0.80, ls="--", color="#b02a2a", lw=1.2)
    ax.text(2.35, 0.81, "mínimo 0.80", color="#b02a2a", fontsize=9, ha="right")
    for b, v in zip(barras, valores):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("accuracy")
    guardar(fig, "04_accuracy.png")


def fig_romper():
    resultados = json.loads((ROOT / "experimento" / "resultado_romper_datos.json").read_text(encoding="utf-8"))
    etapas = ["prepare", "validate", "train", "test", "ninguna"]
    color = {"validate": "#b02a2a", "test": "#dd8a2c", "ninguna": "#3a9d5d"}
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for r in resultados:
        y = 7 - r["caso"]
        fin = etapas.index(r["se_detuvo_en"]) if r["se_detuvo_en"] != "ninguna" else 4
        ax.plot([0, min(fin, 3)], [y, y], color="#c9d3e3", lw=6, solid_capstyle="round", zorder=1)
        ax.scatter(min(fin, 3), y, s=90, color=color[r["se_detuvo_en"]], zorder=2)
        ax.text(3.35, y, f"caso {r['caso']}: {r['descripcion']}", va="center", fontsize=8.5)
    ax.set_xticks(range(4), etapas[:4])
    ax.set_yticks([])
    ax.set_xlim(-0.3, 8.6)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("etapa donde se detuvo el pipeline (verde = terminó bien)")
    guardar(fig, "05_romper_pipeline.png")


if __name__ == "__main__":
    fig_pipeline()
    fig_datos()
    fig_modelo()
    fig_accuracy()
    fig_romper()
