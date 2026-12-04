# Estandarización de pipelines y control de calidad de datos: pipeline reproducible para Iris

![CI](../../actions/workflows/pipeline.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Licencia](https://img.shields.io/badge/licencia-MIT-green)

**Autor:** Anderson Germán Roa Cabiativa
**Programa:** Especialización en Ciencia de Datos, Universidad Santo Tomás
**Curso:** Seminario de Grado II. Actividad 2.1, Semana 2: pipeline único y control de calidad básico
**Docente:** Martha Susana Contreras
**Versión del Contrato de Datos:** 1.0.0 · **Fecha:** 3 de diciembre de 2026

---

## Resumen

Un modelo que funciona en un *notebook* no es reproducible si sus pasos se ejecutan a mano, en cualquier orden y con datos que nadie revisa. Este repositorio implementa, para el dataset **Iris** (Fisher, 1936), un pipeline MLOps que se ejecuta **con un solo comando** (`make all` o `python run_pipeline.py`) y recorre ocho etapas: carga de los datos, verificación del contrato, validación, partición, entrenamiento, evaluación, inferencia y pruebas automatizadas.

La validación está escrita **solo con la biblioteca estándar de Python** y toma sus reglas de un **Contrato de Datos en JSON** (`data_contract.json`): tipos, nulos, rangos lógicos, dominio de la especie, formato del identificador y dos reglas de coherencia entre medidas. El pipeline sigue el principio de **fallar rápido**: si una etapa falla, se detiene y explica en el log qué fila, qué columna y qué regla no se cumplió.

Con los datos originales, el Random Forest obtiene **accuracy = 0.90** y **F1 macro = 0.90** en 30 flores de prueba (validación cruzada: 0.95 ± 0.03) y supera el umbral de 0.80 visto en clase. El experimento **"romper el pipeline"** (`make experimento`) reproduce los 7 casos de sabotaje de la clase: los 8 escenarios (7 sabotajes + datos originales) se detienen exactamente en la etapa esperada, incluido el caso de fuga de datos, que el pipeline de la clase no detectaba. GitHub Actions repite todo en una máquina limpia en cada cambio.

---

## Tabla de contenido

1. [Inicio rápido](#1-inicio-rápido)
2. [Introducción](#2-introducción)
3. [Métodos](#3-métodos)
4. [Reproducción paso a paso](#4-reproducción-paso-a-paso)
5. [Resultados](#5-resultados)
6. [Discusión y limitaciones](#6-discusión-y-limitaciones)
7. [Estructura del repositorio](#7-estructura-del-repositorio)
8. [Lista de verificación de reproducibilidad](#8-lista-de-verificación-de-reproducibilidad)
9. [Declaración de uso de inteligencia artificial](#9-declaración-de-uso-de-inteligencia-artificial)
10. [Referencias](#10-referencias)

---

## 1. Inicio rápido

```bash
git clone https://github.com/AndersonGRC/mlops-pipeline-calidad-datos.git
cd mlops-pipeline-calidad-datos
python -m venv venv
venv\Scripts\activate            # Windows (PowerShell). Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py           # o: make all
```

Al final debe aparecer `RESULTADO: EXITOSO` y `94 passed`. Para ver cómo se detiene con datos dañados: `python -m src.romper_datos` (o `make experimento`).

> En PowerShell, si la activación del entorno está bloqueada, ejecute primero `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

---

## 2. Introducción

### 2.1 Problema

Una comercializadora de flores necesita identificar la especie de cada flor que llega (setosa, versicolor o virginica) a partir de cuatro medidas en centímetros: largo y ancho del sépalo y del pétalo. En la Semana 1 se construyó un modelo de referencia; el riesgo ahora es operativo. Si los pasos se ejecutan a mano, alguien puede entrenar antes de validar, trabajar con otra versión de los datos o entrenar con un valor como `"cinco"` o una medida en milímetros sin darse cuenta.

### 2.2 Objetivos

| # | Objetivo de la actividad | Dónde se cumple |
|---|---|---|
| 1 | Automatizar entrenamiento y validación con **un solo comando** | `run_pipeline.py` y `Makefile` (`make all`) |
| 2 | Validar **tipos, nulos y rangos lógicos sin librerías externas** | `src/validate_data.py` (solo biblioteca estándar; una prueba lo verifica) |
| 3 | Definir un **Contrato de Datos JSON** con ejemplos **válidos e inválidos** | `data_contract.json`: 3 válidos y 6 inválidos, verificados en cada ejecución |
| 4 | Documentar la reproducción desde cero para un tercero | Este README (§4) y el CI de GitHub Actions |

### 2.3 Alineación con lo pedido en clase (Semana 4)

| Archivo indicado en clase | Responsabilidad | En este repositorio |
|---|---|---|
| `run_pipeline.py` | Orquesta todo el flujo con un solo comando | `run_pipeline.py` (8 etapas, fail-fast) |
| `src/prepare.py` | Carga Iris y genera `train.csv` y `test.csv` (80/20, estratificado) | `src/prepare.py` (`ingest` carga Iris; `run` hace la partición 80/20 estratificada) |
| `src/validate_data.py` | Revisa los datos contra el contrato | `src/validate_data.py` |
| `src/train.py` | Entrena Random Forest y registra el run en MLflow | `src/train.py` (experimento `Proyecto_Final_Grado`) |
| `tests/test_model.py` | Verifica archivos, modelo y accuracy mínima | `tests/test_model.py` (accuracy ≥ 0.80) |
| `data_contract.json` | Define cómo deben ser los datos | `data_contract.json` (raíz) |
| `requirements.txt` · `README.md` | Permiten reproducir el entorno y el proceso | Ambos, con versiones exactas |
| Archivo para "romper los datos" | Probar que el pipeline se detiene | `src/romper_datos.py` (7 casos de la clase) |

Archivos adicionales: `src/evaluate.py` (métricas y umbrales), `src/predict.py` (inferencia protegida por el contrato), `src/features.py`, `src/utils.py`, `config/` y `Makefile`.

---

## 3. Métodos

### 3.1 Arquitectura del pipeline

```mermaid
flowchart LR
    A[data<br/>load_iris] --> B[contract<br/>ejemplos JSON]
    B --> C{validate<br/>¿cumple el contrato?}
    C -- no --> X[DETENER<br/>log: fila, columna, regla]
    C -- sí --> D[prepare<br/>80/20 estratificado<br/>sin fuga]
    D --> E[train<br/>Random Forest + CV<br/>MLflow]
    E --> F{evaluate<br/>accuracy ≥ 0.80?}
    F -- no --> Y[DETENER<br/>modelo no aprobado]
    F -- sí --> G[predict<br/>contrato en inferencia]
    G --> H[test<br/>pytest]
```

**Figura 1.** Flujo del pipeline. Cada etapa recibe la salida de la anterior; si una falla, las siguientes no se ejecutan (código de salida 1).

**Tabla 1.** Etapas, archivos y salidas.

| # | Etapa | Archivo | Qué hace | Salida |
|---|---|---|---|---|
| 1 | `data` | `src/prepare.py` (`ingest`) | Carga Iris con `sklearn.datasets.load_iris()` | `data/raw/iris.csv` |
| 2 | `contract` | `src/validate_data.py` | Verifica que los 9 ejemplos del contrato se comporten como declaran | `reports/contract_check.json` |
| 3 | `validate` | `src/validate_data.py` | Valida cada flor contra el contrato y aplica las puertas de calidad | `data/interim/`, `data/quarantine/`, `reports/validation_report.json` |
| 4 | `prepare` | `src/prepare.py` (`run`) | Partición 80/20 estratificada (semilla 42) y control de fuga | `data/processed/train.csv`, `test.csv` |
| 5 | `train` | `src/train.py` | Random Forest, validación cruzada de 5 pliegues, registro en MLflow | `models/model.pkl`, run de MLflow |
| 6 | `evaluate` | `src/evaluate.py` | Métricas en test y umbrales de calidad del modelo | `reports/metrics.json` |
| 7 | `predict` | `src/predict.py` | Inferencia con los ejemplos del contrato (válidos → 200, inválidos → 422) | `reports/prediction_example.json` |
| 8 | `test` | `tests/` | 94 pruebas automatizadas (pytest) | salida en `logs/pipeline.log` |

Códigos de salida del orquestador: `0` éxito, `1` puerta de calidad no superada, `2` error de configuración o de entrada.

### 3.2 Datos

**No se generan ni se inventan datos.** Se usa el dataset Iris de Fisher (1936), publicado en el UCI Machine Learning Repository, tal como lo incluye scikit-learn (`load_iris()`), el mismo de las Semanas 1 y 2 del portal del curso. La etapa `data` lo carga desde la librería, sin archivos manuales, y guarda la huella SHA-256 del CSV en el log.

**Tabla 2.** Variables (unidad: centímetros).

| Columna | Origen en scikit-learn | Rol | Rango en Iris | Rango del contrato |
|---|---|---|---|---|
| `id_muestra` | número de fila (IRIS-001 … IRIS-150) | identificador, no es variable del modelo | — | patrón `^IRIS-[0-9]{3}$` |
| `sepal_length` | `sepal length (cm)` | entrada | 4.3 – 7.9 | 4.0 – 8.0 |
| `sepal_width` | `sepal width (cm)` | entrada | 2.0 – 4.4 | 2.0 – 4.5 |
| `petal_length` | `petal length (cm)` | entrada | 1.0 – 6.9 | 1.0 – 7.0 |
| `petal_width` | `petal width (cm)` | entrada | 0.1 – 2.5 | 0.1 – 2.5 |
| `species` | `target` | objetivo | 0, 1, 2 | 0 = setosa, 1 = versicolor, 2 = virginica |

150 flores, 50 por especie (clases balanceadas). El `id_muestra` permite señalar la fila exacta que falla y detectar fuga de datos entre train y test.

### 3.3 Contrato de Datos (`data_contract.json`)

El contrato es el acuerdo entre quien produce los datos y el modelo: dice qué se acepta y qué pasa si no se cumple. Es la **única fuente de verdad**: el validador lee sus reglas del JSON, así que cambiar el contrato cambia la validación sin tocar el código. Contiene:

- **Campos** con tipo, obligatoriedad, nulos permitidos, rango (`min`, `max`), unidad y ejemplo.
- **Objetivo** `species` con dominio `[0, 1, 2]` y sus etiquetas.
- **Reglas entre campos**: R01 (el ancho del pétalo no supera su largo) y R02 (el pétalo no es más largo que el sépalo). Las dos se cumplen en las 150 flores reales.
- **Política de inferencia**: tipos estrictos (un número entre comillas se rechaza), campos desconocidos rechazados y rechazo atómico con HTTP 422, como el *endpoint* de la Semana 3.
- **Ejemplos ejecutables** (Tabla 3), con versión SemVer `1.0.0`.

**Tabla 3.** Ejemplos del contrato (inspirados en las pruebas hechas en clase).

| ID | Tipo | Entrada | Resultado esperado |
|---|---|---|---|
| VAL-01 | válido | flor versicolor típica (6.0, 2.9, 4.5, 1.5) | aceptado → versicolor |
| VAL-02 | válido | todos los valores en el límite inferior + `id_muestra` | aceptado |
| VAL-03 | válido | todos los valores en el límite superior (8.0, 4.5, 7.0, 2.5) | aceptado |
| INV-01 | inválido | `petal_width: null` | `not_null` |
| INV-02 | inválido | `"cinco"`, `"3.5"` entre comillas y `"1,4"` con coma decimal | 3 × `type` |
| INV-03 | inválido | ancho del sépalo negativo y largo del pétalo en milímetros (51.0) | `min` y `max` |
| INV-04 | inválido | falta `petal_length` y llega un campo extra `color` | `required` y `unexpected_field` |
| INV-05 | inválido | pétalo más ancho que largo | `R01_ancho_petalo_vs_largo` |
| INV-06 | inválido | `id_muestra` mal formado y se envía la especie en inferencia | `pattern` y `unexpected_field` |

### 3.4 Validación de datos sin librerías externas (`src/validate_data.py`)

El validador usa solo módulos de la biblioteca estándar (`csv`, `json`, `re`, `math`, `collections`). La prueba `test_validator_uses_only_standard_library` analiza sus `import` y falla si aparece una librería externa.

**Tabla 4.** Controles.

| Nivel | Control | Ejemplo detectado |
|---|---|---|
| Registro | **Tipo** (estricto, sin coerción) | `"cinco"`, `"5,1"`, `true`, `NaN`, `inf` en una medida |
| Registro | **Nulos** (`""`, `NA`, `null`, `None`, `NaN`) | celda vacía en `petal_width` |
| Registro | **Rango lógico** (`min`/`max` inclusivos) | 44.0 cm (medida en milímetros), −3.0 cm |
| Registro | **Dominio** de la especie | `species = 3` |
| Registro | Campos obligatorios / no declarados | falta una columna, llega `color` |
| Registro | Formato y reglas entre campos | `id_muestra` mal escrito, pétalo más ancho que largo |
| Conjunto | Esquema de columnas, volumen mínimo (120), duplicados (0 %), registros inválidos (0 %), balance de clases (≥ 20 % por especie) | falta toda una especie |

La tolerancia a registros inválidos es **cero**: Iris es un conjunto de referencia curado, así que una sola flor que no cumpla el contrato detiene el pipeline. Las flores rechazadas quedan en `data/quarantine/iris_rechazados.csv` con su línea y su motivo, y el log muestra cada caso, por ejemplo:

```
WARNING | Validación fallida: registros que NO cumplen el contrato (línea del CSV, columna, regla):
WARNING |   línea 3 | columna sepal_length   | type    | se esperaba number, llegó str 'cinco'
ERROR   |   [FAIL] proporcion_invalidos      0.67% inválidos (máximo 0%)
ERROR   | Pipeline detenido (fail-fast). Revise logs/... y los reportes JSON.
```

**Validar no es probar.** La validación revisa los **datos** contra el contrato **antes** de entrenar; las pruebas (`evaluate` y `tests/`) revisan el **modelo** contra umbrales **después** de entrenar.

### 3.5 Modelo

- **Partición:** 80/20 estratificada, semilla 42 (120 flores de entrenamiento y 30 de prueba, 40/10 por especie).
- **Algoritmo:** `RandomForestClassifier(n_estimators=100, random_state=42)` dentro de un `sklearn.Pipeline`. El mismo objeto se usa para entrenar y para predecir, así que no hay *training-serving skew*.
- **Validación cruzada:** `StratifiedKFold` de 5 pliegues sobre el conjunto de entrenamiento.
- **MLflow:** experimento `Proyecto_Final_Grado`, run `iris-random-forest`. Registra parámetros, métricas de CV, de entrenamiento y de prueba, el contrato, el reporte de calidad y el modelo `iris_model`.
- **Control de fuga de datos:** antes de entrenar se verifica que ningún `id_muestra` de test esté en train.

### 3.6 Umbrales de calidad del modelo

| Umbral | Valor | Origen |
|---|---|---|
| accuracy en test | ≥ 0.80 | umbral usado en la clase (`test_model.py`) |
| F1 macro en test | ≥ 0.80 | complementa la accuracy en las 3 clases |
| accuracy sobre la línea base (clase mayoritaria) | ≥ +0.20 | el modelo debe ser mejor que adivinar |

---

## 4. Reproducción paso a paso

### 4.1 Requisitos

| Requisito | Versión probada | Verificación |
|---|---|---|
| Python | 3.12 (se recomienda no usar la versión más reciente) | `python --version` |
| Git | 2.x | `git --version` |
| GNU Make (opcional) | 4.x | `make --version`. En Windows: `winget install ezwinports.make` |

### 4.2 Instalación

```bash
git clone https://github.com/AndersonGRC/mlops-pipeline-calidad-datos.git
cd mlops-pipeline-calidad-datos
python -m venv venv
```

| Sistema | Activar el entorno |
|---|---|
| Windows PowerShell | `venv\Scripts\activate` (si está bloqueado: `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`) |
| Windows Git Bash | `source venv/Scripts/activate` |
| Linux / macOS | `source venv/bin/activate` |

```bash
pip install -r requirements.txt      # o: make install
```

### 4.3 Ejecutar todo con un solo comando

```bash
python run_pipeline.py               # o: make all
```

Si el intérprete no se llama `python`: `make all PYTHON=venv/Scripts/python.exe`.

### 4.4 Comandos disponibles (`make help`)

| Comando | Acción | Equivalente sin make |
|---|---|---|
| `make all` | Flujo completo: 8 etapas | `python run_pipeline.py` |
| `make pipeline` | Etapas 1–7, sin pruebas | `python run_pipeline.py --until predict` |
| `make data` · `make validate` · `make prepare` · `make train` · `make evaluate` · `make predict` | Una etapa | `python run_pipeline.py --stages <etapa>` |
| `make test` | Pruebas (pytest) | `python -m pytest -q` |
| `make experimento` | Los 7 casos de "romper el pipeline" | `python -m src.romper_datos` |
| `make romper CASO=3` | Un solo caso de sabotaje | `python -m src.romper_datos --caso 3` |
| `make mlflow-ui` | Interfaz de MLflow | `python -m mlflow ui --backend-store-uri sqlite:///mlflow.db` |
| `make clean` / `make clean-all` | Borra artefactos (y el historial de MLflow) | `python run_pipeline.py --clean [--include-mlflow]` |

### 4.5 Ver los resultados en MLflow

```bash
make mlflow-ui        # abra http://127.0.0.1:5000 → Experiments → "Proyecto_Final_Grado"
```

### 4.6 Usar el modelo con el contrato

```bash
python -m src.predict --example VAL-01     # aceptado: {"especie": "versicolor", ...}
python -m src.predict --example INV-02     # rechazado: HTTP 422 con la lista de errores
python -m src.predict --input mi_flor.json # {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
```

Código de salida: `0` si la solicitud se acepta y `2` si se rechaza.

### 4.7 Romper el pipeline a propósito

```bash
python -m src.romper_datos           # los 7 casos (o: make experimento)
python -m src.romper_datos --caso 1  # uno solo   (o: make romper CASO=1)
```

Cada caso daña una **copia aislada** de Iris (`config/experimento_romper_datos.json`: rutas bajo `data/experimento/` y sin MLflow) y ejecuta el pipeline real. Los datos principales no se tocan.

### 4.8 Integración continua

`.github/workflows/pipeline.yml` ejecuta `make install`, `make all` y `make experimento` en Ubuntu con Python 3.12 en cada *push*, y publica los logs y reportes como artefacto.

---

## 5. Resultados

Ejecución de referencia: Python 3.12, scikit-learn 1.9.1, semilla 42. Los resultados son deterministas. Los logs y reportes completos están en [`docs/evidencias/`](docs/evidencias/).

### 5.1 Calidad de datos

Las 150 flores cumplen el contrato: 0 en cuarentena, 0 duplicados y 33.3 % por especie. Los 9 ejemplos del contrato se comportan como declaran.

### 5.2 Desempeño del modelo

**Tabla 5.** Métricas.

| Métrica | Validación cruzada (5 pliegues) | Prueba (30 flores) | Umbral |
|---|---|---|---|
| Accuracy | 0.950 ± 0.035 | **0.900** | ≥ 0.80 ✔ |
| F1 macro | 0.949 ± 0.036 | **0.900** | ≥ 0.80 ✔ |
| Precisión macro | 0.959 ± 0.028 | 0.902 | — |
| Recall macro | 0.950 ± 0.035 | 0.900 | — |
| Línea base (clase mayoritaria) | — | 0.333 | modelo ≥ 0.533 ✔ |

**Tabla 6.** Matriz de confusión en prueba (filas = especie real, columnas = predicha).

| | setosa | versicolor | virginica |
|---|---|---|---|
| **setosa** | 10 | 0 | 0 |
| **versicolor** | 0 | 9 | 1 |
| **virginica** | 0 | 2 | 8 |

Importancia de variables: `petal_width` 0.437, `petal_length` 0.432, `sepal_length` 0.116, `sepal_width` 0.015.

### 5.3 Romper el pipeline: dónde se detiene

**Tabla 7.** Resultado de `make experimento` (salida completa en `docs/evidencias/make_experimento_salida.txt`).

| Caso | Sabotaje (clase de la Semana 4) | Se detiene en | Motivo registrado |
|---|---|---|---|
| 0 | Datos originales | — (EXITOSO) | — |
| 1 | La palabra "cinco" en lugar de un número | `validate` | línea 3, `sepal_length`: `type` |
| 2 | Celda vacía en `petal_width` | `validate` | línea 8, `petal_width`: `not_null` |
| 3 | Registro digitado en milímetros | `validate` | línea 10: `max` en las 4 medidas |
| 4 | Especie con código 3 | `validate` | línea 22, `species`: `allowed_values` |
| 5 | Faltan todas las virginica | `validate` | `volumen_minimo` y `balance_clases` |
| 6 | 40 % de etiquetas mal asignadas | `evaluate` | accuracy 0.40 < 0.80: el modelo no se aprueba |
| 7 | Las 30 flores de prueba copiadas en entrenamiento | `train` | "Fuga de datos: 30 flores de test también están en train" |

---

## 6. Discusión y limitaciones

- **Fallar rápido.** Los casos 1 a 5 se detienen antes de entrenar, así que el modelo nunca aprende de datos defectuosos. En la clase, el caso 5 pasaba la validación porque el contrato no exige que estén todas las clases; aquí lo detiene la puerta de conjunto `balance_clases`, que actúa antes que la prueba de accuracy.
- **Caso 7.** En la clase, la fuga de datos no rompía el pipeline y producía una accuracy engañosa del 100 %. Siguiendo la sugerencia de automatizar su detección, aquí la etapa `train` compara los `id_muestra` de train y test y se detiene si se repiten.
- **Sobreajuste.** La accuracy de entrenamiento es 1.00 y la de prueba 0.90. Ambas se reportan en el log y en MLflow para vigilar la diferencia. Con 30 flores de prueba, una flor equivale a 3.3 puntos de accuracy, por eso también se reporta la validación cruzada.
- **Limitaciones.** Iris es pequeño y académico, así que sus métricas no representan un problema de producción. El validador revisa la calidad registro por registro y no detecta deriva de datos (*data drift*); eso corresponde al monitoreo de la Semana 4. Los rangos del contrato vienen de los valores observados en Iris; flores reales fuera de ese rango se rechazarían y requerirían revisar el contrato.
- **Trabajo futuro.** Semana 3: exponer `src.predict.predict` como `POST /predict` con FastAPI, traduciendo el contrato a un modelo Pydantic.

---

## 7. Estructura del repositorio

```
.
├── run_pipeline.py            # orquestador: un solo comando, 8 etapas, fail-fast
├── data_contract.json         # Contrato de Datos oficial (reglas + ejemplos válidos e inválidos)
├── Makefile                   # make all, make experimento, make help ...
├── requirements.txt           # dependencias con versiones exactas
├── README.md
├── config/
│   ├── pipeline_config.json             # rutas, semilla, partición, hiperparámetros, umbrales
│   └── experimento_romper_datos.json    # copia aislada para romper el pipeline
├── src/
│   ├── prepare.py             # carga Iris (load_iris) y genera train.csv y test.csv (80/20)
│   ├── validate_data.py       # validación contra el contrato, solo biblioteca estándar
│   ├── train.py               # Random Forest + validación cruzada + MLflow
│   ├── evaluate.py            # métricas en test y umbrales del modelo
│   ├── predict.py             # inferencia protegida por el contrato (200 / 422)
│   ├── romper_datos.py        # 7 casos de sabotaje de la clase
│   ├── features.py            # selección y tipado de variables según el contrato
│   └── utils.py               # configuración, logging, rutas, hashes
├── tests/
│   ├── test_model.py          # archivos, modelo y accuracy mínima (≥ 0.80)
│   ├── test_validate_data.py  # pruebas unitarias del validador
│   ├── test_contract.py       # contrato ↔ validador ↔ datos de Iris
│   └── test_romper_datos.py   # cada sabotaje se detiene donde debe
├── docs/evidencias/           # logs y reportes de la ejecución de referencia
├── scripts/make_help.py
└── .github/workflows/pipeline.yml
```

Generados al ejecutar (ignorados por Git): `data/`, `models/`, `reports/`, `logs/`, `mlruns/`, `mlflow.db`.

---

## 8. Lista de verificación de reproducibilidad

Adaptada de Pineau et al. (2021):

- [x] Descripción del problema, el algoritmo y sus hiperparámetros (§2, §3.5).
- [x] Datos públicos con fuente citada y carga automática (§3.2).
- [x] Código de preparación, validación, entrenamiento y evaluación con un único comando (§4.3).
- [x] Dependencias con versiones exactas (`requirements.txt`).
- [x] Semillas fijas en la partición, la validación cruzada y el modelo.
- [x] Métricas definidas, con media y desviación en validación cruzada (Tabla 5).
- [x] Experimentos registrados en MLflow, con huella SHA-256 de los datos y versión del contrato.
- [x] Reproducción verificada en una máquina limpia mediante CI.

---

## 9. Declaración de uso de inteligencia artificial

Por transparencia, como se indicó en clase: en este trabajo se usó un asistente de inteligencia artificial (Claude, de Anthropic) como apoyo para escribir y refactorizar el código, redactar este README y el documento de entrega, y contrastar el entregable con las sesiones del curso. El autor ejecutó el pipeline, revisó los resultados y es responsable del contenido entregado.

---

## 10. Referencias

Breck, E., Cai, S., Nielsen, E., Salib, M., & Sculley, D. (2017). The ML test score: A rubric for ML production readiness and technical debt reduction. En *2017 IEEE International Conference on Big Data* (pp. 1123–1132). IEEE. https://doi.org/10.1109/BigData.2017.8258038

Camp BI. (2025, 19 de septiembre). *La mejor forma de crear pipelines de datos en Python* [Video]. YouTube. https://www.youtube.com/watch?v=zmSo35zs_6U

Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS.

Contreras, M. S. (2026, 19 de noviembre). *Estandarización de pipelines y control de calidad de datos* [Sesión de clase]. Seminario de Grado II, Especialización en Ciencia de Datos, Universidad Santo Tomás.

Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics, 7*(2), 179–188. https://doi.org/10.1111/j.1469-1809.1936.tb02137.x

Fisher, R. A. (1988). *Iris* [Conjunto de datos]. UCI Machine Learning Repository. https://doi.org/10.24432/C56C76

Juca Maldonado, F. (2025, 6 de mayo). *Podcast #29: Cómo escribir un artículo científico de alto impacto (guía paso a paso)* [Video]. YouTube. https://www.youtube.com/watch?v=xzr1CqtO2UQ

Mensh, B., & Kording, K. (2017). Ten simple rules for structuring papers. *PLoS Computational Biology, 13*(9), e1005619. https://doi.org/10.1371/journal.pcbi.1005619

MLOps Open Source - Santoto. (2026). *MLOps Open Source: Hands-on Lab* [Laboratorio del curso]. https://dialvebe.github.io/mlops-course-santoto/

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Pineau, J., Vincent-Lamarre, P., Sinha, K., Larivière, V., Beygelzimer, A., d'Alché-Buc, F., Fox, E., & Larochelle, H. (2021). Improving reproducibility in machine learning research (a report from the NeurIPS 2019 reproducibility program). *Journal of Machine Learning Research, 22*(164), 1–20. https://www.jmlr.org/papers/volume22/20-303/20-303.pdf

Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., & Dennison, D. (2015). Hidden technical debt in machine learning systems. En *Advances in Neural Information Processing Systems 28* (pp. 2503–2511).

TechWorld with Nana. (2025, 13 de noviembre). *MLOps explained - what it is, why you need it and how it works* [Video]. YouTube. https://www.youtube.com/watch?v=biqYkVf-a7Y

Universidad Santo Tomás. (2026). *Seminario de Grado II* [Libro del curso, Capítulo 2]. Especialización en Ciencia de Datos.

Zaharia, M., Chen, A., Davidson, A., Ghodsi, A., Hong, S. A., Konwinski, A., Murching, S., Nykodym, T., Ogilvie, P., Parkhe, M., Xie, F., & Zumar, C. (2018). Accelerating the machine learning lifecycle with MLflow. *IEEE Data Engineering Bulletin, 41*(4), 39–45.

---

Licencia [MIT](LICENSE). Trabajo académico del Seminario de Grado II, Especialización en Ciencia de Datos, Universidad Santo Tomás.
