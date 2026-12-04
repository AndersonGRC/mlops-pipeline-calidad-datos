# =============================================================================
#  Makefile: interfaz de un solo comando del pipeline MLOps (dataset Iris)
#
#  Comando principal:
#      make all          carga Iris -> contrato -> validación -> partición ->
#                        entrenamiento -> evaluación -> inferencia -> pruebas
#      make experimento  los 7 casos de "romper el pipeline" de la clase
#
#  Si el intérprete no se llama "python" (p. ej. un entorno virtual en Windows):
#      make all PYTHON=.venv/Scripts/python.exe
#
#  Las recetas solo invocan Python, así que funcionan igual con sh (Linux,
#  macOS, Git Bash) y con cmd.exe (Windows). La lógica vive en run_pipeline.py,
#  la única fuente de verdad del orden de las etapas.
# =============================================================================

PYTHON ?= python
CONFIG ?= config/pipeline_config.json
RUN     = $(PYTHON) run_pipeline.py --config $(CONFIG)
MLFLOW_PORT ?= 5000

.DEFAULT_GOAL := help
.PHONY: help install all pipeline data contract validate prepare train evaluate \
        predict test experimento romper mlflow-ui clean clean-all

help: ## Muestra esta ayuda
	@$(PYTHON) scripts/make_help.py Makefile

install: ## Instala las dependencias con versiones fijadas (requirements.txt)
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

all: ## Ejecuta TODO el flujo con un solo comando (etapas + pruebas)
	$(RUN)

pipeline: ## Ejecuta las etapas de datos y modelo, sin las pruebas
	$(RUN) --until predict

data: ## 1. Carga Iris con sklearn.load_iris() -> data/raw/iris.csv (src/prepare.py)
	$(RUN) --stages data

contract: ## 2. Verifica el Contrato de Datos con sus ejemplos válidos e inválidos
	$(RUN) --stages contract

validate: ## 3. Valida tipos, nulos, rangos y reglas contra data_contract.json (src/validate_data.py)
	$(RUN) --stages validate

prepare: ## 4. Partición 80/20 estratificada -> data/processed/train.csv y test.csv
	$(RUN) --stages prepare

train: ## 5. Entrena Random Forest con validación cruzada y lo registra en MLflow
	$(RUN) --stages train

evaluate: ## 6. Métricas en test; exige accuracy >= 0.80 y F1 macro >= 0.80
	$(RUN) --stages evaluate

predict: ## 7. Inferencia de prueba validada por el contrato
	$(RUN) --stages predict

test: ## 8. Ejecuta las pruebas automatizadas (pytest, incluye tests/test_model.py)
	$(RUN) --stages test

experimento: ## Rompe el pipeline a propósito con los 7 casos de la clase y muestra dónde se detiene
	$(PYTHON) -m src.romper_datos

CASO ?= 1
romper: ## Ejecuta un solo caso de sabotaje: make romper CASO=3
	$(PYTHON) -m src.romper_datos --caso $(CASO)

mlflow-ui: ## Abre la interfaz de MLflow en http://127.0.0.1:5000
	$(PYTHON) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port $(MLFLOW_PORT)

clean: ## Borra datos, modelos, reportes y logs generados
	$(RUN) --clean

clean-all: ## Como clean, y además borra el historial de MLflow (mlruns/, mlflow.db)
	$(RUN) --clean --include-mlflow
