# Atajos para correr el proyecto. Todo también funciona sin make:
#   make all  ==  python run_pipeline.py
#
# En Windows, si "python" no es el intérprete del entorno virtual:
#   make all PYTHON=venv/Scripts/python.exe

PYTHON ?= python
CASO ?=

.PHONY: help install all prepare validate train test romper mlflow clean

help:
	@echo "make install    instala las librerías de requirements.txt"
	@echo "make all        corre todo el pipeline con un solo comando"
	@echo "make prepare    etapa 1: carga Iris y genera train.csv y test.csv"
	@echo "make validate   etapa 2: revisa los datos contra data_contract.json"
	@echo "make train      etapa 3: entrena el Random Forest y lo registra en MLflow"
	@echo "make test       etapa 4: pruebas automatizadas (pytest)"
	@echo "make romper     rompe el pipeline con los 7 casos de clase (make romper CASO=3 para uno)"
	@echo "make mlflow     abre MLflow en http://127.0.0.1:5000"
	@echo "make clean      borra todo lo generado"

install:
	$(PYTHON) -m pip install -r requirements.txt

all:
	$(PYTHON) run_pipeline.py

prepare validate train test:
	$(PYTHON) run_pipeline.py --stages $@

romper:
	$(PYTHON) romper_datos.py $(if $(CASO),--caso $(CASO),)

mlflow:
	$(PYTHON) -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

clean:
	$(PYTHON) run_pipeline.py --clean
