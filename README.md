# Estandarización de pipelines y control de calidad de datos: predicción de conversión de oportunidades del CRM de CyberShop

![CI](../../actions/workflows/pipeline.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Licencia](https://img.shields.io/badge/licencia-MIT-green)

**Autor:** Anderson Germán Roa Cabiativa
**Programa:** Especialización en Ciencia de Datos, Universidad Santo Tomás
**Curso:** Seminario de Grado II. Actividad 2.1, Semana 2: pipeline único y control de calidad básico
**Versión del Contrato de Datos:** 1.0.0 · **Fecha:** 3 de diciembre de 2026

---

## Resumen

Este repositorio implementa un **pipeline de aprendizaje automático reproducible de extremo a extremo que se ejecuta con un solo comando** (`make all`). Recorre ingesta, verificación del contrato, validación de calidad, partición, entrenamiento, evaluación, inferencia y pruebas.

La calidad de los datos se controla con un **validador escrito solo con la biblioteca estándar de Python**. Ese validador obedece a un **Contrato de Datos en JSON** que define tipos, nulos, rangos lógicos, dominios, formatos y reglas de negocio, tanto para el entrenamiento como para la inferencia futura.

El caso de uso es el CRM de CyberShop, el proyecto de grado del autor: se estima la probabilidad de que una oportunidad comercial termine en venta. En la ejecución de referencia:

- El validador detectó el **100 % de las 66 anomalías inyectadas** y las aisló en cuarentena.
- El modelo (Random Forest) alcanzó **ROC-AUC = 0.767** y **F1 = 0.641** en el conjunto de prueba, frente a una exactitud de línea base de 0.590.
- Las **83 pruebas automatizadas** pasaron.

Un experimento controlado con 12 % de datos corruptos confirma que la puerta de calidad **detiene el pipeline antes de entrenar**.

**Palabras clave:** MLOps, contrato de datos, calidad de datos, reproducibilidad, Makefile, MLflow.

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
9. [Siglas](#9-siglas)
10. [Referencias](#10-referencias)

---

## 1. Inicio rápido

```bash
git clone https://github.com/AndersonGRC/mlops-pipeline-calidad-datos.git
cd mlops-pipeline-calidad-datos
python -m venv .venv
source .venv/bin/activate            # Windows (PowerShell): .venv\Scripts\Activate.ps1
make install                         # dependencias con versiones fijadas
make all                             # TODO el flujo con un solo comando
```

Si no tiene `make`, el comando equivalente es `python run_pipeline.py`. Hace exactamente lo mismo, porque el Makefile delega en ese script.

Resultado esperado: el registro termina con `RESULTADO: EXITOSO` y el proceso devuelve código de salida 0.

---

## 2. Introducción

### 2.1 Contexto y problema

CyberShop es una plataforma SaaS de ventas y punto de venta para pymes colombianas que incluye un CRM. Cuando una oportunidad pasa más de 7 días sin movimiento, el CRM genera una alerta. Si se pierde, queda en estado *"No compró"*. El proyecto de grado busca anticipar qué oportunidades necesitan atención, y para eso hace falta un modelo de clasificación binaria.

Un modelo así **solo es confiable si los datos que lo alimentan son confiables**. Sculley et al. (2015) muestran que, en los sistemas de ML en producción, la mayor parte de la deuda técnica no está en el modelo sino en las dependencias de datos, la configuración y el código que los rodea. Por eso esta semana el foco no es el algoritmo, sino tres prácticas de MLOps (Universidad Santo Tomás, 2026, §2.7):

1. **Un solo punto de entrada** para todo el flujo, de modo que cualquier persona obtenga el mismo resultado con el mismo comando.
2. **Validación de la calidad de los datos** antes de entrenar: tipos, nulos y rangos lógicos.
3. **Un Contrato de Datos** explícito y versionado que sirva de acuerdo entre quien produce los datos y quien los consume, hoy en el entrenamiento y mañana en la API REST.

### 2.2 Objetivos

| # | Objetivo | Dónde se cumple |
|---|----------|-----------------|
| O1 | Automatizar entrenamiento y validación con **un solo comando** | [`Makefile`](Makefile), [`run_pipeline.py`](run_pipeline.py) |
| O2 | Validar los datos **sin librerías externas**: tipos, nulos y rangos lógicos | [`src/data_validation.py`](src/data_validation.py) |
| O3 | Definir un **Contrato de Datos** JSON con ejemplos válidos e inválidos | [`contracts/data_contract.json`](contracts/data_contract.json) |
| O4 | Documentar el pipeline para que **un tercero lo reproduzca desde cero** | Este README, más la integración continua |

### 2.3 Alcance

Esta entrega cubre la Semana 2 del laboratorio del curso (MLOps Open Source - Santoto, 2026). Toma como base el *baseline* de la Semana 1 (scikit-learn, Random Forest y registro en MLflow con el experimento `Proyecto_Final_Grado`) y le agrega orquestación, contrato y control de calidad. El despliegue como API (FastAPI) y la contenerización (Docker) corresponden a las Semanas 3 y 4. El contrato ya está diseñado para servirles.

---

## 3. Métodos

El trabajo sigue el ciclo CRISP-DM (Chapman et al., 2000): entendimiento del negocio (§2.1), entendimiento y preparación de los datos (§3.2–3.4), modelado (§3.5) y evaluación (§3.6). El despliegue se prepara con el contrato de inferencia.

### 3.1 Arquitectura del pipeline

**Figura 1.** *Flujo del pipeline. Cada etapa es una función `run(config)`; el orquestador las ejecuta en orden y se detiene en el primer fallo (fail-fast).*

```mermaid
flowchart LR
    A[1. data<br/>ingesta] --> B[2. contract<br/>verifica contrato]
    B --> C{3. validate<br/>puerta de calidad<br/>de datos}
    C -- registros válidos --> D[4. prepare<br/>split estratificado]
    C -- registros inválidos --> Q[(cuarentena<br/>+ motivo)]
    C -- puerta NO superada --> X[[pipeline detenido<br/>exit 1]]
    D --> E[5. train<br/>CV + MLflow]
    E --> F{6. evaluate<br/>puerta de calidad<br/>del modelo}
    F --> G[7. predict<br/>inferencia validada<br/>por contrato]
    G --> H[8. test<br/>pytest]
    K[/contracts/<br/>data_contract.json/] -.reglas.-> B & C & D & G
```

Decisiones de diseño:

- **Una sola fuente de verdad para el orden de las etapas.** `run_pipeline.py` define las etapas; el `Makefile` es una interfaz amigable que delega en él. Así, `make all` y `python run_pipeline.py` producen el mismo resultado en Linux, macOS y Windows, porque las recetas solo invocan Python y no dependen de comandos propios de cada shell.
- **Configuración separada del código.** Rutas, semilla, hiperparámetros, umbrales de calidad y MLflow viven en [`config/pipeline_config.json`](config/pipeline_config.json).
- **Fail-fast con códigos de salida:** 0 = éxito, 1 = una puerta de calidad no se superó, 2 = error de configuración o de entradas. Esto permite usar el pipeline en CI/CD.
- **Trazabilidad:**
  - Cada ejecución queda en `logs/pipeline.log`, con marca de tiempo, etapa, duración y el estado PASS/FAIL de cada validación.
  - Cada etapa escribe un reporte JSON en `reports/`.
  - Se calcula la huella SHA-256 de los datos y del contrato.

### 3.2 Datos

| Atributo | Descripción |
|---|---|
| **Fuente** | **Sintética**, generada con semilla fija por [`src/generate_data.py`](src/generate_data.py). Simula un extracto del CRM de CyberShop con el mismo esquema que tendría la consulta SQL a PostgreSQL en producción. |
| **Justificación** | La Ley 1581 de 2012 (Habeas Data) y el principio de minimización de datos impiden publicar datos reales de clientes. Los datos sintéticos permiten además **inyectar anomalías conocidas** y medir qué porcentaje detecta el validador. |
| **Tamaño** | 2006 filas: 2000 oportunidades más 6 duplicados inyectados; 10 columnas de entrada más el objetivo. |
| **Anomalías inyectadas** | 3 % de los registros (60), de 14 tipos: nulos, tokens nulos (`NA`), texto en campos numéricos, decimales en enteros, booleanos inválidos, valores no finitos (`inf`), valores fuera de rango, categorías inexistentes, IDs mal formados, violaciones de las reglas R01 y R02 y un objetivo fuera de dominio. A esto se suman 6 claves duplicadas. Cada una queda registrada en `data/raw/anomalias_inyectadas.json`. |
| **Variable objetivo** | `convirtio` (1 = venta, 0 = "No compró"). Tasa positiva ≈ 41 %. |
| **Partición** | 80 % entrenamiento y 20 % prueba, **estratificada** por el objetivo, con semilla 42. Una prueba automatizada verifica que no haya IDs compartidos entre ambos conjuntos, es decir, que no haya fuga de datos. |

**Tabla 1.** *Variables del Contrato de Datos (versión 1.0.0).*

| Variable | Rol | Tipo | Restricción | Unidad |
|---|---|---|---|---|
| `id_oportunidad` | identificador | string | patrón `^OP-[0-9]{6}$`, único | — |
| `canal_origen` | variable | string | {chat_web, whatsapp, tienda_fisica, referido, redes_sociales} | — |
| `tipo_cliente` | variable | string | {persona_natural, pyme, empresa} | — |
| `valor_estimado_cop` | variable | number | [10 000, 200 000 000] | COP |
| `dias_sin_movimiento` | variable | integer | [0, 365] | días |
| `numero_interacciones` | variable | integer | [0, 200] | — |
| `numero_cotizaciones` | variable | integer | [0, 50] | — |
| `descuento_ofrecido_pct` | variable | number | [0, 60] | % |
| `tiempo_respuesta_horas` | variable | number | [0, 720] | horas |
| `es_cliente_recurrente` | variable | boolean | true / false | — |
| `convirtio` | objetivo (solo entrenamiento) | integer | {0, 1} | — |

Ningún campo admite nulos. Hay dos reglas de negocio entre campos:

- **R01:** `numero_cotizaciones ≤ numero_interacciones`.
- **R02:** si `descuento_ofrecido_pct > 0`, entonces `numero_cotizaciones ≥ 1`.

### 3.3 Contrato de Datos

[`contracts/data_contract.json`](contracts/data_contract.json) describe **exactamente qué espera el modelo**. Es la **única fuente de verdad**: el validador, el preprocesamiento (columnas y categorías del one-hot), la inferencia y las pruebas leen sus reglas de este archivo. Ningún módulo las repite en el código.

| Sección | Contenido |
|---|---|
| `contract_name`, `version`, `versioning_policy` | Identificación y versionado semántico. MAJOR: se elimina un campo o se restringe un rango; MINOR: se agrega un campo opcional; PATCH: cambian descripciones. |
| `model` | Modelo al que sirve: tarea, algoritmo, artefacto, experimento MLflow, objetivo y umbral. |
| `inference` | Comportamiento en producción: JSON con **tipos estrictos y sin coerción**, campos desconocidos **rechazados** (minimización de datos), rechazo **atómico** con lista de errores (equivalente a HTTP 422) y lote de hasta 1000 registros. |
| `training_data` | Formato CSV, clave primaria, tokens que cuentan como nulo, reglas de conversión desde texto y definición del objetivo. |
| `fields` | Por cada campo: `type`, `required`, `nullable`, `min`/`max`, `allowed_values`, `pattern`, `unit`, `description` y `example`. |
| `rules` | Reglas de negocio declarativas (`comparison`, `conditional`) que no usan `eval`. |
| `output_schema` | Respuesta del servicio: probabilidad, predicción, etiqueta, umbral y versión del contrato. |
| `examples` | **2 ejemplos válidos** (uno típico y uno en los límites inferiores) y **5 inválidos**, cada uno con sus `expected_errors`. |

**Tabla 2.** *Ejemplos inválidos del contrato y errores que el validador debe reportar.*

| ID | Caso | Errores esperados (campo:regla) |
|---|---|---|
| INV-01 | Nulos y tipos | `valor_estimado_cop:not_null`, `dias_sin_movimiento:type` ("quince"), `numero_interacciones:type` (3.5), `es_cliente_recurrente:type` ("si") |
| INV-02 | Rango, dominio y formato | `id_oportunidad:pattern`, `canal_origen:allowed_values`, `dias_sin_movimiento:min`, `descuento_ofrecido_pct:max` |
| INV-03 | Regla R01 | `numero_cotizaciones:R01_cotizaciones_vs_interacciones` |
| INV-04 | Regla R02 | `numero_cotizaciones:R02_descuento_requiere_cotizacion` |
| INV-05 | Estructura | `tipo_cliente:required`, `correo_cliente:unexpected_field` (dato personal rechazado) |

Los ejemplos son **ejecutables**. La etapa `contract` y la prueba `test_each_contract_example_behaves_as_declared` comprueban que cada ejemplo válido pase sin errores y que cada inválido falle **exactamente** con los errores declarados. Si el contrato y el validador dejan de coincidir, el pipeline se detiene.

### 3.4 Validación de datos (sin librerías externas)

[`src/data_validation.py`](src/data_validation.py) solo importa módulos de la biblioteca estándar (`csv`, `json`, `re`, `math`, `operator`, `collections`, `dataclasses`, `logging`). La prueba `test_validator_uses_only_standard_library` lo verifica analizando los `import` del archivo con el árbol de sintaxis (AST).

**Tabla 3.** *Controles por registro.*

| Control | Qué verifica | Detalle de robustez |
|---|---|---|
| `required` | El campo obligatorio está presente | — |
| `unexpected_field` | No llegan campos fuera del contrato | Evita filtrar datos personales (minimización) |
| `not_null` | Sin nulos | Detecta `None`, `NaN`, `""`, espacios, `NA`, `N/A`, `null` y `None` sin importar mayúsculas |
| `type` | Tipo correcto | En CSV: entero `^[+-]?\d+$` (rechaza `"12.0"`); número finito (rechaza `nan`, `inf`, `1_000`, `3,5`); booleano `true/false/1/0`. En JSON: sin coerción; `True` no cuenta como entero y `"4"` no cuenta como número. |
| `min` / `max` | Rango lógico | Inclusivo, con valores de negocio (descuento ≤ 60 %, respuesta ≤ 30 días) |
| `allowed_values` | Dominio de las categorías | Sensible a mayúsculas: `"Pyme"` es inválido |
| `pattern` | Formato | Usa `re.fullmatch`, que exige coincidencia completa y no parcial |
| `R01`, `R02` | Coherencia entre campos | Solo se evalúan si los campos involucrados son válidos, para no generar errores en cascada |
| `duplicate_key` | Clave primaria única | Conserva la primera aparición y envía las repetidas a cuarentena |

**Tabla 4.** *Puertas de calidad del conjunto (configurables en `config/pipeline_config.json`).*

| Puerta | Umbral | Por qué |
|---|---|---|
| `esquema_columnas` | sin columnas faltantes ni inesperadas | Detecta cambios de esquema en la fuente |
| `volumen_minimo` | ≥ 500 registros válidos | Evita entrenar con extractos truncados |
| `proporcion_invalidos` | ≤ 5 % | Si hay demasiados registros malos, el problema está en la fuente y no basta con filtrar |
| `claves_duplicadas` | ≤ 1 % | Los duplicados sesgan el entrenamiento y pueden filtrarse entre train y test |
| `balance_clases` | ≥ 10 % por clase | Evita modelos degenerados |
| `deteccion_anomalias_inyectadas` | recall = 100 % | Prueba que el validador detecta todas las anomalías conocidas |

Salidas de la etapa:

- `data/interim/oportunidades_validas.csv`: datos ya tipados.
- `data/quarantine/oportunidades_rechazadas.csv`: cada fila rechazada, con su `linea_origen` y sus `motivos_rechazo`.
- `reports/validation_report.json`: resumen, puertas, controles por campo, conteos por tipo de error, nulos por campo y una muestra de errores.
- En el log, una línea `[PASS]` o `[FAIL]` por cada control de cada campo.

### 3.5 Preprocesamiento y modelado

- **Preprocesamiento** ([`src/features.py`](src/features.py)): `ColumnTransformer` con `OneHotEncoder` cuyas **categorías vienen del contrato**, y paso directo (passthrough) para numéricos y booleanos (0/1). Se usa `handle_unknown="error"`: una categoría fuera del contrato es un error y no se ignora en silencio.
- **Sin training-serving skew:** preprocesador y modelo forman un único `sklearn.Pipeline`, serializado en `models/model.pkl` y registrado en MLflow. La inferencia carga ese mismo objeto.
- **Algoritmo:** `RandomForestClassifier`, el mismo del *baseline* de la Semana 1, con `n_estimators=200`, `max_depth=8`, `min_samples_leaf=5`, `class_weight="balanced"` y `random_state=42`.
- **Validación cruzada:** `StratifiedKFold` de 5 pliegues sobre el conjunto de entrenamiento.
- **MLflow:** experimento `Proyecto_Final_Grado`, con almacenamiento en `sqlite:///mlflow.db`. Se registran:
  - parámetros e hiperparámetros;
  - métricas de validación cruzada (media y desviación) y de prueba;
  - etiquetas: versión del contrato, SHA-256 de los datos y versión de Python;
  - artefactos: contrato, reporte de calidad y reporte de evaluación;
  - el modelo, con firma (*signature*) y ejemplo de entrada, serializado con `skops`, un formato seguro.
- **Entorno de referencia:** Python 3.12.14, scikit-learn 1.9.1, pandas 3.1.2, numpy 2.5.5, joblib 1.6.0 y MLflow 3.18.0, en Windows 11 x64 con CPU. No requiere GPU. El pipeline completo tarda unos 20 s.

### 3.6 Evaluación

- **Métricas:** exactitud, precisión, exhaustividad (*recall*), F1, ROC-AUC, precisión promedio y matriz de confusión, todas sobre el 20 % de prueba que no se usó para entrenar.
- **Línea base:** predecir siempre la clase mayoritaria del entrenamiento.
- **Puertas de calidad del modelo:** ROC-AUC ≥ 0.70, que corresponde a discriminación "aceptable" según Hosmer et al. (2013); F1 ≥ 0.60; exactitud ≥ línea base + 5 puntos porcentuales. No se exige una exactitud absoluta porque esa métrica depende del balance de clases.
- **Inferencia:** la etapa `predict` envía al modelo los 7 ejemplos del contrato. Los 2 válidos deben ser aceptados y los 5 inválidos deben ser rechazados con HTTP 422.

---

## 4. Reproducción paso a paso

### 4.1 Requisitos

| Requisito | Versión probada | Verificación |
|---|---|---|
| Python | 3.12 (3.10 o superior) | `python --version` |
| GNU Make (opcional) | 4.x | `make --version`. En Windows: `winget install ezwinports.make` |
| Git | 2.x | `git --version` |

### 4.2 Instalación

```bash
git clone https://github.com/AndersonGRC/mlops-pipeline-calidad-datos.git
cd mlops-pipeline-calidad-datos
python -m venv .venv
```

Active el entorno según su sistema:

| Sistema | Comando |
|---|---|
| Linux / macOS | `source .venv/bin/activate` |
| Windows PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows Git Bash | `source .venv/Scripts/activate` |

```bash
make install          # o bien: python -m pip install -r requirements.txt
```

### 4.3 Ejecutar todo con un solo comando

```bash
make all              # o bien: python run_pipeline.py
```

Si su intérprete no se llama `python`, indíquelo explícitamente: `make all PYTHON=.venv/Scripts/python.exe` (Windows) o `make all PYTHON=python3`.

### 4.4 Comandos disponibles (`make help`)

| Comando | Acción | Equivalente sin make |
|---|---|---|
| `make all` | Flujo completo: 8 etapas | `python run_pipeline.py` |
| `make pipeline` | Etapas 1–7, sin pruebas | `python run_pipeline.py --until predict` |
| `make data` | Ingesta | `python run_pipeline.py --stages data` |
| `make contract` | Verifica el contrato con sus ejemplos | `python run_pipeline.py --stages contract` |
| `make validate` | Validación y puerta de calidad | `python run_pipeline.py --stages validate` |
| `make prepare` | Partición estratificada | `python run_pipeline.py --stages prepare` |
| `make train` | Entrenamiento, validación cruzada y MLflow | `python run_pipeline.py --stages train` |
| `make evaluate` | Métricas y puertas del modelo | `python run_pipeline.py --stages evaluate` |
| `make predict` | Inferencia de prueba | `python run_pipeline.py --stages predict` |
| `make test` | Pruebas (pytest) | `python -m pytest -q` |
| `make experimento` | Ejecuta con 12 % de datos corruptos (debe fallar) | `python run_pipeline.py --config config/experimento_datos_corruptos.json --until train` |
| `make mlflow-ui` | Interfaz de MLflow | `python -m mlflow ui --backend-store-uri sqlite:///mlflow.db` |
| `make clean` / `make clean-all` | Borra artefactos (y el historial de MLflow) | `python run_pipeline.py --clean [--include-mlflow]` |

### 4.5 Ver los resultados en MLflow

```bash
make mlflow-ui        # abra http://127.0.0.1:5000 → experimento "Proyecto_Final_Grado"
```

Cada ejecución aparece como un *run* llamado `crm-conversion-random-forest`, con sus parámetros, métricas `cv_*` y `test_*`, la etiqueta `quality_gate` y los artefactos `contrato/`, `calidad_datos/`, `evaluacion/` y `crm_conversion_model/`.

### 4.6 Usar el modelo con el contrato

```bash
python -m src.predict --example VAL-01         # aceptado  → código de salida 0
python -m src.predict --example INV-03         # rechazado → código de salida 2 (HTTP 422)
python -m src.predict --input mi_solicitud.json
```

El archivo de entrada puede contener un objeto, una lista o `{"records": [...]}`. Respuesta para `VAL-01`:

```json
{
  "status": "accepted",
  "http_status": 200,
  "version_contrato": "1.0.0",
  "predicciones": [{"id_oportunidad": "OP-004217", "probabilidad_conversion": 0.8153,
                    "prediccion": 1, "etiqueta": "convierte", "umbral_decision": 0.5,
                    "version_contrato": "1.0.0"}]
}
```

### 4.7 Experimentar con datos de mala calidad

Pruebe cualquiera de estos cambios y luego ejecute `make all` para ver cómo reacciona el pipeline:

- **Más datos corruptos:** en `config/pipeline_config.json`, suba `data_generation.anomaly_rate`, por ejemplo a `0.12`. La puerta `proporcion_invalidos` falla y el pipeline se detiene **antes de entrenar**. `make experimento` lo hace sin tocar sus artefactos.
- **Contrato más estricto:** en `contracts/data_contract.json`, baje `max` de `dias_sin_movimiento` a `30`. Unos 119 registros adicionales (≈ 6 %) pasan a cuarentena por `dias_sin_movimiento:max`, la proporción de inválidos supera el 5 % y el pipeline se detiene en `validate`. Así se ve que un cambio del contrato que restringe el dominio es *breaking* y exige subir la versión MAJOR.
- **Contrato incoherente con sus ejemplos:** cambie un valor de `expected_errors`. La etapa `contract` falla, porque el contrato y el validador ya no coinciden.

### 4.8 Integración continua

[`.github/workflows/pipeline.yml`](.github/workflows/pipeline.yml) ejecuta `make install` y `make all` en una máquina Ubuntu limpia en cada *push*, y publica los logs y reportes como artefactos. Si el *badge* está en verde, el pipeline se reproduce desde cero en una máquina distinta a la del autor.

---

## 5. Resultados

Los resultados corresponden a la ejecución de referencia: `make clean-all && make all`, semilla 42. Las evidencias completas están en [`docs/evidencias/`](docs/evidencias/): `pipeline.log`, reportes JSON y CSV de cuarentena.

### 5.1 Calidad de datos

**Tabla 5.** *Resultado de la validación del extracto crudo.*

| Indicador | Valor |
|---|---|
| Registros leídos | 2006 |
| Registros válidos | 1940 (96.71 %) |
| Registros en cuarentena | 66 (3.29 %; máximo permitido 5 %) |
| Anomalías inyectadas detectadas | **66 / 66 (recall = 100 %)** |
| Errores por tipo | `type` 18 · `not_null` 10 · `min` 8 · `allowed_values` 8 · `duplicate_key` 6 · `max` 4 · `pattern` 4 · `R01` 4 · `R02` 4 |
| Distribución del objetivo (válidos) | 0 = 1146 (59.1 %) · 1 = 794 (40.9 %) |
| Puertas del conjunto | 6 / 6 PASS |

Extracto del log, que muestra qué validaciones pasaron y cuáles fallaron:

```text
INFO    | pipeline.validation | [PASS] id_oportunidad   required        fallas=0
WARNING | pipeline.validation | [FAIL] id_oportunidad   pattern         fallas=4
WARNING | pipeline.validation | [FAIL] id_oportunidad   duplicate_key   fallas=6
WARNING | pipeline.validation | [FAIL] valor_estimado_cop not_null      fallas=5
WARNING | pipeline.validation | [FAIL] *  R01_cotizaciones_vs_interacciones fallas=4
INFO    | pipeline.validation | [PASS] proporcion_invalidos  3.29% inválidos (máximo 5%)
INFO    | pipeline.validation | [PASS] deteccion_anomalias_inyectadas 66/66 (recall=100%)
```

### 5.2 Desempeño del modelo

**Tabla 6.** *Métricas del Random Forest: validación cruzada (5 pliegues, train) y conjunto de prueba (n = 388).*

| Métrica | CV (media ± d.e.) | Prueba | Puerta |
|---|---|---|---|
| ROC-AUC | 0.818 ± 0.017 | **0.767** | ≥ 0.70 ✅ |
| F1 | 0.708 ± 0.022 | **0.641** | ≥ 0.60 ✅ |
| Precisión | 0.673 ± 0.032 | 0.611 | — |
| Exhaustividad (*recall*) | 0.747 ± 0.020 | 0.673 | — |
| Exactitud | 0.747 ± 0.023 | 0.691 | ≥ 0.640 (línea base 0.590 + 0.05) ✅ |
| Precisión promedio | — | 0.719 | — |

Matriz de confusión en prueba: VN = 161, FP = 68, FN = 52, VP = 107.

**Tabla 7.** *Variables más importantes (importancia por reducción de impureza).*

| # | Variable | Importancia |
|---|---|---|
| 1 | `dias_sin_movimiento` | 0.279 |
| 2 | `numero_cotizaciones` | 0.159 |
| 3 | `numero_interacciones` | 0.134 |
| 4 | `tiempo_respuesta_horas` | 0.115 |
| 5 | `descuento_ofrecido_pct` | 0.097 |

### 5.3 Inferencia y robustez del pipeline

- **Contrato:** los 7 ejemplos se comportan como se declaró. VAL-01 → P = 0.815 (convierte); VAL-02 → P = 0.403 (no convierte); INV-01 a INV-05 → rechazados con 4, 4, 1, 1 y 2 errores respectivamente.
- **Pruebas:** 83 pruebas aprobadas entre unitarias, de contrato y de artefactos.
- **Experimento con 12 % de datos corruptos** (`make experimento`): el validador detectó 246 de 246 anomalías, pero la proporción de inválidos (12.26 %) superó el máximo del 5 %. El pipeline se **detuvo en `validate`**, no ejecutó `prepare` ni `train` y devolvió código de salida 1. Ver [`docs/evidencias/experimento_datos_corruptos.log`](docs/evidencias/experimento_datos_corruptos.log).

---

## 6. Discusión y limitaciones

**Interpretación.**

- El control de calidad cumplió su función principal: **ningún registro defectuoso llegó al modelo**, y cada rechazo quedó trazado con su línea y su motivo.
- La importancia de `dias_sin_movimiento` coincide con la regla de negocio del CRM, que alerta a los 7 días sin movimiento. Esto sugiere que el modelo capturó una señal con sentido comercial.
- La diferencia entre la validación cruzada (AUC 0.818) y la prueba (AUC 0.767) indica que una sola partición de 388 registros tiene variabilidad. Por eso se reportan ambas cifras y las puertas se fijan en la cota más conservadora.

**Limitaciones.**

1. **Datos sintéticos.** Las relaciones entre variables vienen de un proceso generador definido por el autor, así que las métricas no deben extrapolarse al negocio real. El siguiente paso es conectar la etapa `data` a un extracto anonimizado de PostgreSQL que respete el mismo contrato.
2. **Detección de deriva.** El validador revisa la calidad registro por registro, pero no compara distribuciones contra el entrenamiento: no detecta *data drift* ni *concept drift*. Eso corresponde al monitoreo de la Semana 4.
3. **Umbral de decisión fijo** en 0.5. Calibrarlo según el costo de negocio de los FP y los FN queda como trabajo futuro.
4. **Equidad.** No se evaluó sesgo por segmento (`tipo_cliente`, `canal_origen`).

**Ética y privacidad.**

- El repositorio no contiene datos personales.
- El contrato rechaza campos no declarados, como `correo_cliente` en INV-05, lo que aplica la minimización de datos de la Ley 1581 de 2012.
- Se desactivó la telemetría de MLflow (`MLFLOW_DISABLE_TELEMETRY`).
- El modelo se serializa con `skops`, un formato que solo carga los tipos declarados como confiables, en lugar de *pickle* sin restricciones.

**Trabajo futuro.**

- **Semana 3:** exponer `src.predict.predict` como `POST /predict` con FastAPI. El contrato se traduce de forma directa a un modelo Pydantic, y su `output_schema` define la respuesta.
- **Semana 4:** empaquetar con Docker y agregar monitoreo de deriva.

---

## 7. Estructura del repositorio

```text
mlops-pipeline-calidad-datos/
├── Makefile                      # interfaz de un solo comando (make all)
├── run_pipeline.py               # orquestador multiplataforma: etapas, logs, fail-fast, resumen
├── requirements.txt              # dependencias con versiones fijadas
├── config/
│   ├── pipeline_config.json      # rutas, semilla, hiperparámetros, umbrales, MLflow
│   └── experimento_datos_corruptos.json
├── contracts/
│   └── data_contract.json        # Contrato de Datos v1.0.0 (fuente única de verdad)
├── src/
│   ├── data_validation.py        # validador (solo biblioteca estándar)
│   ├── generate_data.py          # ingesta: datos sintéticos con anomalías inyectadas
│   ├── prepare.py                # partición estratificada
│   ├── features.py               # preprocesamiento compartido entre train e inferencia
│   ├── train.py                  # entrenamiento, validación cruzada y MLflow
│   ├── evaluate.py               # métricas y puertas de calidad del modelo
│   ├── predict.py                # inferencia protegida por el contrato (CLI)
│   └── utils.py                  # configuración, logging y hashing
├── tests/
│   ├── test_data_validation.py   # pruebas unitarias del validador
│   ├── test_contract.py          # pruebas de contrato (ejemplos, esquema, determinismo)
│   └── test_model.py             # artefactos, fuga de datos, puertas, inferencia
├── scripts/make_help.py          # `make help` multiplataforma
├── docs/evidencias/              # log y reportes de la ejecución de referencia
└── .github/workflows/pipeline.yml  # CI: make all en una máquina limpia
```

Los directorios generados (`data/`, `models/`, `reports/`, `logs/`, `mlruns/` y `mlflow.db`) se excluyen del control de versiones. Todos se reproducen con `make all`.

---

## 8. Lista de verificación de reproducibilidad

Adaptada de Pineau et al. (2021):

- [x] Descripción del modelo, del algoritmo y de sus hiperparámetros (§3.5).
- [x] Descripción completa de los datos: fuente, variables, tamaño, partición y preprocesamiento (§3.2, Tabla 1).
- [x] Datos disponibles: se regeneran de forma determinista con semilla 42.
- [x] Código de entrenamiento y de evaluación, con un único comando de ejecución (§4.3).
- [x] Dependencias con versiones exactas (`requirements.txt`) y entorno de referencia (§3.5).
- [x] Semillas fijas en la generación, la partición, la validación cruzada y el modelo.
- [x] Métricas definidas, con media y desviación en validación cruzada (Tabla 6).
- [x] Experimentos registrados en MLflow, con trazabilidad de datos (SHA-256) y versión del contrato.
- [x] Reproducción verificada en una máquina limpia mediante CI.

---

## 9. Siglas

| Sigla | Significado |
|---|---|
| AUC / ROC | Área bajo la curva característica operativa del receptor |
| CI/CD | Integración continua / despliegue continuo |
| CRISP-DM | *Cross-Industry Standard Process for Data Mining* |
| CRM | Gestión de relaciones con clientes (*Customer Relationship Management*) |
| CV | Validación cruzada (*cross-validation*) |
| FP / FN / VP / VN | Falsos positivos / falsos negativos / verdaderos positivos / verdaderos negativos |
| JSON / CSV | Formatos de intercambio de datos |
| MLOps | Operaciones de aprendizaje automático (*Machine Learning Operations*) |
| SemVer | Versionado semántico (MAJOR.MINOR.PATCH) |
| SHA-256 | Función hash criptográfica usada como huella de los datos |

---

## 10. Referencias

Breck, E., Cai, S., Nielsen, E., Salib, M., & Sculley, D. (2017). The ML test score: A rubric for ML production readiness and technical debt reduction. En *2017 IEEE International Conference on Big Data* (pp. 1123–1132). IEEE. https://doi.org/10.1109/BigData.2017.8258038

Camp BI. (2025, 19 de septiembre). *La mejor forma de crear pipelines de datos en Python* [Video]. YouTube. https://www.youtube.com/watch?v=zmSo35zs_6U

Chapman, P., Clinton, J., Kerber, R., Khabaza, T., Reinartz, T., Shearer, C., & Wirth, R. (2000). *CRISP-DM 1.0: Step-by-step data mining guide*. SPSS.

Congreso de la República de Colombia. (2012). *Ley Estatutaria 1581 de 2012, por la cual se dictan disposiciones generales para la protección de datos personales*. Diario Oficial No. 48.587.

Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). *Applied logistic regression* (3.ª ed.). Wiley. https://doi.org/10.1002/9781118548387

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
