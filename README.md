# Pipeline reproducible para Iris con control de calidad de datos

**Actividad 2.1:** Carpeta "Estandarización de Pipelines y Control de Calidad de Datos"
**Estudiante:** Anderson Germán Roa Cabiativa
**Programa:** Especialización en Ciencia de Datos, Universidad Santo Tomás
**Curso:** Seminario de Grado II
**Docente:** Martha Susana Contreras
**Fecha:** 3 de diciembre de 2026

---

## 1. ¿De qué se trata?

En la Semana 1 entrenamos un modelo para reconocer la especie de una flor Iris (setosa, versicolor o virginica) a partir de cuatro medidas: el largo y el ancho del sépalo y del pétalo. El problema es que si cada paso se corre a mano, es fácil equivocarse: entrenar antes de revisar los datos, usar otra versión del archivo o no darse cuenta de que alguien escribió "cinco" en vez de 5.

En este proyecto armé un **pipeline** que hace todo en orden y **con un solo comando**:

```bash
python run_pipeline.py
```

Antes de entrenar, el pipeline revisa los datos contra un **Contrato de Datos** (`data_contract.json`). Si algo no cumple, **se detiene** y dice en qué línea, en qué columna y por qué. La validación está hecha solo con la biblioteca estándar de Python, sin librerías externas, como pide la actividad.

Los datos son el dataset **Iris** (Fisher, 1936), el mismo que trabajamos en clase. No hay datos inventados: se cargan directamente de scikit-learn con `load_iris()`.

📄 **El informe completo** está en [`Informe_Actividad_2_1.pdf`](Informe_Actividad_2_1.pdf) (también en [Word](Informe_Actividad_2_1.docx)). Allí explico con más detalle cada etapa, con figuras y tablas.

---

## 2. Estructura del proyecto

Seguí la organización que se presentó en clase (Tabla 1).

**Tabla 1**
*Archivos del proyecto y para qué sirve cada uno*

| Archivo | Para qué sirve |
|---|---|
| `run_pipeline.py` | Orquesta todo el flujo con un solo comando |
| `src/prepare.py` | Carga Iris y genera `train.csv` y `test.csv` (80/20, estratificado) |
| `src/validate_data.py` | Revisa los datos contra el contrato |
| `src/train.py` | Entrena el Random Forest y registra el run en MLflow |
| `tests/test_model.py` | Verifica archivos, modelo y accuracy mínima |
| `data_contract.json` | Define cómo deben ser los datos |
| `requirements.txt` y `README.md` | Permiten reproducir el entorno y el proceso |
| `romper_datos.py` | Daña los datos a propósito para comprobar que el pipeline se detiene (los 7 casos de clase) |

También está la documentación:
- `Informe_Actividad_2_1.pdf` / `.docx`: el informe de la actividad.
- `docs/figuras/`: las figuras del informe.
- `docs/generar_figuras.py`: el script que genera esas figuras a partir de los resultados.

Además hay algunos archivos de apoyo:
- `config.json`: rutas, semilla, porcentaje de prueba y accuracy mínima.
- `src/utils.py`: funciones que comparten las etapas, como el log o la lectura de la configuración.
- `tests/test_validate_data.py`: pruebas de cada regla del validador.
- `Makefile`: atajos opcionales.
- `docs/evidencias/`: los logs y reportes de mi ejecución.

---

## 3. Cómo correrlo desde cero

Necesita Python 3.12 (es mejor no usar la versión más nueva, porque algunas librerías todavía no la soportan) y Git.

```bash
git clone https://github.com/AndersonGRC/mlops-pipeline-calidad-datos.git
cd mlops-pipeline-calidad-datos
python -m venv venv
venv\Scripts\activate              # en Linux o Mac: source venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py
```

Si PowerShell no deja activar el entorno, primero ejecute:
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`.

Al final debe aparecer `RESULTADO: EXITOSO` y `78 passed`.

**Otros comandos útiles:**

- `python run_pipeline.py --stages validate`: corre solo una etapa (o varias separadas por coma).
- `python romper_datos.py`: corre los 7 casos de "romper el pipeline". Para uno solo: `python romper_datos.py --caso 3`.
- `python -m mlflow ui --backend-store-uri sqlite:///mlflow.db`: abre MLflow en http://127.0.0.1:5000, experimento `Proyecto_Final_Grado`.
- `python run_pipeline.py --clean`: borra todo lo generado.

Con `make` los atajos son `make all`, `make romper`, `make mlflow` y `make clean`.

---

## 4. Las cuatro etapas

**Figura 1**
*Las cuatro etapas del pipeline y dónde se puede detener*

![Etapas del pipeline](docs/figuras/01_pipeline.png)

1. **prepare** (`src/prepare.py`): carga las 150 flores con `load_iris()` y las guarda en `data/raw/iris.csv`. Luego las parte en 120 para entrenar y 30 para probar, con la misma proporción de especies (estratificado, semilla 42). Agrego una columna `id_muestra` (IRIS-001 a IRIS-150) que el modelo no usa. Me sirve para saber exactamente qué flor falla y para comprobar que ninguna flor esté en los dos archivos.
2. **validate** (`src/validate_data.py`): revisa `train.csv` y `test.csv` flor por flor contra el contrato. También comprueba que los ejemplos del contrato se comporten como dicen: los válidos pasan y los inválidos se rechazan por el motivo esperado.
3. **train** (`src/train.py`): entrena un Random Forest de 100 árboles y hace validación cruzada de 5 pliegues. Mide la accuracy en test y registra todo en MLflow: parámetros, métricas, el contrato y el modelo.
4. **test** (`tests/`): corre las pruebas con pytest. La más importante es la de la clase: la accuracy en test debe ser de al menos 0.80.

Si una etapa falla, las siguientes no se ejecutan y el programa termina con código 1.

---

## 5. El Contrato de Datos

El contrato es como un acuerdo entre quien entrega los datos y el modelo: dice qué se acepta y qué pasa si no se cumple. Lo bueno es que el validador lee las reglas del JSON. Si mañana cambia un rango, solo se cambia el contrato y no hay que tocar el código.

**Tabla 2**
*Columnas definidas en el contrato*

| Columna | Tipo | Rango permitido | Comentario |
|---|---|---|---|
| `id_muestra` | texto | formato `IRIS-001` | solo para identificar la flor |
| `sepal_length` | número | 4.0 a 8.0 cm | largo del sépalo |
| `sepal_width` | número | 2.0 a 4.5 cm | ancho del sépalo |
| `petal_length` | número | 1.0 a 7.0 cm | largo del pétalo |
| `petal_width` | número | 0.1 a 2.5 cm | ancho del pétalo |
| `species` | entero | 0, 1 o 2 | 0 = setosa, 1 = versicolor, 2 = virginica |

*Nota.* Los rangos salen de los valores reales de Iris, con un pequeño margen. Ningún campo acepta valores vacíos.

**Figura 2**
*Medidas de las 150 flores por especie y límites del contrato (recuadro punteado)*

![Datos de Iris y límites del contrato](docs/figuras/02_datos_iris.png)

El pétalo separa casi perfecto a setosa, pero versicolor y virginica se cruzan en una zona; ahí es donde el modelo se equivoca.

También tiene dos reglas que comparan medidas: el pétalo no puede ser más ancho que largo (R01), ni más largo que el sépalo (R02). Revisé que las dos se cumplan en las 150 flores reales.

**Tabla 3**
*Ejemplos válidos e inválidos incluidos en el contrato*

| Ejemplo | Qué tiene | Resultado |
|---|---|---|
| VAL-01 | Una versicolor normal (6.0, 2.9, 4.5, 1.5) | se acepta |
| VAL-02 | Todo en el límite inferior | se acepta |
| VAL-03 | Todo en el límite superior (8.0, 4.5, 7.0, 2.5) | se acepta |
| INV-01 | Una medida vacía (`null`) | se rechaza: nulo |
| INV-02 | `"cinco"`, `"3.5"` entre comillas y `"1,4"` con coma | se rechaza: tipo |
| INV-03 | Una medida negativa y otra en milímetros | se rechaza: fuera de rango |
| INV-04 | Falta una columna y sobra otra (`color`) | se rechaza: columnas |
| INV-05 | Un pétalo más ancho que largo | se rechaza: regla R01 |
| INV-06 | Un id mal escrito y la especie enviada en la consulta | se rechaza: formato y columna de más |

*Nota.* Varios de estos casos son las mismas pruebas que hicimos en clase con la API.

Para comprobar que el contrato es coherente con el modelo, la prueba 10 de `tests/test_model.py` pasa los ejemplos válidos por el modelo entrenado: VAL-01 da versicolor, VAL-02 setosa y VAL-03 virginica. Los inválidos nunca llegan al modelo. Es lo mismo que hará la API de la Semana 3 con cada solicitud.

---

## 6. La validación de datos

Está en `src/validate_data.py` y solo usa módulos de la biblioteca estándar (`csv`, `re`, `math`, `collections`). Hay una prueba que revisa los `import` del archivo y falla si aparece una librería externa.

Para cada flor revisa:
- **Tipos de datos:** cada medida tiene que ser un número; no pasa "cinco", ni "5,1", ni NaN.
- **Nulos:** no se aceptan celdas vacías ni valores como `NA`, `null` o `None`.
- **Rangos lógicos:** nada negativo ni en milímetros.
- **Especie:** solo 0, 1 o 2.
- **Id:** que tenga el formato correcto y que no se repita.
- **Reglas entre medidas:** las reglas R01 y R02 del contrato.

Y para cada archivo completo revisa:
- que tenga todas las columnas,
- que haya suficientes flores,
- que no falte ninguna especie (mínimo 20 % de cada una),
- que ninguna flor de test esté también en train (fuga de datos).

Decidí tolerancia cero: con una sola flor mala, el pipeline se detiene. Iris es un conjunto pequeño y revisado, así que cualquier error es algo que hay que mirar. Así se ve en el log cuando alguien escribe "cinco":

```
Validación fallida para train.csv:
  línea 2, columna sepal_length: se esperaba number, llegó str 'cinco'
Los datos NO cumplen el contrato; el modelo no se entrena con datos defectuosos.
El pipeline se detuvo en la etapa 'validate'. Las siguientes no se ejecutan.
```

Algo que me quedó claro en clase: **validar no es probar**. La validación revisa los *datos* contra el contrato antes de entrenar. Las pruebas revisan el *modelo* después de entrenar.

---

## 7. Resultados

Todo es reproducible: con la misma semilla siempre sale lo mismo. Usé Python 3.12 y scikit-learn 1.9.1. Los logs completos están en `docs/evidencias/`.

- **Datos:** las 150 flores cumplen el contrato y los 9 ejemplos se comportan como dicen.
- **Modelo:** ver Tabla 4.

**Tabla 4**
*Desempeño del Random Forest*

| Métrica | Resultado | Mínimo pedido |
|---|---|---|
| Accuracy en validación cruzada (5 pliegues) | 0.95 ± 0.03 | — |
| Accuracy en entrenamiento | 1.00 | — |
| Accuracy en test (30 flores) | **0.90** | 0.80 ✔ |
| F1 macro en test | 0.90 | — |

*Nota.* Es el mismo 90 % que se obtuvo en la demostración de clase.

**Figura 3**
*Matriz de confusión en test e importancia de cada medida*

![Matriz de confusión e importancia](docs/figuras/03_modelo.png)

**Figura 4**
*Accuracy en validación cruzada, entrenamiento y test (la línea roja es el mínimo de 0.80)*

<img src="docs/figuras/04_accuracy.png" width="420" alt="Accuracy">

En test, las 10 setosas se clasificaron bien. Una versicolor se confundió con virginica y dos virginicas con versicolor, que son las especies más parecidas. Las medidas que más pesan en el modelo son las del pétalo: ancho 0.44 y largo 0.43.

---

## 8. Romper el pipeline a propósito

Para comprobar que el control de calidad sirve, `romper_datos.py` repite los 7 casos que hicimos en clase. Primero prepara los datos, luego daña `train.csv` (y `test.csv` cuando hace falta) y corre el resto del pipeline sin volver a preparar, igual que en la demostración. Todo se hace en una carpeta aparte (`experimento/`), así que los datos buenos no se tocan.

**Tabla 5**
*Dónde se detuvo el pipeline en cada caso*

| Caso | Qué se dañó | Se detuvo en | Por qué |
|---|---|---|---|
| 0 | Nada (datos originales) | — | terminó bien |
| 1 | La palabra "cinco" en vez de un número | validate | línea 2, `sepal_length`: no es un número |
| 2 | Una celda vacía en `petal_width` | validate | línea 7: valor nulo |
| 3 | Un registro en milímetros | validate | línea 9: las 4 medidas se pasan del máximo |
| 4 | Una especie con código 3 | validate | línea 12: la especie no existe |
| 5 | Faltan todas las virginica | validate | falta una especie y hay muy pocas flores |
| 6 | El 40 % de las etiquetas mal puestas | test | accuracy 0.57, menor que 0.80 |
| 7 | Las flores de test copiadas en train | validate | fuga de datos: 30 flores están en los dos archivos |

**Figura 5**
*Etapa en la que se detuvo el pipeline en cada caso*

![Romper el pipeline](docs/figuras/05_romper_pipeline.png)

*Nota.* Los casos 1 a 6 se comportan como en clase. En el caso 7, en clase el pipeline no se rompía y daba una accuracy engañosa del 100 %. Aquí la validación lo detecta comparando los `id_muestra`, como se sugirió en la sesión.

---

## 9. Limitaciones

- Iris es un dataset pequeño y de práctica. Con solo 30 flores de prueba, cada flor mal clasificada baja la accuracy en 3.3 puntos, por eso también reporto la validación cruzada.
- La accuracy en entrenamiento es 1.00 y en test 0.90, así que el modelo se ajusta bastante a los datos de entrenamiento. Por ahora la diferencia es aceptable, pero hay que vigilarla.
- El validador revisa cada flor, pero no detecta si con el tiempo empiezan a llegar flores distintas, por ejemplo de un proveedor nuevo. Eso es el monitoreo de las próximas semanas.
- Lo siguiente es poner el modelo detrás de una API con FastAPI (Semana 3), usando este mismo contrato.

---

## 10. Uso de inteligencia artificial

Como se pidió en clase, aclaro que usé un asistente de IA (Claude, de Anthropic) como apoyo para escribir y organizar el código, redactar este README y el documento de entrega, y revisar que el trabajo coincidiera con lo visto en las sesiones. Yo ejecuté el pipeline, revisé los resultados y respondo por el contenido.

---

## Referencias

Contreras, M. S. (2026, 19 de noviembre). *Estandarización de pipelines y control de calidad de datos* [Sesión de clase]. Seminario de Grado II, Especialización en Ciencia de Datos, Universidad Santo Tomás.

Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. *Annals of Eugenics, 7*(2), 179–188. https://doi.org/10.1111/j.1469-1809.1936.tb02137.x

MLOps Open Source - Santoto. (2026). *MLOps Open Source: Hands-on Lab* [Laboratorio del curso]. https://dialvebe.github.io/mlops-course-santoto/

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Pineau, J., Vincent-Lamarre, P., Sinha, K., Larivière, V., Beygelzimer, A., d'Alché-Buc, F., Fox, E., & Larochelle, H. (2021). Improving reproducibility in machine learning research. *Journal of Machine Learning Research, 22*(164), 1–20.

Universidad Santo Tomás. (2026). *Seminario de Grado II* [Libro del curso, Capítulo 2]. Especialización en Ciencia de Datos.

Zaharia, M., Chen, A., Davidson, A., Ghodsi, A., Hong, S. A., Konwinski, A., Murching, S., Nykodym, T., Ogilvie, P., Parkhe, M., Xie, F., & Zumar, C. (2018). Accelerating the machine learning lifecycle with MLflow. *IEEE Data Engineering Bulletin, 41*(4), 39–45.
