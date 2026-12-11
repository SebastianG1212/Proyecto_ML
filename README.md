# Predicción del precio de oferta de viviendas en el norte de Quito

Proyecto final de Machine Learning (ML 202610).

| Integrante | Código |
|---|---|
| Estefania Solórzano | 00332809 |
| Pamela Barbosa | 00335579 |
| Sebastián Garzón | 00336703 |

> **Notebook principal (informe):** [Abrir en Google Colab](https://colab.research.google.com/drive/1RZ_pxjLGZiCYtYRveM2vvzju09Tu5hK1?usp=sharing)

## 1. De qué se trata

El proyecto estima el **precio de oferta** de casas y departamentos en venta en el norte de Quito, usando lo que publican los portales inmobiliarios: áreas, dormitorios, baños, parqueaderos, ubicación, antigüedad y el texto del anuncio.

Se predice el precio que **pide el vendedor**, no el precio final de venta. No es un avalúo.

La zona son 12 parroquias urbanas al norte de La Y (Carcelén, Cochapamba, Comité del Pueblo, Cotocollao, El Condado, Iñaquito, Jipijapa, Kennedy, La Concepción, Ponceano, Rumipamba y San Isidro del Inca). Calderón, los valles, el Centro y el Sur quedan fuera. Los límites están en `config/sectors.yaml` y `docs/geography_sources.md`.

## 2. Resultados

| Modelo | MAPE en CV 10×10 | MAPE en prueba | MAE prueba (USD) | RMSE prueba (USD) | R² prueba |
|---|---:|---:|---:|---:|---:|
| Baseline (mediana) | 48,7 % | 54,4 % | 90.009 | 173.770 | −0,05 |
| Ridge con selección filter | 19,1 % | 22,6 % | 37.258 | 70.374 | 0,83 |
| LightGBM | 18,1 % | 19,9 % | 38.928 | 91.456 | 0,71 |
| **Modelo final (ensamble)** | **16,6 %** | **17,5 %** | **37.655** | **88.464** | **0,73** |

- **MAPE:** cuánto se equivoca el modelo, en porcentaje del precio. En la prueba la mitad de las viviendas tiene un error menor a 14,6 %, y el 67 % queda dentro de ±20 %.
- **MAE:** el error típico en dólares, unos USD 37.700.
- **RMSE:** castiga más los errores grandes. Sale alto porque unas pocas casas de más de un millón se subestiman mucho.
- **R²:** qué parte de la variación del precio explica el modelo.

Por tipo, en la prueba: departamentos 15,6 % y casas 20,6 %.

**Cómo se evaluó.** La validación cruzada (10 repeticiones × 10 folds) usó solo el entrenamiento. Las 186 viviendas de prueba se separaron al inicio y el modelo final se evaluó en ellas **una sola vez**, el 11/12/2026. Hay que declarar que esas 186 ya se habían usado una vez, el 2/12, para evaluar el primer modelo del grupo (28 %).

**Comparación estadística.** El modelo final tuvo menor MAPE que el Ridge en los 100 folds (Wilcoxon y t corregido de Nadeau y Bengio, p < 0,001). En MAE también gana (82 de 100 folds, p = 0,008). Frente a LightGBM solo gana en MAPE (97 de 100 folds); en MAE la diferencia no es significativa (p = 0,07). Se usó la corrección de Nadeau y Bengio porque los folds repetidos no son independientes.

Ridge tiene mejor RMSE y R² en la prueba porque falla menos en las pocas casas muy caras, aunque falla más en la vivienda típica. El modelo se eligió por MAPE, con la CV y antes de ver la prueba, porque el error relativo es lo que le importa a un comprador común.

## 3. ¿Por qué el error sigue alto?

La meta era 10 % y no se alcanzó. Estas son las razones que muestran los datos:

1. **El precio de oferta tiene mucho ruido.** Viviendas casi iguales (mismo tipo, a menos de 150 m, misma área, dormitorios y baños) se anuncian con un 14 % de diferencia en promedio. Cada vendedor pone el precio que quiere, y ningún modelo puede bajar mucho de ese nivel.
2. **Faltan datos importantes.** El área de construcción falta en el 32 % de la base original y en el 50 % de las viviendas nuevas de diciembre. Tampoco hay datos de acabados, estado, piso o vista, que son justo lo que hace que dos viviendas "iguales" cuesten distinto.
3. **Hay pocos datos para lo variado que es el mercado.** Son 1.585 viviendas, con precios de USD 29.000 a USD 4 millones. La curva de aprendizaje muestra que el error baja menos de un punto cada vez que se duplican los datos.
4. **Hay pocas casas caras.** Sobre USD 350.000 hay solo 15 viviendas de prueba y ahí el error sube a 32,5 %.
5. **Ajustar más el modelo no ayudó.** Con 34 variantes de regularización el error quedó entre 17,1 % y 17,2 %. Lo que falta es información, no ajuste.

## 4. Datos

### De dónde salen

Los datos salen del raspador propio del grupo (`quito_scraper/`), en capturas del 21/11 al 11/12 de 2026. La única excepción son 34 casas que se explican en las limitaciones.

| Portal | Entrenamiento | Prueba | Total |
|---|---:|---:|---:|
| Plusvalía | 703 | 83 | 786 |
| Geo Propiedades | 396 | 43 | 439 |
| iCasas | 220 | 25 | 245 |
| TuPropiedad | 37 | 27 | 64 |
| Doomos | 27 | 2 | 29 |
| Arrienda y Vende | 8 | 5 | 13 |
| VirtuxEstate | 4 | 1 | 5 |
| Pichincha Inmobiliario | 4 | 0 | 4 |

Las búsquedas usadas y el registro de cada corrida están en `config/`, `reports/search_queries.csv` y `reports/scraping_runs.csv`.

**Extracción responsable.** Una conexión por portal, pausas de 2 a 3 segundos, sin saltar bloqueos ni CAPTCHA. No se guardaron páginas completas, fotos ni datos de contacto, y los textos pasan por un filtro que quita teléfonos, correos y nombres de asesores (`modelado/src/anonimizar_textos.py`). El grupo reconoce que las corridas de noviembre no revisaron `robots.txt` y que algunos portales restringen la extracción automática. El repositorio es privado y los datos se usan solo para el curso.

### Qué entra

Solo casas y departamentos **en venta**, con precio total en **USD**. Se quitaron arriendos, terrenos, locales, proyectos con precio "desde" y edificios completos.

### Cuántos registros quedan en cada paso

| Paso | Viviendas |
|---|---:|
| Base del 30/11 (ya filtrada por venta, USD, tipo y zona) | 1.168 |
| Sin duplicados entre portales | 1.164 |
| + captura de Geo del 7/12 | 1.218 |
| + 333 viviendas nuevas de diciembre (solo entrenamiento) | 1.551 |
| + 34 casas de solo entrenamiento agregadas después del 7/12 (ver limitaciones) | **1.585** |

Del entrenamiento se quitaron además 14 viviendas (un edificio completo y 13 duplicados). Quedan 1.585 viviendas (736 casas y 849 departamentos): 1.399 de entrenamiento (1.385 usadas) y 186 de prueba. El detalle de cada paso está en `modelado/resultados/tablas/p1_conteos_por_filtro_y_fuente.csv` y en `data/training/correcciones_auditoria_2026-12-10/`.

### Duplicados

Un mismo inmueble suele aparecer en varios portales. Se tomó como la misma vivienda cuando coinciden tipo y dormitorios, precio a ±1 %, área a ±4 % y ubicación a menos de 250 m; se deja una sola copia. Los casos dudosos van siempre al mismo fold. Detalle en `docs/deduplication.md` y `modelado/src/regla_duplicados.py`.

### Faltantes y ceros

Un dato faltante queda vacío y nunca se confunde con cero. Por ejemplo, `parking_spaces = 0` quiere decir que el anuncio dice que no tiene parqueadero; vacío quiere decir que no lo dice.

### Diccionario de datos

`docs/diccionario_datos.csv` describe las 87 columnas: unidad, definición, tipo, si entra al modelo, faltantes y ceros.

**Archivo que usa el modelo:** `data/training/viviendas_norte_quito_v20261207b_paso9_tanda3.csv`.

## 5. Cómo se hizo el modelo

- **Objetivo:** `price_usd`, modelado en logaritmo. Las métricas se calculan siempre en dólares.
- **Partición:** las 186 viviendas de prueba se separaron antes de todo, por grupos y con semilla 202610.
- **Lo que no entra al modelo:** el precio, cualquier cosa calculada con el precio, URL, ids, portal y fecha. La lista está en `modelado/src/protocolo.py`.
- **Pipeline de scikit-learn:** imputación, logaritmo de áreas, escalado, one-hot y selección filter (`SelectKBest`), todo ajustado dentro de cada fold solo con su parte de entrenamiento (`modelado/src/modelo_persona2.py`).
- **Variables del texto:** 33 indicadores con vocabulario fijo (piscina, vista, remodelado, etc.) y TF-IDF del título y la descripción, sin cifras de precio.
- **Modelo final:** promedio de LightGBM, Ridge, Ridge sobre el texto y un modelo de viviendas comparables, mezclado 80/20 con un LightGBM simple.

La variable `vecinos_logm2` es el promedio del precio por m² de las 8 viviendas de **entrenamiento** más cercanas. Se calcula dentro de cada fold y sin la propia vivienda, así que no usa el precio que se quiere predecir.

## 6. Qué se probó

| Cambio | MAPE |
|---|---:|
| Primer modelo del grupo | 28,1 % |
| Ridge con logaritmos | 20,4 % |
| Ridge + Random Forest + LightGBM con texto | 18,7 % |
| Ensamble con comparables | 17,3 % |
| Correcciones con el texto de los anuncios | 17,2 % |
| Sin duplicados y mezcla 80/20 | 17,0 % |
| + 333 viviendas nuevas de diciembre | **16,6 %** |

No funcionaron: datos sintéticos, modelos separados por tipo, precio por m² como objetivo, más variables del texto y más regularización. Por eso el modelo final no usa datos sintéticos. El detalle está en `data/training/correcciones_auditoria_2026-12-10/LEEME.md`.

## 7. Estructura del repositorio

```
├── README.md
├── requirements.txt      dependencias para reproducir todo
├── quito_scraper/        raspador del grupo
├── captura/2026-12/      scripts de las capturas de diciembre
├── config/               portales, sectores y parámetros de captura
├── data/
│   ├── imports/          anuncios exportados de cada captura (textos anonimizados)
│   ├── training/         versiones del dataset (la final es ..._paso9_tanda3.csv)
│   └── quito.sqlite3     base de capturas
├── docs/                 diccionario, duplicados, geografía y limitaciones
├── modelado/
│   ├── src/              EDA, modelos y evaluación final
│   ├── resultados/       figuras, tablas y resultados finales
│   └── docs/             notas del dataset y del protocolo
├── reports/              reportes de la extracción
├── scripts/, resultados/ primer modelo del grupo (30/11), usado para comparar
├── logs/                 registro de solicitudes del raspador (sin contenido)
└── tests/                pruebas del raspador
```

`requirements-lock.txt` es el entorno del raspador de noviembre y se deja solo como registro; para reproducir se usa `requirements.txt`.

### Dónde está cada parte

| Parte | Dónde |
|---|---|
| EDA | `modelado/src/eda.py` y `modelado/resultados/figuras/eda_*.png` |
| Extracción de variables (texto) | `modelado/src/persona1_validacion.py` y `modelado/src/persona3_texto.py` |
| Selección filter | `SelectKBest` en `modelado/src/modelo_persona2.py` |
| Optimización de hiperparámetros | `modelado/resultados/figuras/p2_optimizacion_hiperparametros.png` |
| Curva de aprendizaje | `modelado/resultados/final/curva_aprendizaje_ensamble.png` |
| Comparación estadística | `modelado/resultados/final/comparacion_estadistica.csv` |
| t-SNE | `modelado/resultados/figuras/p2_tsne_rangos_precio.png` |
| Evaluación en la prueba | `modelado/resultados/final/metricas_prueba.json` y `prueba_*.png` |
| Importancia de variables | `modelado/resultados/final/importancia_permutacion.png` |

El t-SNE y la importancia de variables sirven para mirar los datos, no para probar nada: que se vean grupos no significa que existan, y que una variable sea importante no significa que cause el precio.

## 8. Cómo reproducir

Probado con Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Reconstruir el dataset final (unos segundos)
bash modelado/reproducir_dataset.sh

# 2. Modelo final en 5 folds (da 16,63 %)
python modelado/src/evaluar_final_correcciones.py \
  --csv data/training/viviendas_norte_quito_v20261207b_paso9_tanda3.csv \
  --db_textos modelado/resultados/privado/textos_paso9.sqlite3

# 3. CV 10×10, pruebas estadísticas y figuras (unos 12 minutos)
python modelado/src/evaluacion_final.py comparar
python modelado/src/figuras_prueba.py
```

Los pasos del EDA, el Ridge, la curva de aprendizaje y el t-SNE están en `modelado/docs/entrega_persona3.md`. Las pruebas del raspador se corren con `python -m pytest -q tests`.

## 9. Limitaciones

- Es precio de oferta, no de venta: el modelo aprende lo que piden los vendedores.
- Los datos cubren solo tres semanas y la mitad viene de Plusvalía, así que el modelo hereda sus sesgos.
- No sirve para otras zonas de Quito ni para los valles.
- Parte de los faltantes de la base de noviembre se completaron antes del modelado sin dejar marca (`data/training/2026-12-07-pame/viviendas_norte_quito_v20261207b_completado_paso1_corregido.csv`). Lo que se pudo verificar se corrigió con el texto de los anuncios; el resto sigue completado.
- Hay 34 casas de entrenamiento, agregadas después del 7/12, que no aparecen en ninguna base del raspador y cuyos valores siguen una plantilla (`data/training/correcciones_2026-12-10/altas_sin_verificar.csv`). No se pudo verificar de dónde salen. Solo se usan para entrenar, nunca para validar ni para la prueba, y quitarlas casi no cambia el resultado (17,33 % frente a 17,35 %).
- La prueba ya se había usado una vez con el primer modelo, así que el 17,5 % es la segunda consulta.
