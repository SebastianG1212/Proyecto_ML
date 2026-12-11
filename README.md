# Predicción del precio de oferta de viviendas en el norte de Quito

Proyecto final de Machine Learning.

**Integrantes**

| Nombre | Código |
|---|---|
| Estefania Solórzano | 00332809 |
| Pamela Barbosa | 00335579 |
| Sebastián Garzón | pendiente |

> **Notebook principal (informe):** [Abrir en Google Colab](https://colab.research.google.com/drive/1RZ_pxjLGZiCYtYRveM2vvzju09Tu5hK1?usp=sharing)

## 1. De qué se trata

El proyecto estima el **precio de oferta** de casas y departamentos en venta en el norte de Quito a partir de lo que publican los portales inmobiliarios (áreas, dormitorios, baños, parqueaderos, ubicación, antigüedad, texto del anuncio, etc.). Comprar vivienda es la decisión económica más grande para la mayoría de familias y en Quito no hay datos públicos de precios de cierre, así que los anuncios son casi la única referencia que tiene alguien para saber si un precio es razonable.

Hay que tener claro desde el inicio que se predice el precio **publicado**, no el precio al que finalmente se vende la vivienda. No es un avalúo.

**Zona.** Se tomó como "norte de Quito" las viviendas al norte del paralelo de La Y, en 12 parroquias urbanas (Carcelén, Cochapamba, Comité del Pueblo, Cotocollao, El Condado, Iñaquito, Jipijapa, Kennedy, La Concepción, Ponceano, Rumipamba y San Isidro del Inca). Quedan fuera Calderón, los valles, el Centro y el Sur. La definición geográfica está en `config/sectors.yaml` y `docs/geography_sources.md`.

## 2. Resultados en corto

| Modelo | MAPE CV 10×10 | MAPE prueba | MAE prueba (USD) | RMSE prueba (USD) | R² prueba |
|---|---:|---:|---:|---:|---:|
| Baseline (mediana del entrenamiento) | 48,7 % | 54,4 % | 90.009 | 173.770 | −0,05 |
| Ridge con selección filter | 19,1 % | 22,6 % | 37.258 | 70.374 | 0,83 |
| LightGBM | 18,1 % | 19,9 % | 38.928 | 91.456 | 0,71 |
| **Modelo final (ensamble)** | **16,6 %** | **17,5 %** | **37.655** | **88.464** | **0,73** |

- **MAPE**: error porcentual absoluto medio. Un 17,5 % quiere decir que, en promedio, el modelo se equivoca en un 17,5 % del precio anunciado. La mitad de las viviendas de prueba tiene un error menor a 14,6 % (MdAPE) y el 67 % queda dentro de ±20 %.
- **MAE**: error típico en dólares, unos USD 37.700 por vivienda.
- **RMSE**: penaliza más los errores grandes. Es alto porque unas pocas casas de más de un millón de dólares se subestiman mucho.
- **R²**: proporción de la variación del precio que explica el modelo (0,73).

Por tipo, en la prueba: departamentos 15,6 % de MAPE y casas 20,6 %.

La CV 10×10 se hizo solo con el entrenamiento. La prueba (186 viviendas) se separó antes de todo y el modelo final se evaluó en ella **una sola vez**, el 11/12/2026. Un detalle que hay que declarar: esas mismas 186 viviendas se usaron una vez antes, el 2/12, para evaluar el primer modelo del grupo (28 % de MAPE). Después de eso no se usaron para ninguna decisión.

**Comparación estadística.** En los 100 folds de la CV 10×10 el modelo final tuvo menor MAPE que el Ridge en los 100 (diferencia media −2,46 puntos; Wilcoxon p < 0,001; t corregido de Nadeau y Bengio p < 0,001). En MAE en dólares también gana (82 de 100 folds, t corregido p = 0,008). Frente a LightGBM solo, gana en MAPE (97 de 100 folds), pero en MAE la diferencia no es significativa con el t corregido (p = 0,07). Los folds repetidos no son independientes, por eso además del Wilcoxon se usó la corrección de Nadeau y Bengio. Un valor p bajo solo dice que la diferencia es estable entre particiones, no explica por qué.

Una observación: Ridge tiene mejor RMSE y R² en la prueba que el modelo final. Esto pasa porque se equivoca menos en las pocas casas muy caras, aunque en la vivienda típica falla más. El modelo se eligió por MAPE porque el error relativo es lo que importa para un comprador común, y esa decisión se tomó con la CV, antes de ver la prueba.

## 3. ¿Por qué el error sigue alto?

La meta era llegar a 10 % y no se logró. Durante varias semanas se probó casi todo lo razonable (ver la sección 6). Estas son las razones que los datos muestran:

1. **El precio de oferta tiene mucho ruido propio.** Se buscaron pares de viviendas casi gemelas: mismo tipo, a menos de 150 m, área a ±5 %, mismos dormitorios y baños, antigüedad a ±3 años. Sus precios publicados difieren un 10 % en la mediana y un 14 % en promedio. Si dos viviendas iguales se anuncian con un 14 % de diferencia, ningún modelo con estas variables puede bajar mucho de ese nivel. Con un criterio un poco más amplio (mismo sector, tipo y dormitorios, área a ±5 %) la diferencia sube a 23 %. Además es precio de oferta: cada vendedor pone el precio que quiere, y muchos lo inflan pensando en negociar.
2. **Faltan datos clave en muchos anuncios.** El área de construcción es la variable más importante, y muchos portales no la publican. En la base original faltaba en el 32 % de las viviendas y en las 333 viviendas nuevas de diciembre falta en el 50 % (iCasas casi nunca la publica). En 457 viviendas (29 %) hubo que usar el "área total" del portal, que a veces es el terreno y a veces la construcción. Tampoco hay información de acabados, estado real, piso, vista o calidad del barrio, que son justamente las cosas que hacen que dos viviendas "iguales" cuesten distinto.
3. **El dataset es pequeño para lo heterogéneo que es.** Son 1.585 viviendas, con precios desde USD 29.000 hasta USD 4 millones, casas y departamentos mezclados y 19 sectores. La curva de aprendizaje muestra que el error de validación baja menos de un punto cada vez que se duplica la cantidad de datos. Para llegar a 10 % por esta vía se necesitarían muchísimas más viviendas de las que existen publicadas en la zona.
4. **Las casas caras son pocas.** En la prueba hay solo 15 viviendas de más de USD 350.000 y ahí el MAPE sube a 32,5 % (el modelo las subestima en promedio un 19 %). En el otro extremo, las de menos de USD 90.000 se sobreestiman un 12 %. Es la típica regresión hacia la media cuando hay pocos ejemplos en los extremos.
5. **Más complejidad no ayudó.** El ensamble tiene 8 % de error en entrenamiento y 17 % en validación. Hay sobreajuste, pero al regularizar (menos hojas, más muestras mínimas, L1/L2, submuestreo, menos árboles) el error de validación no baja: queda entre 17,1 % y 17,2 % con 34 variantes distintas. Es decir, el modelo ya está en una meseta y lo que falta es información, no ajuste.

## 4. Datos

### Procedencia

Todo el dataset sale del raspador propio del grupo (`quito_scraper/`). Las capturas se hicieron en siete fechas:

| Fecha de captura | Viviendas en el dataset final |
|---|---:|
| 21/11/2026 | 283 |
| 25/11/2026 | 201 |
| 30/11/2026 | 680 |
| 07/12/2026 | 54 |
| 09–10/12/2026 | 157 |
| 11/12/2026 | 210 |

| Portal | URL de búsqueda (ejemplo) | Entrenamiento | Prueba | Total |
|---|---|---:|---:|---:|
| Plusvalía | plusvalia.com/venta/departamentos/pichincha/quito/ponceano | 703 | 83 | 786 |
| Geo Propiedades | geopropiedadesecuador.com/propiedades/quito | 396 | 43 | 439 |
| iCasas | icasas.ec/venta/casas/quito/norte-quito | 220 | 25 | 245 |
| TuPropiedad | tupropiedad.ec/mas-propiedades/departamentos-de-venta-en-el-norte-de-quito | 37 | 27 | 64 |
| Doomos | doomos.com.ec/inmuebles/quito/zona/el-condado | 27 | 2 | 29 |
| Arrienda y Vende | arriendayvende.com/busqueda-avanzada | 8 | 5 | 13 |
| VirtuxEstate | virtuxestate.com/status/en-venta | 4 | 1 | 5 |
| Pichincha Inmobiliario | bienesinmuebles.pichincha.com/propiedades | 4 | 0 | 4 |

Las consultas, la configuración de cada portal y los registros de cada corrida están en `config/sources.yaml`, `config/scraping.yaml`, `reports/search_queries.csv` y `reports/scraping_runs.csv`.

**Extracción responsable.** Se usó una sola conexión por portal, con pausas de 2 a 3 segundos y sin evadir bloqueos ni CAPTCHA (cuando Plusvalía respondió con un desafío de acceso, se detuvo la captura). Una limitación que el grupo reconoce: las corridas de noviembre quedaron registradas con `robots_policy=ignore`, y los términos de Plusvalía, iCasas y Doomos restringen la extracción automatizada. Las capturas de diciembre sí revisaron `robots.txt`. No se guardó HTML completo, fotos ni datos de contacto. Los textos de anuncios pasan por un filtro que quita teléfonos, correos y nombres de asesores (`modelado/src/anonimizar_textos.py`). El repositorio es privado y los datos se usan solo para el curso.

### Criterios de inclusión

Solo casas y departamentos **en venta** con precio total identificable en **USD**. Se excluyeron arriendos, terrenos, locales, proyectos con precio "desde", precios por m² y edificios completos. El tipo de inmueble y la operación salen de la ficha del portal; los casos dudosos quedaron en `data/training/2026-11-30-remediado/auditoria/cuarentena.csv` y `casos_prioritarios.csv`.

### Registros antes y después de cada filtro

Base de noviembre (detalle en `modelado/resultados/tablas/p1_conteos_por_filtro_y_fuente.csv`):

| Paso | Viviendas |
|---|---:|
| Maestro del 30/11 (ya filtrado por venta, USD, tipo y zona) | 1.168 |
| Sin duplicados exactos de URL o id del portal | 1.168 |
| Sin duplicados probables entre portales (3 pares) ni ambiguos que crucen entrenamiento y prueba (1) | 1.164 |
| + captura de Geo del 7/12 (600 fichas → 375 en venta con USD → 184 en la zona → 54 nuevas tras deduplicar) | 1.218 |

Tandas de diciembre (detalle en `data/training/correcciones_auditoria_2026-12-10/registro_*.csv`):

| Tanda | Anuncios en la zona | Quitados (duplicados o sin área/dormitorios) | Viviendas nuevas |
|---|---:|---:|---:|
| 10/12 | 148 | 89 | 59 |
| 10/12 b | 203 | 84 | 119 |
| Casas "en revisión" de sectores enteramente al norte | 72 | 21 | 51 |
| 11/12 (+ casas en revisión) | 202 | 98 | 104 |
| **Total nuevas (solo entrenamiento)** | | | **333** |

Después se quitaron del entrenamiento 14 viviendas: un edificio completo y 13 duplicados entre portales (`excluidas.csv`). **Dataset final: 1.585 viviendas** (736 casas y 849 departamentos), de las cuales 1.399 son de entrenamiento (1.385 usadas) y 186 de prueba.

### Duplicados

Un mismo inmueble aparece muchas veces en varios portales o con distintas URL. Se resolvió en tres niveles (detalle en `docs/deduplication.md` y `modelado/src/regla_duplicados.py`):

1. Identidad exacta por URL canónica o id del portal.
2. Mismo tipo y dormitorios, precio a ±1 %, área principal a ±4 % y pines a menos de 250 m: se consideran la misma vivienda y se deja una sola copia (si una copia estaba en prueba, se quitaba la de entrenamiento).
3. Casos ambiguos: se conservan, pero comparten `cv_group`, así que siempre caen en el mismo fold.

### Faltantes y ceros

En el CSV un faltante es una celda vacía (`NaN`) y nunca se confunde con cero. Por ejemplo, `parking_spaces = 0` (7 viviendas) significa que el anuncio dice que no tiene parqueadero, y vacío (7 %) significa que no lo dice. En las amenidades (piscina, ascensor, etc.) "no mencionado" queda como `NaN`, distinto de "no tiene". En `land_m2` el 0 se usa para departamentos, que no tienen terreno propio. El porcentaje de faltantes y de ceros de cada columna está en el diccionario.

### Diccionario de datos

`docs/diccionario_datos.csv` describe las 87 columnas del dataset final: unidad, definición, tipo, si es predictor o solo de auditoría, faltantes y ceros. Se regenera con `python modelado/src/diccionario_final.py`.

**El archivo que usa el modelo es** `data/training/viviendas_norte_quito_v20261207b_paso9_tanda3.csv`.

## 5. Metodología

- **Variable objetivo:** `price_usd`. Se modela en logaritmo y las métricas se calculan siempre en dólares, en la escala original.
- **Partición:** la prueba de 186 viviendas se separó antes de cualquier transformación o selección de modelos, por grupos (`split_group`), con semilla 202610. Las 333 viviendas nuevas de diciembre solo entran al entrenamiento.
- **Variables que no entran al modelo:** el precio, cualquier cosa calculada con el precio (como el precio por m²), URL, ids, portal, fecha de captura y partición. `protocolo.py` tiene la lista y un `assert` lo comprueba.
- **Pipelines de scikit-learn:** imputación (mediana con indicador de faltante), logaritmo de áreas, escalado, one-hot de sector, parroquia y tipo, y `SelectKBest(f_regression)` como selección tipo filter, todo dentro de un `Pipeline` que se ajusta en cada fold solo con su parte de entrenamiento (`modelado/src/modelo_persona2.py`).
- **Extracción de variables del texto:** 33 indicadores con vocabulario fijo (piscina, vista, remodelado, etc.) y TF-IDF del título y la descripción, sin cifras de precio.
- **Validación cruzada:** repetida por grupos, 10 repeticiones × 10 folds. Las viviendas que pueden ser la misma comparten fold.
- **Modelos comparados:** baseline de la mediana, Ridge con filtro, Random Forest, LightGBM y el ensamble final.
- **Modelo final:** promedio en escala logarítmica de varios modelos: LightGBM y Ridge sobre las variables tabulares, Ridge sobre TF-IDF del texto, y un modelo de comparables (kernel ridge sobre similitud de ubicación, áreas y texto). Al final se mezcla 80/20 con un LightGBM simple.

Un punto que hay que poder justificar en la defensa: el pipeline tiene una variable `vecinos_logm2`, que es el promedio del log(precio/m²) de las 8 viviendas de **entrenamiento** más cercanas del mismo tipo. Se calcula dentro de cada fold y deja fuera la propia vivienda (leave-one-out), así que no usa el precio de la vivienda que se predice. Es una forma de codificar la ubicación con el mercado de alrededor, no el precio por m² de la propia vivienda.

## 6. Qué se probó

El detalle de cada ronda, con sus cifras, está en `data/training/correcciones_auditoria_2026-12-10/LEEME.md` y en `modelado/docs/`. En resumen:

| Cambio | MAPE |
|---|---:|
| Primer modelo del grupo (mismos folds) | 28,1 % |
| Ridge con log de áreas y log del precio | 20,4 % |
| Stacking Ridge + RF + LightGBM con texto TF-IDF | 18,7 % |
| Ensamble con comparables (5 folds) | 17,3 % |
| Correcciones de casas y departamentos con el texto del anuncio | 17,2 % |
| Auditoría del texto, sin duplicados, mezcla 80/20 | 17,0 % |
| + 333 viviendas reales nuevas de diciembre (solo entrenamiento) | **16,6 %** |

También se probaron cosas que no funcionaron: datos sintéticos (SMOTER e interpolación entre vecinos, solo dentro del entrenamiento), modelos separados por tipo, Yeo-Johnson, precio por m² como objetivo, más variables extraídas del texto, restricciones de árboles y regularización. Ninguna mejoró de forma estable, así que el modelo final usa solo datos reales.

## 7. Estructura del repositorio

```
├── README.md
├── requirements.txt
├── quito_scraper/        raspador: descubrimiento, captura, normalización, validación territorial, deduplicación
├── captura/2026-12/      scripts de las capturas de diciembre
├── config/               portales, sectores, hitos geográficos y parámetros de captura
├── data/
│   ├── imports/          anuncios exportados de cada captura (textos ya anonimizados)
│   ├── training/         dataset por versiones; el final es viviendas_norte_quito_v20261207b_paso9_tanda3.csv
│   └── quito.sqlite3     base de capturas del raspador
├── docs/                 diccionario de datos, deduplicación, geografía, metodología y limitaciones
├── modelado/
│   ├── src/              EDA, pipelines, modelos, correcciones y evaluación final
│   ├── resultados/       figuras, tablas y resultados finales
│   └── docs/             documentación del dataset y del protocolo de evaluación
├── reports/              reportes de la extracción (cobertura, embudo, faltantes, duplicados)
├── scripts/              código del primer modelo del grupo (se usa para compararlo en los mismos folds)
├── resultados/           resultados del primer modelo (30/11)
└── tests/                pruebas del raspador
```

### Dónde está cada parte del proyecto

| Ítem | Dónde |
|---|---|
| EDA | `modelado/src/eda.py`, `modelado/resultados/figuras/eda_*.png`, `modelado/resultados/tablas/eda_*.csv` y `p1_*.csv` |
| Feature extraction (texto) | `modelado/src/persona1_validacion.py` (indicadores), `modelado/src/persona3_texto.py` (TF-IDF) |
| Feature selection (filter) | `SelectKBest(f_regression)` en `modelado/src/modelo_persona2.py`; resultados en `p2_seleccion_filter_variables.csv` |
| Optimización de hiperparámetros con CV repetida | `modelado/resultados/figuras/p2_optimizacion_hiperparametros.png` (alpha del Ridge, 10×10) y `p2_gridsearch_*.csv`; barrido del ensamble en `data/training/correcciones_auditoria_2026-12-10/barrido/` |
| Curva de aprendizaje | `modelado/resultados/figuras/p2_curva_aprendizaje.png` (Ridge) y `modelado/resultados/final/curva_aprendizaje_ensamble.png` |
| Comparación estadística | `modelado/resultados/final/comparacion_estadistica.csv`, `cv_metricas_por_fold.csv`, `cv_comparacion_modelos.png` |
| Pipelines | `modelado/src/modelo_persona2.py`, `modelado/src/persona2_diagnostico_ajuste.py` |
| t-SNE | `modelado/resultados/figuras/p2_tsne_rangos_precio.png` |
| Evaluación en la prueba | `modelado/resultados/final/metricas_prueba.json`, `prueba_*.png`, `prueba_error_por_rango.csv` |
| Importancia de variables | `modelado/resultados/final/importancia_permutacion.png` |

Sobre el t-SNE: sirve solo para mirar. Conserva vecindades locales y la forma cambia con la perplexity y la semilla; que se vean grupos no prueba que existan ni que el precio sea predecible. Eso solo lo mide la validación cruzada. Lo mismo con la importancia por permutación: dice qué variables usa el modelo (sobre todo las áreas, los parqueaderos y la antigüedad), no que causen el precio.

## 8. Cómo reproducir

Probado en Linux y Windows con Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Dataset final y textos (sin conexión, unos segundos)
bash modelado/reproducir_dataset.sh

# Modelo final en 5 folds (16,63 %)
python modelado/src/evaluar_final_correcciones.py \
  --csv data/training/viviendas_norte_quito_v20261207b_paso9_tanda3.csv \
  --db_textos modelado/resultados/privado/textos_paso9.sqlite3

# CV 10×10, pruebas estadísticas y figuras (~12 min con 4 núcleos)
python modelado/src/evaluacion_final.py comparar
python modelado/src/figuras_prueba.py
```

El EDA, el Ridge, la optimización, la curva de aprendizaje y el t-SNE se regeneran con los scripts listados en `modelado/docs/entrega_persona3.md` (sección "Cómo reproducir todo"). La extracción se repite con `python -m quito_scraper all --online` (ver `config/scraping.yaml`) y las capturas de diciembre con los scripts de `captura/2026-12/`. Las cifras de la prueba se calcularon antes de anonimizar los textos de 165 anuncios; al volver a correr la CV, el MAPE del modelo final cambia de 16,632 % a 16,624 %.

## 9. Limitaciones

- Es precio de oferta, no de cierre. El modelo aprende lo que piden los vendedores.
- Los datos son de una ventana corta (21/11 al 11/12 de 2026) y Plusvalía aporta la mitad de las viviendas, así que el modelo hereda sus sesgos (qué tipo de vivienda se publica ahí y cómo).
- No sirve para otras zonas de Quito ni para los valles: no vio ningún dato de allá.
- Parte de los faltantes de la base de noviembre (área construida, antigüedad, alícuota, baños, coordenadas) se completaron antes del modelado en una versión intermedia del dataset (`..._completado_paso1_corregido.csv`), sin dejar indicador. Después se corrigió con el texto real de los anuncios todo lo que se pudo verificar, pero el resto sigue completado. Cuando se probó devolver esos valores a vacío, el error subió (17,14–17,40 %).
- La prueba ya se había consultado una vez con el primer modelo (2/12); el resultado de 17,5 % es la segunda consulta y se reporta como tal.

## 10. Uso de herramientas de IA

Este proyecto usó **Claude (Anthropic)** como asistente para escribir código. Se usó para el código de `modelado/src/` (protocolo de evaluación, EDA, pipelines, modelos, correcciones de datos, integración de anuncios nuevos, comparación estadística y figuras), para los scripts de las capturas de diciembre (`captura/2026-12/`) y como apoyo en la redacción de la documentación. Siguiendo la guía del curso, cada script tiene al inicio un comentario con el prompt que se usó. Cuando el prompt original no se guardó palabra por palabra, el comentario dice "resumen del pedido".

El código del primer modelo (`scripts/`) se generó con un asistente de IA a partir del prompt que está en `docs/uso_ia/prompt_primer_modelo.md`. La auditoría del corte del 30 de noviembre y el prompt que se usó para la sesión siguiente están en `docs/uso_ia/auditoria_y_prompt_corte_30nov.md`.

El grupo revisó, ejecutó y validó todo el código y todas las cifras. Las decisiones de diseño (zona de estudio, reglas de limpieza y de duplicados, protocolo de validación, elección del modelo) fueron del grupo, que es responsable de los resultados.

## 11. Referencias

[1] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.

[2] G. Ke *et al.*, "LightGBM: A highly efficient gradient boosting decision tree," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 30, 2017, pp. 3146–3154.

[3] A. E. Hoerl and R. W. Kennard, "Ridge regression: Biased estimation for nonorthogonal problems," *Technometrics*, vol. 12, no. 1, pp. 55–67, 1970.

[4] L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001.

[5] L. van der Maaten and G. Hinton, "Visualizing data using t-SNE," *J. Mach. Learn. Res.*, vol. 9, pp. 2579–2605, 2008.

[6] C. Nadeau and Y. Bengio, "Inference for the generalization error," *Mach. Learn.*, vol. 52, no. 3, pp. 239–281, 2003.

[7] F. Wilcoxon, "Individual comparisons by ranking methods," *Biometrics Bull.*, vol. 1, no. 6, pp. 80–83, 1945.

[8] R. R. Bouckaert and E. Frank, "Evaluating the replicability of significance tests for comparing learning algorithms," in *Proc. Pacific-Asia Conf. Knowl. Discovery Data Mining (PAKDD)*, 2004, pp. 3–12.

[9] T. Hastie, R. Tibshirani, and J. Friedman, *The Elements of Statistical Learning: Data Mining, Inference, and Prediction*, 2nd ed. New York, NY, USA: Springer, 2009.

[10] G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval," *Inf. Process. Manage.*, vol. 24, no. 5, pp. 513–523, 1988.

[11] D. Micci-Barreca, "A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems," *ACM SIGKDD Explor. Newsl.*, vol. 3, no. 1, pp. 27–32, 2001.

[12] L. Torgo, R. P. Ribeiro, B. Pfahringer, and P. Branco, "SMOTE for regression," in *Proc. Portuguese Conf. Artif. Intell. (EPIA)*, 2013, pp. 378–389.

[13] I.-K. Yeo and R. A. Johnson, "A new family of power transformations to improve normality or symmetry," *Biometrika*, vol. 87, no. 4, pp. 954–959, 2000.

[14] W. McKinney, "Data structures for statistical computing in Python," in *Proc. 9th Python Sci. Conf. (SciPy)*, 2010, pp. 56–61.

[15] C. R. Harris *et al.*, "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020.

[16] P. Virtanen *et al.*, "SciPy 1.0: Fundamental algorithms for scientific computing in Python," *Nature Methods*, vol. 17, pp. 261–272, 2020.

[17] J. D. Hunter, "Matplotlib: A 2D graphics environment," *Comput. Sci. Eng.*, vol. 9, no. 3, pp. 90–95, 2007.

[18] Anthropic, "Claude," asistente de IA, 2026. [En línea]. Disponible: https://claude.ai
