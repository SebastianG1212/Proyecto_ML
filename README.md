# Predicción del precio de oferta de viviendas en el norte de Quito

Proyecto final de Machine Learning (ML 202610).

| Integrante | Código |
|---|---|
| Estefania Solórzano | 00332809 |
| Pamela Barbosa | 00335579 |
| Sebastián Garzón | 00336703 |

> **Notebook principal (informe):** [Abrir en Google Colab](https://colab.research.google.com/drive/1RZ_pxjLGZiCYtYRveM2vvzju09Tu5hK1?usp=sharing)

## 1. Objetivo

Estimar el **precio de oferta** (el que pide el vendedor, no el de venta final) de casas y departamentos en el norte de Quito, con los datos de los portales inmobiliarios: áreas, dormitorios, baños, parqueaderos, ubicación, antigüedad y texto del anuncio.

La zona son 12 parroquias urbanas al norte de La Y. Los límites están en `config/sectors.yaml`.

## 2. Resultados

| Modelo | MAPE CV 10×10 | MAPE prueba | MAE prueba (USD) | RMSE prueba (USD) | R² prueba |
|---|---:|---:|---:|---:|---:|
| Baseline (mediana) | 48,7 % | 54,4 % | 90.009 | 173.770 | −0,05 |
| Ridge con selección filter | 19,1 % | 22,6 % | 37.258 | 70.374 | 0,83 |
| LightGBM | 18,1 % | 19,9 % | 38.928 | 91.456 | 0,71 |
| **Modelo final (ensamble)** | **16,6 %** | **17,5 %** | **37.655** | **88.464** | **0,73** |

- El modelo final se equivoca en promedio un 17,5 % del precio (unos USD 37.700). En departamentos el error es 15,6 % y en casas 20,6 %.
- La validación cruzada usó solo el entrenamiento. Las 186 viviendas de prueba se evaluaron **una sola vez** con el modelo final, el 11/12/2026. Esas mismas viviendas ya se habían usado una vez, el 2/12, con el primer modelo del grupo.
- **Comparación estadística:** el modelo final gana al Ridge en los 100 folds (Wilcoxon y t corregido de Nadeau y Bengio, p < 0,001). Frente a LightGBM gana en MAPE, pero en MAE la diferencia no es significativa (p = 0,07).
- Ridge tiene mejor RMSE y R² porque falla menos en las pocas casas muy caras. Se eligió el modelo por MAPE, antes de ver la prueba.

## 3. ¿Por qué el error sigue alto?

La meta era 10 % y no se alcanzó, por estas razones:

1. **El precio de oferta es muy variable.** Viviendas casi iguales se anuncian con un 14 % de diferencia en promedio.
2. **Faltan datos.** El área de construcción falta en muchos anuncios, y no hay datos de acabados, estado, piso o vista.
3. **Hay pocos datos.** Son 1.585 viviendas con precios de USD 29.000 a USD 4 millones. Duplicar los datos baja el error menos de un punto.
4. **Hay pocas casas caras.** Sobre USD 350.000 el error sube a 32,5 %.
5. **Ajustar más el modelo no ayudó.** 34 variantes de regularización dieron entre 17,1 % y 17,2 %.

## 4. Datos

- **Origen:** raspador propio del grupo (`quito_scraper/`), capturas del 21/11 al 11/12 de 2026 en 8 portales. Plusvalía aporta la mitad.
- **Qué entra:** solo casas y departamentos en venta con precio en USD.
- **Extracción responsable:** una conexión por portal, pausas de 2 a 3 segundos, sin saltar bloqueos. No se guardaron fotos ni datos de contacto, y los textos se anonimizaron (`modelado/src/anonimizar_textos.py`). Las corridas de noviembre no revisaron `robots.txt`. El repositorio es privado.
- **Duplicados:** se toma como la misma vivienda si coinciden tipo, dormitorios, precio (±1 %), área (±4 %) y ubicación (menos de 250 m). Ver `docs/deduplication.md`.
- **Faltantes:** un dato faltante queda vacío y nunca se confunde con cero.

| Paso | Viviendas |
|---|---:|
| Base del 30/11 (venta, USD, tipo y zona) | 1.168 |
| Sin duplicados entre portales | 1.164 |
| + captura de Geo del 7/12 | 1.218 |
| + 333 viviendas nuevas de diciembre (solo entrenamiento) | 1.551 |
| + 34 casas de solo entrenamiento sin verificar (ver limitaciones) | **1.585** |

El dataset final tiene 736 casas y 849 departamentos: 1.399 de entrenamiento (se usan 1.385; se excluyen 14 por duplicados o por ser un edificio completo) y 186 de prueba.

- **Dataset del modelo:** `data/training/viviendas_norte_quito_v20261207b_paso9_tanda3.csv`
- **Diccionario de datos (87 columnas):** `docs/diccionario_datos.csv`

## 5. Metodología

- Se predice el logaritmo de `price_usd`, pero las métricas se calculan en dólares.
- La prueba se separó antes de todo, por grupos, con semilla 202610.
- El precio y todo lo calculado con él, las URL, los ids y el portal no entran al modelo (`modelado/src/protocolo.py`).
- Todo el preprocesamiento (imputación, logaritmos, escalado, one-hot y selección filter con `SelectKBest`) va dentro de un pipeline de scikit-learn ajustado en cada fold (`modelado/src/modelo_persona2.py`).
- Del texto se sacan 33 indicadores (piscina, vista, remodelado, etc.) y un TF-IDF sin cifras de precio.
- **Modelo final:** promedio de LightGBM, Ridge, Ridge sobre el texto y un modelo de viviendas comparables, mezclado 80/20 con un LightGBM simple.

## 6. Qué se probó

| Cambio | MAPE |
|---|---:|
| Primer modelo del grupo | 28,1 % |
| Ridge con logaritmos | 20,4 % |
| Ridge + Random Forest + LightGBM con texto | 18,7 % |
| Ensamble con comparables | 17,3 % |
| Correcciones y sin duplicados | 17,0 % |
| + 333 viviendas nuevas | **16,6 %** |

No mejoraron: datos sintéticos, modelos separados por tipo, precio por m² como objetivo y más regularización.

## 7. Estructura y ubicación de cada parte

```
├── quito_scraper/   raspador
├── captura/         scripts de las capturas de diciembre
├── config/          portales y sectores
├── data/            capturas y versiones del dataset
├── docs/            diccionario y documentación de los datos
├── modelado/        código (src/) y resultados del modelo
├── reports/         reportes de la extracción
├── scripts/         primer modelo del grupo (para comparar)
└── tests/           pruebas del raspador
```

| Parte | Dónde |
|---|---|
| EDA | `modelado/src/eda.py`, `modelado/resultados/figuras/eda_*.png` |
| Extracción de variables | `modelado/src/persona1_validacion.py`, `modelado/src/persona3_texto.py` |
| Selección filter | `modelado/src/modelo_persona2.py` |
| Optimización de hiperparámetros | `modelado/resultados/figuras/p2_optimizacion_hiperparametros.png` |
| Curva de aprendizaje | `modelado/resultados/final/curva_aprendizaje_ensamble.png` |
| Comparación estadística | `modelado/resultados/final/comparacion_estadistica.csv` |
| t-SNE | `modelado/resultados/figuras/p2_tsne_rangos_precio.png` |
| Evaluación en la prueba | `modelado/resultados/final/metricas_prueba.json` |
| Importancia de variables | `modelado/resultados/final/importancia_permutacion.png` |

## 8. Cómo reproducir

Con Python 3.13 (usar `requirements.txt`, no `requirements-lock.txt`):

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

bash modelado/reproducir_dataset.sh    # reconstruye el dataset final

python modelado/src/evaluar_final_correcciones.py \
  --csv data/training/viviendas_norte_quito_v20261207b_paso9_tanda3.csv \
  --db_textos modelado/resultados/privado/textos_paso9.sqlite3     # modelo final, 16,63 %

python modelado/src/evaluacion_final.py comparar    # CV 10×10 y pruebas estadísticas (~12 min)
python modelado/src/figuras_prueba.py               # figuras
```

El resto de pasos (EDA, Ridge, curva de aprendizaje y t-SNE) está en `modelado/docs/entrega_persona3.md`.

## 9. Limitaciones

- Es precio de oferta, no de venta.
- Los datos cubren tres semanas y la mitad viene de Plusvalía.
- No sirve para otras zonas de Quito.
- Algunos faltantes de la base de noviembre se completaron antes del modelado sin dejar marca (`data/training/2026-12-07-pame/viviendas_norte_quito_v20261207b_completado_paso1_corregido.csv`).
- Hay 34 casas de entrenamiento que no aparecen en las capturas del raspador y no se pudieron verificar (`data/training/correcciones_2026-12-10/altas_sin_verificar.csv`). Solo entrenan, y quitarlas casi no cambia el error (17,33 % frente a 17,35 %).
- La prueba ya se había usado una vez con el primer modelo.
