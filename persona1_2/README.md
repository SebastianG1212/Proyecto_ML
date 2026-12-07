# Avances

## Lo que se hizo

**Persona 1: dataset**
- Revisión del maestro del equipo (1.168 viviendas): zona Norte de Quito (12 parroquias al norte de La Y), solo casas y departamentos en venta con precio en USD.
- Limpieza con reglas fijas: valores físicamente imposibles anulados, superficie recuperada del texto, 32 indicadores extraídos del texto y revisión de duplicados entre portales (−4 viviendas).
- Datos nuevos: 600 fichas de Geo capturadas respetando robots y términos; tras la misma limpieza y deduplicación entraron 54 viviendas nuevas al entrenamiento.
- Dataset final: `data/training/2026-12-07-pame/viviendas_norte_quito_v20261207b.csv`, con **1.218 viviendas** (1.032 de entrenamiento y 186 de prueba sin tocar) y su diccionario de datos.

**Persona 2: protocolo y primer modelo**
- Partición fija y validación cruzada repetida 10×10 por grupos (semilla 202610), con folds que se regeneran igual.
- EDA del entrenamiento, t-SNE, pipeline sin fuga (imputación, log de superficies, escalado, one-hot, selección filter, Ridge) y gráfica de optimización de hiperparámetros.
- Baseline de la mediana: 46,1 % de MAPE. Modelo anterior del equipo en los mismos folds: 28,1 %. **Primer modelo (Ridge): 20,35 %.**
- Diagnóstico de underfitting y overfitting comparando entrenamiento y validación: Ridge tiene sesgo alto; Random Forest y LightGBM, varianza alta.
- Mejoras probadas: texto completo como TF-IDF, stacking, precio por m², reglas de coherencia de unidades, datos artificiales (SMOTER, solo en entrenamiento) y variables de calidad extraídas del texto. **Mejor modelo: stacking con 18,68 %.**
- Evidencia del límite: viviendas comparables difieren un 23 % en su precio anunciado, y la curva de aprendizaje ya converge.
- Notebook ejecutado (`notebooks/Persona1_2_Norte_Quito.ipynb`), documentación del dataset (`docs/persona1_dataset.md`), guía de defensa (`docs/guia_defensa.md`) y entrega a Persona 3 (`docs/entrega_persona3.md`).

## Lo que falta hacer

**Persona 3 (Estefy)**
- Optimizar la segunda técnica con su gráfica de optimización (puede partir del Random Forest o LightGBM ya ajustados).
- Prueba estadística emparejada sobre los mismos 100 folds (Wilcoxon o t corregido de Nadeau-Bengio).
- Elegir el modelo, reentrenarlo con las 1.032 viviendas y evaluarlo una sola vez en las 186 de prueba (declarar que es la segunda consulta de esa prueba).
- Predicho frente a real, residuos, errores por segmento e importancia de variables por permutación.
- Discusión de sesgos, limitaciones y alcance de las conclusiones.

**Todo el equipo**
- Revisar y unir esta rama a `main`.
- Preparar la presentación y la defensa con la guía de defensa.

El orden para reproducir todo está en `docs/ejecucion.md`. Los folds, las predicciones individuales, los textos de anuncios y las tablas con identificadores por vivienda no se versionan (ver `.gitignore`).
