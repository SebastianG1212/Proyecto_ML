# Modelado

Aquí está todo lo que va desde el dataset limpio hasta las métricas finales. Los scripts se corren siempre desde la raíz del repositorio.

## Carpetas

| Carpeta | Qué tiene |
|---|---|
| `src/` | Código: protocolo común, EDA, modelos, correcciones de datos, integración de anuncios nuevos y evaluación final |
| `resultados/figuras/` | Figuras del EDA, t-SNE, optimización de `alpha` (Ridge) y curva de aprendizaje del Ridge |
| `resultados/tablas/` | Tablas de cada ronda de experimentos (métricas por fold, búsquedas, diagnósticos) |
| `resultados/final/` | Resultado final: CV 10×10, prueba estadística, métricas en la prueba y sus figuras |
| `resultados/privado/` | No se versiona. Textos de anuncios, folds y predicciones individuales |
| `docs/` | Documentación del dataset (`persona1_dataset.md`) y del protocolo de evaluación (`entrega_persona3.md`) |
| `notebooks/` | Notebook de avance con el EDA y los primeros modelos |

## Scripts principales

| Script | Para qué sirve |
|---|---|
| `src/protocolo.py` | Ruta del dataset, lista de predictores, columnas que nunca entran al modelo, folds y métricas en USD |
| `src/modelo_persona2.py` | Pipelines de scikit-learn: imputación, log de áreas, escalado, one-hot, `SelectKBest` (filtro) y Ridge |
| `src/eda.py` | Tablas y figuras del análisis exploratorio |
| `src/persona2_modelado.py` | Baseline, Ridge con búsqueda de `alpha` en CV 10×10, curva de aprendizaje y t-SNE |
| `src/persona2_diagnostico_ajuste.py` | Random Forest, LightGBM y diagnóstico de sobreajuste (entrenamiento vs. validación) |
| `src/persona3_*.py`, `src/evaluar_calibracion_mape.py` | Componentes del ensamble final (texto TF-IDF y comparables) |
| `src/aplicar_correcciones_v2.py`, `src/auditoria_construir_correcciones.py` | Correcciones de datos tomadas del texto de cada anuncio |
| `src/regla_duplicados.py` | Regla de duplicados entre portales |
| `src/integrar_nuevos_anuncios.py` | Integra las capturas de diciembre (deduplica contra entrenamiento, prueba y tandas previas) |
| `src/evaluar_final_correcciones.py` | MAPE del modelo final en 5 folds (la cifra de 16,63 %) |
| `src/evaluacion_final.py` | CV 10×10 de los cuatro modelos, Wilcoxon y t corregido, y evaluación única en la prueba |
| `src/figuras_prueba.py` | Predicho vs. real, residuos, error por rango e importancia por permutación |
| `src/diccionario_final.py` | Regenera `docs/diccionario_datos.csv` con faltantes y ceros del dataset final |
| `src/anonimizar_textos.py` | Quita nombres de asesores, teléfonos y correos de los textos de anuncios |

## Orden para reproducir el resultado final

```bash
bash modelado/reproducir_dataset.sh                       # reconstruye el paso 9 y la copia de textos (unos segundos)
python modelado/src/evaluar_final_correcciones.py \
  --csv data/training/viviendas_norte_quito_v20261207b_paso9_tanda3.csv \
  --db_textos modelado/resultados/privado/textos_paso9.sqlite3   # 16,63 % en 5 folds (~25 s)
python modelado/src/evaluacion_final.py comparar           # CV 10×10 y pruebas estadísticas (~12 min con 4 núcleos)
python modelado/src/evaluacion_final.py prueba             # evaluación en la prueba (ya se hizo una vez; ver README raíz)
python modelado/src/figuras_prueba.py
python modelado/src/figura_curva_ensamble.py
```

El historial completo de correcciones y rondas (pasos 3 a 9) está en `data/training/correcciones_auditoria_2026-12-10/LEEME.md`.
