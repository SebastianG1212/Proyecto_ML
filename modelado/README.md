# Modelado

Código y resultados del modelo, desde el dataset limpio hasta las métricas finales. Los scripts se corren desde la raíz del repositorio.

## Carpetas

| Carpeta | Contenido |
|---|---|
| `src/` | Código: protocolo, EDA, modelos, correcciones y evaluación final |
| `resultados/figuras/`, `resultados/tablas/` | Figuras y tablas del EDA y de cada ronda de experimentos |
| `resultados/final/` | CV 10×10, comparación estadística y evaluación en la prueba |
| `resultados/privado/` | No se sube al repositorio (textos de anuncios y predicciones individuales) |
| `docs/` | Notas del dataset y del protocolo de evaluación |
| `notebooks/` | Notebook de avance (EDA y primeros modelos) |

## Scripts principales

| Script | Para qué sirve |
|---|---|
| `src/protocolo.py` | Dataset, predictores, columnas excluidas, folds y métricas |
| `src/modelo_persona2.py` | Pipeline de scikit-learn con selección filter y Ridge |
| `src/eda.py` | Análisis exploratorio |
| `src/persona2_modelado.py` | Baseline, Ridge, optimización, curva de aprendizaje y t-SNE |
| `src/evaluar_final_correcciones.py` | Modelo final en 5 folds (16,63 %) |
| `src/evaluacion_final.py` | CV 10×10, pruebas estadísticas y evaluación en la prueba |
| `src/figuras_prueba.py` | Figuras de la evaluación final |
| `src/diccionario_final.py` | Regenera el diccionario de datos |
| `src/anonimizar_textos.py` | Quita nombres, teléfonos y correos de los textos |

## Reproducir el resultado final

```bash
bash modelado/reproducir_dataset.sh
python modelado/src/evaluar_final_correcciones.py \
  --csv data/training/viviendas_norte_quito_v20261207b_paso9_tanda3.csv \
  --db_textos modelado/resultados/privado/textos_paso9.sqlite3
python modelado/src/evaluacion_final.py comparar
python modelado/src/figuras_prueba.py
python modelado/src/figura_curva_ensamble.py
```

`python modelado/src/evaluacion_final.py prueba` evalúa en la prueba; ya se hizo una vez y no debe repetirse para tomar decisiones.

El historial de correcciones está en `data/training/correcciones_auditoria_2026-12-10/LEEME.md`.
