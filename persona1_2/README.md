# Persona 1 y Persona 2: entrega de Pamela Barbosa (7 dic 2026)

Esta carpeta es nueva. **No modifica** el avance original del equipo (`quito_scraper/`, `scripts/`, `notebooks/modelo_precios_quito.ipynb`, `resultados/modelo_2026-11-30/`, `data/training/2026-11-30-remediado/`).

## Qué abrir

1. `notebooks/Persona1_2_Norte_Quito.ipynb`: informe ejecutado de Persona 1 y 2 (EDA, t-SNE, pipeline, optimización, curva de aprendizaje, diagnóstico y entrega).
2. `docs/persona1_dataset.md`: procedencia, zona, reglas, duplicados y conteos.
3. `docs/entrega_persona3.md`: qué recibe Persona 3 (Estefy) y cómo reproducir los folds.
4. `docs/guia_defensa.md`: preguntas y respuestas con nuestras cifras reales.

Dataset que debe cargar el notebook: `data/training/2026-12-07-pame/viviendas_norte_quito_v20261207b.csv` (1.218 viviendas: la versión v20261207 más 54 viviendas nuevas de Geo capturadas el 7 dic).

## Orden de ejecución (desde la raíz del repositorio)

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r persona1_2/requirements.txt
python persona1_2/src/persona1_validacion.py         # Persona 1: dataset v20261207 (sin red)
python persona1_2/src/persona1_incorporar_geo.py     # Persona 1: + extracción Geo 7 dic -> v20261207b (sin red)
python persona1_2/src/eda.py                         # EDA del entrenamiento
python persona1_2/src/persona2_modelado.py           # folds 10x10, baseline, Ridge, optimización, curvas, t-SNE
python persona1_2/src/reproducir_modelo_anterior.py  # modelo anterior en los mismos folds
python persona1_2/src/persona2_mejoras.py            # mejoras evaluadas hacia la meta
python persona1_2/src/persona2_alcance_reducido.py   # alcances reducidos declarados
python persona1_2/src/persona2_dispersion_comparables.py
python persona1_2/src/persona2_diagnostico_ajuste.py # entrenamiento vs validación: RF, LightGBM, stacking (≈ 8 min)
python persona1_2/src/persona2_stacking_alcance.py   # stacking en alcances reducidos
python persona1_2/src/textos_modelo.py              # texto de anuncios sin cifras (privado, no versionado)
python persona1_2/src/persona2_ronda2.py             # TF-IDF, precio/m², nuevos stackings (≈ 14 min)
python persona1_2/src/persona2_ronda2_final.py       # stacking final (18,75 %) y error por segmento
python persona1_2/src/persona2_ronda3.py             # reglas de coherencia y datos artificiales SMOTER (≈ 11 min)
python persona1_2/src/persona2_ronda4.py             # variables de calidad del texto (feature extraction, ≈ 12 min)
python persona1_2/src/verificar_entrega_persona3.py  # prueba de humo para Persona 3
python persona1_2/src/construir_notebook.py          # regenera y ejecuta el notebook
```

Entorno probado: Linux x86-64, Python 3.13, versiones en `requirements.txt`. Tiempo total aproximado: 60 min en 4 núcleos. **No se ha probado en Google Colab**: hay que clonar el repositorio privado según el README raíz y ejecutar el notebook desde la raíz.

## Política de custodia

Los folds, las predicciones individuales y las tablas con identificadores por vivienda no se versionan (ver `.gitignore`, igual que en el README raíz). Los scripts los regeneran de forma determinista.
