# Orden de ejecución (desde la raíz del repositorio)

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
