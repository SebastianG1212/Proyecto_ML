# Entrega de Persona 2 a Persona 3 (Estefy)

Versión del dataset: **`v20261207b`** (1.218 viviendas: 1.032 de entrenamiento y 186 de prueba). Semilla: **202610**.

## Qué recibes

| Insumo | Archivo |
|---|---|
| Dataset exacto | `data/training/2026-12-07-pame/viviendas_norte_quito_v20261207b.csv` (SHA-256 en `persona1_2/resultados/tablas/p1b_metadatos.json`) |
| Protocolo común (cargar datos, predictores, folds, métricas) | `persona1_2/src/protocolo.py` |
| Folds 10×10 (repetición, fold, `property_id`) | `persona1_2/resultados/particiones/folds_10x10_train.csv`. No se versiona en git por la política de custodia: se regenera idéntico con `protocolo.generar_folds` o lo pides por la carpeta privada |
| Pipeline del primer modelo | `persona1_2/src/modelo_persona2.py` → `pipeline_ridge(log_target=True, log_features=True, alpha=31.62, k="all", texto=True)` |
| Configuración elegida y alternativas | `persona1_2/resultados/modelo_persona2_config.json` |
| Métricas por repetición y fold (baseline y 5 variantes de Ridge) | `persona1_2/resultados/tablas/p2_metricas_por_repeticion_fold.csv` |
| Modelo anterior en los mismos folds | `persona1_2/resultados/tablas/p2_metricas_modelo_anterior_mismos_folds.csv` |
| Predicciones fuera de fold | `persona1_2/resultados/tablas/p2_predicciones_fuera_de_fold.csv` (privado; se regenera con `persona2_modelado.py`) |
| Figuras e interpretación | `persona1_2/resultados/figuras/` y `persona1_2/notebooks/Persona1_2_Norte_Quito.ipynb` |

**Criterio acordado:** MAPE medio de validación en 10×10, reportando también MAE, RMSE, R², MdAPE y la cobertura ±5/10/20 %. Todas las métricas se calculan en USD con `protocolo.metricas` (el MAPE ya viene en %, de 0 a 100).

**Resultado del primer modelo (validación 10×10):** MAPE de 20,35 %, MAE de USD 39.871, RMSE de USD 90.397, R² de 0,725 y 16,8 % dentro de ±5 %. Baseline de la mediana: 46,12 %. Modelo anterior del equipo en los mismos folds: 28,13 %.

## Cómo entrenar tu técnica con el mismo protocolo

```python
import sys; sys.path.insert(0, "persona1_2/src")
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from protocolo import cargar_train_test, X_y, cargar_folds, metricas
from modelo_persona2 import preparacion

train, test = cargar_train_test()          # NO uses test hasta la evaluación final
X, y = X_y(train)
folds = cargar_folds(train)                # 100 tuplas (repeticion, fold, idx_train, idx_val)

rf = TransformedTargetRegressor(
    regressor=Pipeline([("prep", preparacion(log_features=True, texto=True)),
                        ("rf", RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=-1))]),
    func=np.log, inverse_func=np.exp)

filas = []
for r, k, tr, va in folds:
    m = clone(rf).fit(X.iloc[tr], y[tr])
    filas.append({"modelo": "RF", "repeticion": r, "fold": k, **metricas(y[va], m.predict(X.iloc[va]))})
rf_res = pd.DataFrame(filas)

ridge = pd.read_csv("persona1_2/resultados/tablas/p2_metricas_por_repeticion_fold.csv")
ridge = ridge[ridge.modelo == "Ridge_logY_logArea_texto"]
pares = rf_res.merge(ridge, on=["repeticion", "fold"], suffixes=("_rf", "_ridge"))   # 100 pares
```

Para optimizar hiperparámetros usa `cv=protocolo.cv_splits(train)` en `GridSearchCV`. Así cada combinación se evalúa en las mismas 100 particiones. `python persona1_2/src/verificar_entrega_persona3.py` comprueba la huella, los folds y el emparejamiento en unos segundos.

## Qué te corresponde

1. Optimizar la segunda técnica (por ejemplo Random Forest) con su gráfica de optimización.
2. **Prueba emparejada** sobre los 100 pares: Wilcoxon de rangos con signo o un t-test corregido para CV repetida (Nadeau-Bengio). Los folds repetidos no son independientes, así que hay que justificar la corrección. Reporta la diferencia media de MAPE y de MAE con su sentido, no solo el valor p.
3. Elegir el modelo, reentrenarlo con las 1.032 viviendas de entrenamiento y evaluarlo **una sola vez** en las 186 de prueba. **Esas 186 ya se consultaron el 2 dic** con el modelo anterior (`resultados/modelo_2026-11-30/test_usado.flag`): tu evaluación será una segunda consulta y debe declararse así.
4. Graficar predicho frente a real, analizar residuos, errores por segmento e importancia de variables (por permutación), aclarando que importancia no es causalidad.
5. Discutir sesgos de portal, fechas (21–30 nov), tamaño de la muestra, precio de oferta frente al de cierre y los límites para generalizar.

Aviso: con estas variables, viviendas casi idénticas (mismo sector, tipo y dormitorios, superficie a menos de 5 %) difieren en un 23 % de mediana en su precio anunciado. No esperes un MAPE cercano al 5 % con ninguna técnica.

**Ya probamos modelos flexibles** (`persona2_diagnostico_ajuste.py`; hiperparámetros elegidos con las repeticiones 0-1 y evaluados en las 2-9). Random Forest: 8,2 % en entrenamiento y 19,8 % en validación. LightGBM con pérdida L1 en log: 9,0 % y 19,3 %. El promedio en log de Ridge, RF y LightGBM (stacking): 11,4 % y **19,0 %**. Tabla: `resultados/tablas/p2_diagnostico_ajuste_resumen.csv`; búsquedas: `p2_diag_busqueda_*.csv`. **Ronda 2** (`persona2_ronda2.py` y `persona2_ronda2_final.py`): con TF-IDF del texto completo (sin cifras; ejecuta antes `textos_modelo.py`, que guarda el texto en `resultados/privado/`, no versionado), el mejor stacking llega a **18,75 %** (`p2_ronda2_resumen.csv`). Con reglas de coherencia de unidades, 18,73 %; los datos artificiales SMOTER dentro del fold no mejoran (`p2_ronda3_resumen.csv`). Completando baños y pisos desde el texto (`calidad_texto.py`), **18,68 %**: es el mejor modelo (`p2_ronda4_resumen.csv`). Puedes partir de `lgbm(15, 10, 0.03, 1500, 0.0, obj="l1")` o `rf(1, 0.6)` de ese script como segunda técnica.

## Cómo reproducir todo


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
