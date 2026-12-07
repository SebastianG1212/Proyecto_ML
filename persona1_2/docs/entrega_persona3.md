# Entrega de Persona 2 a Persona 3

Versión del dataset: **`v20261207`**. Semilla: **202610**. Fecha: 7 dic 2026.

## Qué recibes

| Insumo | Archivo |
|---|---|
| Dataset exacto | `data/training/2026-12-07-pame/viviendas_norte_quito_v20261207.csv` (SHA-256 en `persona1_2/resultados/tablas/p1_metadatos.json`) |
| Protocolo común (cargar datos, predictores, folds, métricas) | `persona1_2/src/protocolo.py` |
| Folds 10×10 (repetición, fold, `property_id`) | `persona1_2/resultados/particiones/folds_10x10_train.csv`. No se versiona en git por la política de custodia: se regenera idéntico con `protocolo.generar_folds` o lo pides por la carpeta privada |
| Pipeline del primer modelo | `persona1_2/src/modelo_persona2.py` → `pipeline_ridge(log_target=True, log_features=True, alpha=31.62, k="all", texto=True)` |
| Configuración elegida y alternativas | `persona1_2/resultados/modelo_persona2_config.json` |
| Métricas por repetición y fold (baseline y 5 variantes de Ridge) | `persona1_2/resultados/tablas/p2_metricas_por_repeticion_fold.csv` |
| Modelo anterior en los mismos folds | `persona1_2/resultados/tablas/p2_metricas_modelo_anterior_mismos_folds.csv` |
| Predicciones fuera de fold | `persona1_2/resultados/tablas/p2_predicciones_fuera_de_fold.csv` (privado; se regenera con `persona2_modelado.py`) |
| Figuras e interpretación | `persona1_2/resultados/figuras/` y `persona1_2/notebooks/Persona1_2_Norte_Quito.ipynb` |

**Criterio acordado:** MAPE medio de validación en 10×10, reportando también MAE, RMSE, R², MdAPE y la cobertura ±5/10/20 %. Todas las métricas se calculan en USD con `protocolo.metricas` (el MAPE ya viene en %, de 0 a 100).

**Resultado del primer modelo (validación 10×10):** MAPE de 20,40 %, MAE de USD 39.633, RMSE de USD 88.554, R² de 0,719 y 17,1 % dentro de ±5 %. Baseline de la mediana: 46,07 %.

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
3. Elegir el modelo, reentrenarlo con las 978 viviendas de entrenamiento y evaluarlo **una sola vez** en las 186 de prueba. **Esas 186 ya se consultaron el 2 dic** con el modelo anterior (`resultados/modelo_2026-11-30/test_usado.flag`): tu evaluación será una segunda consulta y debe declararse así.
4. Graficar predicho frente a real, analizar residuos, errores por segmento e importancia de variables (por permutación), aclarando que importancia no es causalidad.
5. Discutir sesgos de portal, fechas (21–30 nov), tamaño de la muestra, precio de oferta frente al de cierre y los límites para generalizar.

Aviso: con estas variables, viviendas casi idénticas (mismo sector, tipo y dormitorios, superficie a menos de 5 %) difieren en un 23 % de mediana en su precio anunciado. No esperes un MAPE cercano al 5 % con ninguna técnica. El gradient boosting de diagnóstico dio 20,9 %.
