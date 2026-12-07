"""Verificación de la entrega a Persona 3 (prueba de humo, no es un resultado del proyecto).

Comprueba que, con solo los archivos entregados, se puede:
  1. cargar la versión exacta del dataset y verificar su huella SHA-256,
  2. reconstruir los 100 folds (10x10) y confirmar que coinciden con los guardados,
  3. entrenar una segunda técnica con el MISMO preprocesamiento en los primeros folds,
  4. emparejar sus métricas con las del Ridge por (repetición, fold).

Uso (desde la raíz):  python persona1_2/src/verificar_entrega_persona3.py

# Nota sobre uso de IA (guía del curso): redactado con ayuda de Claude (Anthropic).
# Prompt: "Escribe una prueba de humo que verifique que Persona 3 puede reproducir
# las particiones y emparejar resultados con el primer modelo".
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from modelo_persona2 import preparacion
from protocolo import (DATA_PATH, FOLDS_PATH, P12, X_y, cargar_folds, cargar_train_test,
                       generar_folds, metricas)

meta = json.loads((P12 / "resultados/tablas/p1b_metadatos.json").read_text())
sha = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
assert sha == meta["sha256_salida"], "El CSV no coincide con la versión entregada"
print(f"1. Dataset OK: {DATA_PATH.name}  sha256={sha[:12]}…")

train, test = cargar_train_test()
regenerados = generar_folds(train)
guardados = pd.read_csv(FOLDS_PATH)
assert regenerados.equals(guardados), "Los folds regenerados no coinciden"
print(f"2. Folds OK: {guardados.repeticion.nunique()}x{guardados.fold.nunique()} "
      f"reproducidos con la semilla; train={len(train)}, test reservado={len(test)}")

X, y = X_y(train)
rf = Pipeline([("prep", preparacion(log_features=True)),
               ("rf", RandomForestRegressor(n_estimators=100, min_samples_leaf=2,
                                            n_jobs=-1, random_state=0))])
filas = []
for r, k, tr, va in cargar_folds(train)[:3]:          # solo 3 folds: prueba de humo
    rf.fit(X.iloc[tr], np.log(y[tr]))
    filas.append({"repeticion": r, "fold": k, **metricas(y[va], np.exp(rf.predict(X.iloc[va])))})
rf_res = pd.DataFrame(filas)
ridge = pd.read_csv(P12 / "resultados/tablas/p2_metricas_por_repeticion_fold.csv")
ridge = ridge[ridge.modelo == json.loads(
    (P12 / "resultados/modelo_persona2_config.json").read_text())["modelo_elegido"]]
par = rf_res.merge(ridge, on=["repeticion", "fold"], suffixes=("_rf", "_ridge"))
assert len(par) == 3
print("3-4. Emparejamiento OK (RF de humo vs Ridge elegido, MAPE %):")
print(par[["repeticion", "fold", "MAPE_rf", "MAPE_ridge"]].round(2).to_string(index=False))
