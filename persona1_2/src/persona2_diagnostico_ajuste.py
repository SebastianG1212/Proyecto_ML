"""Persona 2 — Diagnóstico de underfitting / overfitting y modelos más flexibles.

Para cada modelo se compara el error de ENTRENAMIENTO (ajuste y predicción sobre el mismo
fold de entrenamiento) con el de VALIDACIÓN (fold excluido), en los folds 10x10 del protocolo.

Protocolo para no sobreestimar:
  * Los hiperparámetros de cada familia se eligen SOLO con las repeticiones 0-1 (20 folds).
  * La tabla final se calcula en las repeticiones 2-9 (80 folds) que no intervinieron en
    la elección. Todos los modelos usan exactamente esos mismos 80 folds.
  * El conjunto de prueba no se lee. No se eligen semillas ni se quitan viviendas por residuos.

Uso (desde la raíz):  PYTHONWARNINGS=ignore python persona1_2/src/persona2_diagnostico_ajuste.py

# Nota sobre uso de IA (guía del curso): redactado con ayuda de Claude (Anthropic).
# Prompt: "Diagnostica underfitting u overfitting comparando error de entrenamiento y de
# validación por modelo (Ridge, bosque aleatorio, LightGBM, stacking, normalizaciones
# Yeo-Johnson de superficies) con búsqueda en repeticiones separadas de la evaluación".
"""
from __future__ import annotations

import itertools
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PowerTransformer, StandardScaler

from modelo_persona2 import (BOOL_COLS, CAT_COLS, LOG_COLS, OTHER_NUM, TXT_COLS,
                             VecinosPrecioM2, pipeline_ridge, pipeline_ridge_v2, preparacion_v2)
from protocolo import P12, X_y, cargar_folds, cargar_train_test, metricas

warnings.filterwarnings("ignore")
TAB = P12 / "resultados/tablas"
REP_BUSQUEDA = {0, 1}


def log_y(est):
    return TransformedTargetRegressor(regressor=est, func=np.log, inverse_func=np.exp)


class Mediana(RegressorMixin, BaseEstimator):
    def fit(self, X, y):
        self.m_ = float(np.median(y)); return self

    def predict(self, X):
        return np.full(len(X), self.m_)


class Promedio(RegressorMixin, BaseEstimator):
    """Stacking simple: media geométrica de las predicciones de varios modelos (pesos fijos
    iguales, sin ajustar con validación)."""

    def __init__(self, modelos):
        self.modelos = modelos

    def fit(self, X, y):
        self.f_ = [clone(m).fit(X, y) for m in self.modelos]; return self

    def predict(self, X):
        return np.exp(np.mean([np.log(m.predict(X)) for m in self.f_], axis=0))


def prep_yeojohnson():
    """Igual que preparacion_v2 pero las superficies/cuotas pasan por Yeo-Johnson (Box-Cox
    que admite ceros) en lugar de log1p."""
    num_yj = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                       ("yj", PowerTransformer(method="yeo-johnson", standardize=True))])
    num = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                    ("esc", StandardScaler())])
    boo = SimpleImputer(strategy="constant", fill_value=0)
    cat = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="desconocido")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=5,
                                          sparse_output=False))])
    ct = ColumnTransformer([("num_yj", num_yj, LOG_COLS),
                            ("num", num, OTHER_NUM + ["vecinos_logm2"]),
                            ("bool", boo, BOOL_COLS + TXT_COLS),
                            ("cat", cat, CAT_COLS)])
    return Pipeline([("vecinos", VecinosPrecioM2()), ("ct", ct)])


def ridge_yj(alpha):
    return log_y(Pipeline([("prep", prep_yeojohnson()), ("ridge", Ridge(alpha=alpha))]))


def rf(leaf, feat, extra=()):
    return log_y(Pipeline([("prep", preparacion_v2(extra_num=extra)),
                           ("rf", RandomForestRegressor(n_estimators=300, min_samples_leaf=leaf,
                                                        max_features=feat, n_jobs=1,
                                                        random_state=0))]))


def lgbm(hojas, min_hijos, lr, n, lam, obj="l2"):
    return log_y(Pipeline([("prep", preparacion_v2()),
                           ("gbm", LGBMRegressor(objective=obj, num_leaves=hojas,
                                                 min_child_samples=min_hijos, learning_rate=lr,
                                                 n_estimators=n, reg_lambda=lam,
                                                 subsample=0.8, subsample_freq=1,
                                                 colsample_bytree=0.7, random_state=0,
                                                 n_jobs=1, verbose=-1))]))


def evaluar(nombre, modelo, X, y, folds):
    def uno(r, k, tr, va):
        m = clone(modelo).fit(X.iloc[tr], y[tr])
        e = metricas(y[tr], m.predict(X.iloc[tr]))
        v = metricas(y[va], m.predict(X.iloc[va]))
        return {"modelo": nombre, "repeticion": r, "fold": k,
                **{f"train_{c}": e[c] for c in ("MAPE", "R2", "MAE")},
                **{f"val_{c}": v[c] for c in v}}
    return pd.DataFrame(Parallel(n_jobs=-1)(delayed(uno)(*f) for f in folds))


def buscar(nombre, fabrica, rejilla, X, y, folds_b):
    filas = []
    for params in rejilla:
        df = evaluar(nombre, fabrica(*params), X, y, folds_b)
        filas.append((df.val_MAPE.mean(), params))
    filas.sort(key=lambda t: t[0])
    print(f"  {nombre}: mejor {filas[0][1]} MAPE_busqueda={filas[0][0]:.2f} "
          f"({len(rejilla)} combinaciones)", flush=True)
    pd.DataFrame([{"modelo": nombre, "params": str(p), "MAPE_val_rep01": round(m, 3)}
                  for m, p in filas]).to_csv(TAB / f"p2_diag_busqueda_{nombre.split()[0]}.csv",
                                             index=False)
    return filas[0][1]


def main():
    t0 = time.time()
    train, _ = cargar_train_test()
    _, y = X_y(train)
    X = train
    folds = cargar_folds(train)
    folds_b = [f for f in folds if f[0] in REP_BUSQUEDA]
    folds_e = [f for f in folds if f[0] not in REP_BUSQUEDA]
    print(f"Búsqueda: {len(folds_b)} folds; evaluación: {len(folds_e)} folds", flush=True)

    a_r3 = buscar("M2_Ridge_R3", lambda a: pipeline_ridge_v2(a), [(a,) for a in (10, 31.6, 100, 316)], X, y, folds_b)
    a_yj = buscar("M3_Ridge_YeoJohnson", ridge_yj, [(a,) for a in (10, 31.6, 100, 316)], X, y, folds_b)
    p_rf = buscar("M4_RandomForest", rf, list(itertools.product((1, 3, 5, 10), (0.3, 0.6, 1.0))), X, y, folds_b)
    rej_gbm = list(itertools.product((7, 15, 31), (10, 20, 40), (0.03,), (300, 600, 1000), (0.0, 5.0)))
    p_gbm = buscar("M5_LightGBM", lgbm, rej_gbm, X, y, folds_b)
    p_gbm1 = buscar("M6_LightGBM_L1", lambda *p: lgbm(*p, obj="l1"),
                    [p_gbm[:4] + (l,) for l in (0.0, 5.0)] +
                    [(p_gbm[0], p_gbm[1], 0.03, n, p_gbm[4]) for n in (600, 1000, 1500)], X, y, folds_b)

    modelos = {
        "M0_Mediana (baseline)": Mediana(),
        "M1_Ridge elegido (logY, logArea, texto)": pipeline_ridge_v2(31.6, target_enc=False, vecinos=False),
        "M2_Ridge + cod. sector + vecinos": pipeline_ridge_v2(*a_r3),
        "M3_Ridge Yeo-Johnson + vecinos": ridge_yj(*a_yj),
        "M4_RandomForest": rf(*p_rf),
        "M5_LightGBM (L2 log)": lgbm(*p_gbm),
        "M6_LightGBM (L1 log)": lgbm(*p_gbm1, obj="l1"),
    }
    modelos["M7_Stacking (Ridge M2 + RF + LightGBM)"] = Promedio(
        [modelos["M2_Ridge + cod. sector + vecinos"], modelos["M4_RandomForest"],
         modelos["M6_LightGBM (L1 log)"]])

    res = []
    for nombre, mod in modelos.items():
        df = evaluar(nombre, mod, X, y, folds_e)
        res.append(df)
        print(f"{nombre:42s} train MAPE={df.train_MAPE.mean():6.2f}  val MAPE={df.val_MAPE.mean():6.2f} "
              f"brecha={df.val_MAPE.mean() - df.train_MAPE.mean():6.2f}", flush=True)
    todo = pd.concat(res)
    todo.to_csv(TAB / "p2_diagnostico_ajuste_folds.csv", index=False)

    g = todo.groupby("modelo", sort=False)
    resumen = pd.DataFrame({
        "MAPE_train": g.train_MAPE.mean(), "MAPE_val": g.val_MAPE.mean(),
        "MAPE_val_sd": g.val_MAPE.std(),
        "brecha_pp": g.val_MAPE.mean() - g.train_MAPE.mean(),
        "R2_train": g.train_R2.mean(), "R2_val": g.val_R2.mean(),
        "MAE_val": g.val_MAE.mean(), "RMSE_val": g.val_RMSE.mean(),
        "MdAPE_val": g.val_MdAPE.mean(),
        "dentro_5_val": g.val_dentro_5.mean(), "dentro_10_val": g.val_dentro_10.mean(),
        "dentro_20_val": g.val_dentro_20.mean()}).round(3)

    def lectura(r):
        if r.MAPE_train > 15 and r.brecha_pp < 4:
            return "sesgo alto (underfitting)"
        if r.brecha_pp > 8:
            return "varianza alta (overfitting)"
        return "equilibrado"
    resumen["lectura"] = resumen.apply(lectura, axis=1)
    resumen.reset_index().to_csv(TAB / "p2_diagnostico_ajuste_resumen.csv", index=False)
    print(resumen.to_string())
    print(f"Tiempo total: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
