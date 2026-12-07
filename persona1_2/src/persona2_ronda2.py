"""Persona 2 — Ronda 2 de mejoras legítimas sobre el stacking (19,0 %).

Ideas evaluadas (todas aprendidas solo con el fold de entrenamiento):
  T1  Ridge + TF-IDF del texto completo del anuncio (sin cifras) dentro del pipeline.
  T2  LightGBM L1 con objetivo log(precio/m²) y luego × superficie (fallback a log(precio)
      para las 2 viviendas sin superficie).
  T3  LightGBM L1 más regularizado + 30 componentes SVD del TF-IDF.
  T4  Random Forest con objetivo log(precio/m²).
  S*  Stacking (media geométrica, pesos iguales fijados de antemano) de las mejores piezas.

Protocolo idéntico a persona2_diagnostico_ajuste.py: búsqueda con las repeticiones 0-1,
evaluación en las repeticiones 2-9 (80 folds). Prueba sin leer; sin elegir semillas; sin
quitar viviendas por residuos.

Uso (desde la raíz): PYTHONWARNINGS=ignore python persona1_2/src/persona2_ronda2.py
Requiere: python persona1_2/src/textos_modelo.py (tabla privada de textos).

# Nota sobre uso de IA (guía del curso): redactado con ayuda de Claude (Anthropic).
# Prompt: "Prueba TF-IDF del texto, objetivo precio/m² y stacking con el mismo protocolo
# de búsqueda (rep. 0-1) y evaluación (rep. 2-9), reportando entrenamiento vs validación".
"""
from __future__ import annotations

import itertools
import time
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from modelo_persona2 import pipeline_ridge_v2, preparacion_v2
from persona2_diagnostico_ajuste import (REP_BUSQUEDA, Promedio, buscar, evaluar, lgbm, log_y,
                                         rf)
from protocolo import P12, X_y, cargar_folds, cargar_train_test

warnings.filterwarnings("ignore")
TAB = P12 / "resultados/tablas"
TEXTOS = P12 / "resultados/privado/textos_modelo.parquet"


def con_texto(prep_tab, tfidf):
    """Une la preparación tabular (todas las columnas menos 'texto') con el TF-IDF."""
    return ColumnTransformer([("tab", prep_tab, lambda X: [c for c in X.columns if c != "texto"]),
                              ("txt", tfidf, "texto")])


def tfidf(min_df=5, ngram=(1, 2), max_feat=3000):
    return TfidfVectorizer(min_df=min_df, ngram_range=ngram, max_features=max_feat,
                           sublinear_tf=True)


def ridge_tfidf(alpha, peso_txt, extra=()):
    """peso_txt escala el bloque TF-IDF (equivale a penalizarlo distinto del tabular)."""
    ct = ColumnTransformer([("tab", preparacion_v2(extra_num=extra), lambda X: [c for c in X.columns if c != "texto"]),
                            ("txt", tfidf(), "texto")], transformer_weights={"tab": 1.0, "txt": peso_txt})
    return log_y(Pipeline([("prep", ct), ("ridge", Ridge(alpha=alpha))]))


class PorM2(RegressorMixin, BaseEstimator):
    """Ajusta log(precio/m²) con el estimador dado y predice exp(·) × superficie principal.
    Las viviendas sin superficie usan un modelo de respaldo sobre log(precio)."""

    def __init__(self, estimador, respaldo):
        self.estimador, self.respaldo = estimador, respaldo

    def fit(self, X, y):
        y = np.asarray(y, float)
        a = X["area_principal_m2"].to_numpy(float)
        ok = np.isfinite(a) & (a > 0)
        self.m_ = clone(self.estimador).fit(X[ok], np.log(y[ok] / a[ok]))
        self.r_ = clone(self.respaldo).fit(X, y)
        return self

    def predict(self, X):
        a = X["area_principal_m2"].to_numpy(float)
        ok = np.isfinite(a) & (a > 0)
        out = self.r_.predict(X)
        if ok.any():
            out[ok] = np.exp(self.m_.predict(X[ok])) * a[ok]
        return out


def gbm_crudo(hojas, min_hijos, n, lam, svd=0, m2=False, extra=()):
    pasos = preparacion_v2(resta_area=not m2, extra_num=extra) if not svd else con_texto(
        preparacion_v2(extra_num=extra), Pipeline([("tf", tfidf()), ("svd", TruncatedSVD(svd, random_state=0))]))
    return Pipeline([("prep", pasos),
                     ("gbm", LGBMRegressor(objective="l1", num_leaves=hojas, min_child_samples=min_hijos,
                                           learning_rate=0.03, n_estimators=n, reg_lambda=lam,
                                           subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                                           random_state=0, n_jobs=1, verbose=-1))])


def gbm_m2(hojas, min_hijos, n, lam):
    return PorM2(gbm_crudo(hojas, min_hijos, n, lam, m2=True), pipeline_ridge_v2(100))


def gbm_svd(hojas, min_hijos, n, lam, extra=()):
    return log_y(gbm_crudo(hojas, min_hijos, n, lam, svd=30, extra=extra))


def rf_m2(leaf, feat):
    return PorM2(Pipeline([("prep", preparacion_v2(resta_area=False)),
                           ("rf", RandomForestRegressor(n_estimators=300, min_samples_leaf=leaf,
                                                        max_features=feat, n_jobs=1, random_state=0))]),
                 pipeline_ridge_v2(100))


def main():
    t0 = time.time()
    train, _ = cargar_train_test()
    _, y = X_y(train)
    tx = pd.read_parquet(TEXTOS).set_index("property_id").texto
    X = train.assign(texto=train.property_id.map(tx).fillna("")).reset_index(drop=True)
    folds = cargar_folds(train)
    fb = [f for f in folds if f[0] in REP_BUSQUEDA]
    fe = [f for f in folds if f[0] not in REP_BUSQUEDA]

    p_t1 = buscar("T1_Ridge_TFIDF", ridge_tfidf,
                  list(itertools.product((10, 31.6, 100), (0.5, 1.0, 2.0, 4.0))), X, y, fb)
    rej = list(itertools.product((7, 15), (10, 25), (800, 1500), (0.0, 10.0)))
    p_t2 = buscar("T2_LightGBM_m2", gbm_m2, rej, X, y, fb)
    p_t3 = buscar("T3_LightGBM_SVD", gbm_svd, rej, X, y, fb)
    p_t4 = buscar("T4_RF_m2", rf_m2, list(itertools.product((1, 3, 5), (0.3, 0.6))), X, y, fb)

    base = {"M2_Ridge": pipeline_ridge_v2(100), "M4_RF": rf(1, 0.6),
            "M6_LightGBM_L1": lgbm(15, 10, 0.03, 1500, 0.0, obj="l1")}
    nuevos = {"T1_Ridge_TFIDF": ridge_tfidf(*p_t1), "T2_LightGBM_m2": gbm_m2(*p_t2),
              "T3_LightGBM_SVD": gbm_svd(*p_t3), "T4_RF_m2": rf_m2(*p_t4)}
    modelos = {
        "M7_Stacking anterior (Ridge + RF + LightGBM)": Promedio(list(base.values())),
        **nuevos,
        "S1_Stacking (Ridge TF-IDF + RF + LightGBM)": Promedio([nuevos["T1_Ridge_TFIDF"], base["M4_RF"], base["M6_LightGBM_L1"]]),
        "S2_Stacking (Ridge TF-IDF + RF m² + LightGBM m²)": Promedio([nuevos["T1_Ridge_TFIDF"], nuevos["T4_RF_m2"], nuevos["T2_LightGBM_m2"]]),
        "S3_Stacking (Ridge TF-IDF + RF m² + LightGBM m² + LightGBM SVD)": Promedio(list(nuevos.values())),
    }
    res = []
    for nombre, mod in modelos.items():
        df = evaluar(nombre, mod, X, y, fe)
        res.append(df)
        print(f"{nombre:62s} train={df.train_MAPE.mean():6.2f} val={df.val_MAPE.mean():6.2f} "
              f"±5%={df.val_dentro_5.mean():5.1f}", flush=True)
    todo = pd.concat(res)
    todo.to_csv(TAB / "p2_ronda2_folds.csv", index=False)
    g = todo.groupby("modelo", sort=False)
    resumen = pd.DataFrame({
        "MAPE_train": g.train_MAPE.mean(), "MAPE_val": g.val_MAPE.mean(), "MAPE_val_sd": g.val_MAPE.std(),
        "brecha_pp": g.val_MAPE.mean() - g.train_MAPE.mean(), "R2_val": g.val_R2.mean(),
        "MAE_val": g.val_MAE.mean(), "RMSE_val": g.val_RMSE.mean(), "MdAPE_val": g.val_MdAPE.mean(),
        "dentro_5_val": g.val_dentro_5.mean(), "dentro_10_val": g.val_dentro_10.mean(),
        "dentro_20_val": g.val_dentro_20.mean()}).round(3)
    resumen.reset_index().to_csv(TAB / "p2_ronda2_resumen.csv", index=False)
    print(resumen.to_string())
    print(f"Tiempo total: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
