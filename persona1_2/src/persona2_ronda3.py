"""Persona 2 — Ronda 3: reglas de coherencia de unidades y datos artificiales (SMOTER).

1. Reglas de coherencia (solo variables de entrada, nunca precio ni residuos; aplicables a un
   anuncio nuevo). Se aplican dentro del pipeline:
     * departamento con >= 5 dormitorios y < 130 m²  -> dormitorios = NaN (dato incoherente)
     * superficie del campo "total" del portal con > 250 m² por dormitorio -> es terreno, no
       construcción: superficie principal = NaN (se imputa y queda el indicador de faltante)
2. Datos artificiales tipo SMOTER, generados SOLO dentro del fold de entrenamiento:
     * cada fila sintética interpola una vivienda real y uno de sus 5 vecinos reales del mismo
       tipo (superficie, dormitorios, baños, coordenadas): variables numéricas y log(precio)
       con el mismo lambda ~ U(0, 1); categorías, indicadores y texto de la vivienda semilla.
     * proporción sintética/real r en {0,25; 0,5}: como máximo 1 de cada 3 filas de ajuste es
       artificial; la mayoría siempre es real.
     * las filas sintéticas no sirven de referencia para el precio de los vecinos.
     * la VALIDACIÓN se hace solo con viviendas reales (el fold excluido nunca recibe
       sintéticas). Medir sobre filas sintéticas inflaría la cifra y no sería válido.

Protocolo: búsqueda con repeticiones 0-1, evaluación en 2-9. Prueba sin leer.

Uso (desde la raíz): PYTHONWARNINGS=ignore python persona1_2/src/persona2_ronda3.py

# Nota sobre uso de IA (guía del curso): redactado con ayuda de Claude (Anthropic).
# Prompt: "Agrega reglas de coherencia de unidades y SMOTER dentro del fold con proporción
# minoritaria; evalúa solo sobre viviendas reales de validación".
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.neighbors import NearestNeighbors

from persona2_diagnostico_ajuste import REP_BUSQUEDA, Promedio, evaluar, rf
from persona2_ronda2 import TEXTOS, gbm_svd, ridge_tfidf
from protocolo import AREA_COLS, COUNT_COLS, GEO_COLS, MONEY_COLS, P12, X_y, cargar_folds, cargar_train_test

warnings.filterwarnings("ignore")
TAB = P12 / "resultados/tablas"
NUM_INTERP = AREA_COLS + COUNT_COLS + MONEY_COLS + GEO_COLS
ENTEROS = ["bedrooms", "full_bathrooms", "half_bathrooms", "parking_spaces", "floors", "unit_floor"]


def reglas_coherencia(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    a, b = X["area_principal_m2"], X["bedrooms"]
    m1 = X["property_type"].eq("departamento") & (b >= 5) & (a < 130)
    X.loc[m1, "bedrooms"] = np.nan
    m2 = X["area_principal_origen"].eq("total_portal") & (a / b.clip(lower=1) > 250)
    X.loc[m2, "area_principal_m2"] = np.nan
    return X


class ConReglas(RegressorMixin, BaseEstimator):
    def __init__(self, estimador):
        self.estimador = estimador

    def fit(self, X, y):
        self.m_ = clone(self.estimador).fit(reglas_coherencia(X), y); return self

    def predict(self, X):
        return self.m_.predict(reglas_coherencia(X))


class SMOTER(RegressorMixin, BaseEstimator):
    """Añade filas sintéticas por interpolación entre vecinos reales SOLO en fit."""

    def __init__(self, estimador, proporcion=0.25, k=5, semilla=202610):
        self.estimador, self.proporcion, self.k, self.semilla = estimador, proporcion, k, semilla

    def _espacio(self, X):
        Z = np.c_[np.log(X["area_principal_m2"].astype(float)), X["bedrooms"].astype(float),
                  X["full_bathrooms"].astype(float), X["latitude"].astype(float) * 50,
                  X["longitude"].astype(float) * 50]
        Z = np.where(np.isnan(Z), np.nanmedian(Z, axis=0), Z)
        return (Z - Z.mean(0)) / (Z.std(0) + 1e-9)

    def fit(self, X, y):
        y = np.asarray(y, float)
        rng = np.random.default_rng(self.semilla)
        X = X.reset_index(drop=True)
        n_s = int(round(self.proporcion * len(X)))
        filas, ys = [], []
        if n_s:
            for t in ("casa", "departamento"):
                idx = np.flatnonzero(X["property_type"].eq(t).to_numpy())
                n_t = int(round(n_s * len(idx) / len(X)))
                if len(idx) <= self.k or n_t == 0:
                    continue
                Z = self._espacio(X.iloc[idx])
                _, vec = NearestNeighbors(n_neighbors=self.k + 1).fit(Z).kneighbors(Z)
                semillas = rng.integers(0, len(idx), n_t)
                vecinos = vec[semillas, rng.integers(1, self.k + 1, n_t)]
                lam = rng.uniform(0, 1, n_t)
                A, B = X.iloc[idx[semillas]].reset_index(drop=True), X.iloc[idx[vecinos]].reset_index(drop=True)
                S = A.copy()
                for c in NUM_INTERP:
                    va, vb = A[c].astype(float).to_numpy(), B[c].astype(float).to_numpy()
                    S[c] = np.where(np.isnan(va) | np.isnan(vb), va, va + lam * (vb - va))
                for c in ENTEROS:
                    S[c] = np.round(S[c])
                ys.append(np.exp(np.log(y[idx[semillas]]) + lam * (np.log(y[idx[vecinos]]) - np.log(y[idx[semillas]]))))
                filas.append(S)
        Xr = X.assign(_sintetica=False)
        if filas:
            Xa = pd.concat([Xr] + [s.assign(_sintetica=True) for s in filas], ignore_index=True)
            ya = np.concatenate([y] + ys)
        else:
            Xa, ya = Xr, y
        self.n_sinteticas_ = len(Xa) - len(X)
        self.m_ = clone(self.estimador).fit(Xa, ya)
        return self

    def predict(self, X):
        return self.m_.predict(X.assign(_sintetica=False))


def main():
    t0 = time.time()
    train, _ = cargar_train_test()
    _, y = X_y(train)
    tx = pd.read_parquet(TEXTOS).set_index("property_id").texto
    X = train.assign(texto=train.property_id.map(tx).fillna("")).reset_index(drop=True)
    folds = cargar_folds(train)
    fb = [f for f in folds if f[0] in REP_BUSQUEDA]
    fe = [f for f in folds if f[0] not in REP_BUSQUEDA]
    print("Reglas: ", {k: int(v) for k, v in
                       (reglas_coherencia(X).isna().sum() - X.isna().sum())[["bedrooms", "area_principal_m2"]].items()})

    piezas = {"Ridge_TFIDF": lambda: ridge_tfidf(100, 4.0), "RF": lambda: rf(1, 0.6),
              "LightGBM_SVD": lambda: gbm_svd(15, 10, 1500, 0.0)}
    busq = []
    for nom, fab in piezas.items():
        for etiqueta, mod in [("base", fab()), ("reglas", ConReglas(fab())),
                              ("reglas+SMOTER 0,25", ConReglas(SMOTER(fab(), 0.25))),
                              ("reglas+SMOTER 0,5", ConReglas(SMOTER(fab(), 0.5)))]:
            df = evaluar(f"{nom} {etiqueta}", mod, X, y, fb)
            busq.append({"pieza": nom, "variante": etiqueta, "MAPE_train": df.train_MAPE.mean(),
                         "MAPE_val_rep01": df.val_MAPE.mean()})
            print(f"  búsqueda {nom:13s} {etiqueta:20s} train={df.train_MAPE.mean():6.2f} val={df.val_MAPE.mean():6.2f}", flush=True)
    busq = pd.DataFrame(busq).round(3)
    busq.to_csv(TAB / "p2_ronda3_busqueda.csv", index=False)
    elegida = busq.loc[busq.groupby("pieza").MAPE_val_rep01.idxmin()].set_index("pieza").variante

    def envolver(nom):
        v = elegida[nom]
        m = piezas[nom]()
        if "SMOTER" in v:
            m = SMOTER(m, float(v.split()[-1].replace(",", ".")))
        return ConReglas(m) if v != "base" else m

    modelos = {
        "S4_Stacking ronda 2 (referencia)": Promedio([f() for f in piezas.values()]),
        "S5_Stacking con reglas": Promedio([ConReglas(f()) for f in piezas.values()]),
        "S6_Stacking con reglas + SMOTER 0,25": Promedio([ConReglas(SMOTER(f(), 0.25)) for f in piezas.values()]),
        "S7_Stacking con la mejor variante por pieza": Promedio([envolver(n) for n in piezas]),
    }
    res = []
    for nombre, mod in modelos.items():
        df = evaluar(nombre, mod, X, y, fe)
        res.append(df)
        print(f"{nombre:46s} train={df.train_MAPE.mean():6.2f} val={df.val_MAPE.mean():6.2f} "
              f"±5%={df.val_dentro_5.mean():5.1f} ±10%={df.val_dentro_10.mean():5.1f}", flush=True)
    todo = pd.concat(res)
    todo.to_csv(TAB / "p2_ronda3_folds.csv", index=False)
    g = todo.groupby("modelo", sort=False)
    resumen = pd.DataFrame({
        "MAPE_train": g.train_MAPE.mean(), "MAPE_val": g.val_MAPE.mean(), "MAPE_val_sd": g.val_MAPE.std(),
        "brecha_pp": g.val_MAPE.mean() - g.train_MAPE.mean(), "R2_val": g.val_R2.mean(),
        "MAE_val": g.val_MAE.mean(), "RMSE_val": g.val_RMSE.mean(), "MdAPE_val": g.val_MdAPE.mean(),
        "dentro_5_val": g.val_dentro_5.mean(), "dentro_10_val": g.val_dentro_10.mean(),
        "dentro_20_val": g.val_dentro_20.mean()}).round(3)
    resumen.reset_index().to_csv(TAB / "p2_ronda3_resumen.csv", index=False)
    print(elegida.to_string())
    print(resumen.to_string())
    print(f"Tiempo total: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
