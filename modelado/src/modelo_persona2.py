"""Pipeline de scikit-learn del primer modelo (Persona 2): preparación + selección filter + Ridge.

Todas las transformaciones aprendidas (imputación, escalado, codificación, selección)
viven dentro del Pipeline, así que en validación cruzada se ajustan SOLO con el fold
de entrenamiento. El log1p de superficies es una transformación fija (sin parámetros
aprendidos), por lo que no introduce fuga.
"""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt: "Construye un Pipeline de scikit-learn con ColumnTransformer (numéricas, booleanas, categóricas), imputación con indicadores, SelectKBest(f_regression) y Ridge, con opción de log del objetivo mediante TransformedTargetRegressor"
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from protocolo import (AREA_COLS, BOOL_COLS, CAT_COLS, COUNT_COLS, GEO_COLS,
                       MONEY_COLS, TXT_COLS)

LOG_COLS = AREA_COLS + MONEY_COLS          # variables de tamaño muy asimétricas
OTHER_NUM = COUNT_COLS + GEO_COLS
INTER_COLS = ["logarea_x_casa", "logarea_x_total_portal"]


def agregar_interacciones(X):
    """Transformación fija (sin parámetros aprendidos): pendiente propia del log de la
    superficie para casas y para superficies que provienen del campo 'total' del portal.
    Motivada por el diagnóstico fuera de fold (errores mayores en casas y en total_portal)."""
    X = X.copy()
    la = np.log1p(X["area_principal_m2"])
    X["logarea_x_casa"] = la * (X["property_type"] == "casa")
    X["logarea_x_total_portal"] = la * (X["area_principal_origen"] == "total_portal")
    return X


def preparacion(log_features: bool = True, interacciones: bool = False, texto: bool = False):
    num_log = Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")
                if log_features else "passthrough"),
        ("esc", StandardScaler()),
    ])
    num = Pipeline([
        ("imp", SimpleImputer(strategy="median", add_indicator=True)),
        ("esc", StandardScaler()),
    ])
    # Amenidades: 1 = el anuncio la menciona; sin mención -> 0 (no se puede distinguir
    # "no tiene" de "no lo dijo"; queda documentado como limitación).
    boo = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0))])
    cat = Pipeline([
        ("imp", SimpleImputer(strategy="constant", fill_value="desconocido")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=5,
                              sparse_output=False)),
    ])
    ct = ColumnTransformer([
        ("num_log", num_log, LOG_COLS),
        ("num", num, OTHER_NUM + (INTER_COLS if interacciones else [])),
        ("bool", boo, BOOL_COLS + (TXT_COLS if texto else [])),
        ("cat", cat, CAT_COLS),
    ], verbose_feature_names_out=True)
    if not interacciones:
        return ct
    return Pipeline([("inter", FunctionTransformer(agregar_interacciones,
                                                   feature_names_out=_nombres_inter)),
                     ("ct", ct)])


def _nombres_inter(_, nombres):
    return np.concatenate([np.asarray(nombres, dtype=object), INTER_COLS])


def pipeline_ridge(log_target: bool = True, log_features: bool = True,
                   alpha: float = 1.0, k="all", interacciones: bool = False,
                   texto: bool = False):
    pipe = Pipeline([
        ("prep", preparacion(log_features, interacciones, texto)),
        ("var0", VarianceThreshold(0.0)),                 # quita columnas constantes del fold
        ("filtro", SelectKBest(f_regression, k=k)),       # selección tipo filter
        ("ridge", Ridge(alpha=alpha)),
    ])
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)
    return pipe


def baseline_mediana():
    return DummyRegressor(strategy="median")


def prefijo(log_target: bool) -> str:
    """Prefijo de hiperparámetros para GridSearchCV."""
    return "regressor__" if log_target else ""


# =====================================================================================
# Mejoras evaluadas hacia la meta del 5 % (todas ajustadas solo con el fold de entrenamiento)
# =====================================================================================
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402
from sklearn.preprocessing import TargetEncoder  # noqa: E402

TE_COLS = ["sector_normalized", "parish"]


class VecinosPrecioM2(TransformerMixin, BaseEstimator):
    """Agrega 'vecinos_logm2': media de log(precio/m²) de las k viviendas de ENTRENAMIENTO más
    cercanas (mismo tipo, por lat/lon). Para las filas de entrenamiento se excluye la propia
    vivienda (leave-one-out), así el valor nunca contiene su propio precio. Requiere que y
    llegue en escala log (dentro de TransformedTargetRegressor)."""

    def __init__(self, k: int = 8, resta_area: bool = True):
        self.k = k
        self.resta_area = resta_area   # False si y ya es log(precio/m²)

    def _base(self, X):
        ok = X["latitude"].notna() & X["area_principal_m2"].notna()
        coords = np.c_[X["latitude"].to_numpy(float), X["longitude"].to_numpy(float)]
        return ok.to_numpy(), coords

    def fit(self, X, y):
        y = np.asarray(y, float)
        assert y.max() < 30, "y debe estar en escala logarítmica"
        ok, coords = self._base(X)
        r = y - np.log(X["area_principal_m2"].to_numpy(float)) if self.resta_area else y
        self.ref_ = {}
        for t in ("casa", "departamento"):
            m = ok & (X["property_type"].to_numpy() == t)
            if "_sintetica" in X:          # las filas sintéticas nunca sirven de referencia
                m &= ~X["_sintetica"].to_numpy(bool)
            if m.sum() > self.k:          # sin referencias suficientes -> NaN (se imputa)
                self.ref_[t] = (coords[m], r[m], NearestNeighbors().fit(coords[m]))
        return self

    def _calc(self, X, excluir_propio):
        ok, coords = self._base(X)
        out = np.full(len(X), np.nan)
        tipos = X["property_type"].to_numpy()
        for t, (c_ref, r_ref, nn) in self.ref_.items():
            m = ok & (tipos == t)
            if m.sum() == 0 or len(r_ref) <= self.k:
                continue
            kk = self.k + 1 if excluir_propio else self.k
            dist, idx = nn.kneighbors(coords[m], n_neighbors=kk)
            if excluir_propio:
                # quita la propia fila (distancia 0 con el mismo índice) o el vecino más lejano
                own = np.flatnonzero(m)
                refm = ok & (tipos == t)
                if "_sintetica" in X:
                    refm &= ~X["_sintetica"].to_numpy(bool)
                pos = {p: i for i, p in enumerate(np.flatnonzero(refm))}
                vals = []
                for row, (d_i, i_i) in enumerate(zip(dist, idx)):
                    me = pos.get(own[row])
                    keep = [j for j in i_i if j != me][: self.k]
                    vals.append(r_ref[keep].mean())
                out[m] = vals
            else:
                out[m] = r_ref[idx].mean(axis=1)
        X = X.copy()
        X["vecinos_logm2"] = out
        return X

    def fit_transform(self, X, y=None, **kw):
        return self.fit(X, y)._calc(X, excluir_propio=True)

    def transform(self, X):
        return self._calc(X, excluir_propio=False)

    def get_feature_names_out(self, input_features=None):
        return np.concatenate([np.asarray(input_features, dtype=object), ["vecinos_logm2"]])


def preparacion_v2(texto=True, target_enc=True, vecinos=True, resta_area=True, extra_num=(), extra_cat=()):
    num_log = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                        ("esc", StandardScaler())])
    num = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                    ("esc", StandardScaler())])
    boo = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value=0))])
    cat = Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="desconocido")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=5,
                                          sparse_output=False))])
    ramas = [("num_log", num_log, LOG_COLS),
             ("num", num, OTHER_NUM + (["vecinos_logm2"] if vecinos else []) + list(extra_num)),
             ("bool", boo, BOOL_COLS + (TXT_COLS if texto else [])),
             ("cat", cat, CAT_COLS + list(extra_cat))]
    if target_enc:
        ramas.append(("te", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="desconocido")),
            ("te", TargetEncoder(target_type="continuous",
                                  cv=KFold(5, shuffle=True, random_state=202610))),
            ("esc", StandardScaler())]), TE_COLS))
    ct = ColumnTransformer(ramas, verbose_feature_names_out=True)
    pasos = ([("vecinos", VecinosPrecioM2(resta_area=resta_area))] if vecinos else []) + [("ct", ct)]
    return Pipeline(pasos)


def pipeline_ridge_v2(alpha=31.6, k="all", texto=True, target_enc=True, vecinos=True):
    pipe = Pipeline([("prep", preparacion_v2(texto, target_enc, vecinos)),
                     ("var0", VarianceThreshold(0.0)),
                     ("filtro", SelectKBest(f_regression, k=k)),
                     ("ridge", Ridge(alpha=alpha))])
    return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)


class PorTipo(RegressorMixin, BaseEstimator):
    """Ajusta un modelo independiente para casas y otro para departamentos."""

    def __init__(self, estimador):
        self.estimador = estimador

    def fit(self, X, y):
        y = np.asarray(y, float)
        self.modelos_ = {}
        for t in ("casa", "departamento"):
            m = (X["property_type"] == t).to_numpy()
            self.modelos_[t] = clone(self.estimador).fit(X[m], y[m])
        return self

    def predict(self, X):
        out = np.empty(len(X))
        for t, mod in self.modelos_.items():
            m = (X["property_type"] == t).to_numpy()
            if m.any():
                out[m] = mod.predict(X[m])
        return out


class AumentoRuido(RegressorMixin, BaseEstimator):
    """Data augmentation SOLO en el ajuste: añade n_copias de las filas de entrenamiento con
    ruido multiplicativo (±sigma) en superficies y conteos; el precio no cambia. Las filas
    sintéticas nunca llegan a validación ni a prueba."""

    def __init__(self, estimador, n_copias=1, sigma=0.03, random_state=202610):
        self.estimador, self.n_copias, self.sigma, self.random_state = estimador, n_copias, sigma, random_state

    def fit(self, X, y):
        rng = np.random.default_rng(self.random_state)
        Xs, ys = [X], [np.asarray(y, float)]
        cols = [c for c in AREA_COLS + ["hoa_monthly_usd"] if c in X]
        for _ in range(self.n_copias):
            Xc = X.copy()
            Xc[cols] = Xc[cols] * rng.normal(1, self.sigma, size=(len(X), len(cols)))
            Xs.append(Xc)
            ys.append(np.asarray(y, float))
        self.modelo_ = clone(self.estimador).fit(pd.concat(Xs, ignore_index=True), np.concatenate(ys))
        return self

    def predict(self, X):
        return self.modelo_.predict(X)
