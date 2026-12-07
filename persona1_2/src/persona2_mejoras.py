"""Persona 2 — Experimentos de mejora hacia la meta del 5 % (solo entrenamiento, folds 10x10).

Cada variante se evalúa en los MISMOS 100 folds. alpha se elige por MAPE medio de validación
en una rejilla corta. Ninguna regla usa residuos; el conjunto de prueba no se lee.

Uso (desde la raíz):  python persona1_2/src/persona2_mejoras.py      (≈ 10 min, 4 núcleos)

# Nota sobre uso de IA (guía del curso): redactado con ayuda de Claude (Anthropic).
# Prompt: "Evalúa mejoras legítimas del Ridge (texto, codificación de sector, precio/m² de
# vecinos con leave-one-out, modelos por tipo, alcance por reglas de entrada, data
# augmentation dentro del fold) en los mismos folds y resume el efecto en MAPE".
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline

from modelo_persona2 import (AumentoRuido, PorTipo, pipeline_ridge, pipeline_ridge_v2,
                             preparacion_v2)
from protocolo import P12, X_y, cargar_folds, cargar_train_test, metricas

warnings.filterwarnings("ignore")
TAB = P12 / "resultados/tablas"
ALPHAS = [3.16, 10.0, 31.6, 100.0]


def evaluar(nombre, modelo, X, y, folds, alcance=None):
    """alcance: máscara booleana (sobre train) de viviendas dentro del alcance; la regla se
    aplica al ajuste Y a la validación (define la población del modelo)."""
    def uno(r, k, tr, va):
        if alcance is not None:
            tr, va = tr[alcance[tr]], va[alcance[va]]
        m = clone(modelo).fit(X.iloc[tr], y[tr])
        return {"modelo": nombre, "repeticion": r, "fold": k, "n_val": len(va),
                **metricas(y[va], m.predict(X.iloc[va]))}
    return pd.DataFrame(Parallel(n_jobs=-1)(delayed(uno)(*f) for f in folds))


def mejor_alpha(nombre, fabrica, X, y, folds, **kw):
    res = {a: evaluar(nombre, fabrica(a), X, y, folds, **kw) for a in ALPHAS}
    a = min(res, key=lambda a: res[a].MAPE.mean())
    df = res[a].assign(alpha=a)
    print(f"{nombre:38s} alpha={a:<6} MAPE={df.MAPE.mean():6.2f}  MdAPE={df.MdAPE.mean():6.2f} "
          f"±5%={df.dentro_5.mean():5.1f}  n_val={df.n_val.mean():.0f}", flush=True)
    return df


def main():
    train, _ = cargar_train_test()
    _, y = X_y(train)
    X = train                       # los ColumnTransformer eligen columnas por nombre
    folds = cargar_folds(train)
    out = []

    # 0. Referencia: modelo elegido (sin texto); el área ahora incluye 51 recuperadas del texto
    out.append(mejor_alpha("R0 Ridge logY logArea", lambda a: pipeline_ridge(True, True, a), X, y, folds))
    # 1-3. Agregados acumulativos
    out.append(mejor_alpha("R1 + texto (32 indicadores)",
                           lambda a: pipeline_ridge_v2(a, texto=True, target_enc=False, vecinos=False), X, y, folds))
    out.append(mejor_alpha("R2 + codificación objetivo sector/parroquia",
                           lambda a: pipeline_ridge_v2(a, texto=True, target_enc=True, vecinos=False), X, y, folds))
    out.append(mejor_alpha("R3 + precio/m² de 8 vecinos (LOO)",
                           lambda a: pipeline_ridge_v2(a, texto=True, target_enc=True, vecinos=True), X, y, folds))
    out.append(mejor_alpha("R4 R3 con un modelo por tipo",
                           lambda a: PorTipo(pipeline_ridge_v2(a)), X, y, folds))
    out.append(mejor_alpha("R5 R3 + data augmentation (1 copia, ruido 3 %)",
                           lambda a: AumentoRuido(pipeline_ridge_v2(a)), X, y, folds))

    # 6. Alcance por reglas de ENTRADA (aplicables a un anuncio nuevo; cuantiles de train):
    #    superficie principal dentro de [P1, P99] del entrenamiento.
    lo, hi = np.nanpercentile(train.area_principal_m2, [1, 99])
    alc = train.area_principal_m2.between(lo, hi).to_numpy()
    print(f"Alcance por superficie [{lo:.0f}, {hi:.0f}] m²: salen {(~alc).sum()} de {len(alc)}")
    out.append(mejor_alpha(f"R6 R3 con alcance superficie P1-P99", lambda a: pipeline_ridge_v2(a),
                           X, y, folds, alcance=alc))
    # 7. Sensibilidad (NO aplicable a anuncios nuevos porque usa el precio): USD/m² en [P1, P99]
    upm = train.price_usd / train.area_principal_m2
    p1, p99 = np.nanpercentile(upm, [1, 99])
    alc2 = (upm.between(p1, p99) & pd.Series(alc)).to_numpy()
    print(f"Sensibilidad USD/m² [{p1:.0f}, {p99:.0f}] + superficie: salen {(~alc2).sum()}")
    out.append(mejor_alpha("R7 sensibilidad: + USD/m² P1-P99 (usa precio)",
                           lambda a: pipeline_ridge_v2(a), X, y, folds, alcance=alc2))

    # 8. Diagnóstico de techo: modelo no lineal con las mismas variables (no es la técnica de P2)
    hgb = TransformedTargetRegressor(
        regressor=Pipeline([("prep", preparacion_v2()),
                            ("hgb", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                                                  min_samples_leaf=10,
                                                                  random_state=202610))]),
        func=np.log, inverse_func=np.exp)
    d = evaluar("D1 diagnóstico: HistGradientBoosting mismas variables", hgb, X, y, folds)
    print(f"{'D1 HGB (diagnóstico)':38s} MAPE={d.MAPE.mean():6.2f}  ±5%={d.dentro_5.mean():5.1f}")
    out.append(d.assign(alpha=np.nan))

    res = pd.concat(out)
    res.to_csv(TAB / "p2_mejoras_por_fold.csv", index=False)
    resumen = res.groupby("modelo", sort=False).agg(
        alpha=("alpha", "first"), n_val=("n_val", "mean"), MAE=("MAE", "mean"), RMSE=("RMSE", "mean"),
        R2=("R2", "mean"), MAPE=("MAPE", "mean"), MAPE_sd=("MAPE", "std"), MdAPE=("MdAPE", "mean"),
        dentro_5=("dentro_5", "mean"), dentro_10=("dentro_10", "mean"), dentro_20=("dentro_20", "mean")).round(3)
    resumen.to_csv(TAB / "p2_mejoras_resumen.csv")
    print(resumen.to_string())


if __name__ == "__main__":
    main()
