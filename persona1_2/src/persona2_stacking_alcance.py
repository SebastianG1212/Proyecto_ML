"""Persona 2 — Stacking (Ridge + RF + LightGBM) en los alcances reducidos por reglas de entrada.

Mismos hiperparámetros elegidos en persona2_diagnostico_ajuste.py (repeticiones 0-1) y mismos
80 folds de evaluación (repeticiones 2-9). Los alcances se definen con variables de entrada
(tipo, origen del área, sector, superficie), nunca con el precio ni con residuos.

Uso (desde la raíz): PYTHONWARNINGS=ignore python persona1_2/src/persona2_stacking_alcance.py

# Nota sobre uso de IA (guía del curso): redactado con ayuda de Claude (Anthropic).
# Prompt: "Evalúa el stacking en los alcances A1 y A5 con los mismos folds de evaluación".
"""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone

from modelo_persona2 import pipeline_ridge_v2
from persona2_diagnostico_ajuste import REP_BUSQUEDA, Promedio, lgbm, rf
from protocolo import P12, X_y, cargar_folds, cargar_train_test, metricas

warnings.filterwarnings("ignore")


def main():
    tr, _ = cargar_train_test()
    _, y = X_y(tr)
    folds = [f for f in cargar_folds(tr) if f[0] not in REP_BUSQUEDA]
    depto = tr.property_type.eq("departamento")
    constr = tr.area_principal_origen.isin(["construida", "construida_texto"])
    top6 = tr.sector_normalized.value_counts().head(6).index
    a4 = depto & constr & tr.sector_normalized.isin(top6)
    lo, hi = np.nanpercentile(tr.loc[a4, "area_principal_m2"], [5, 95])
    alcances = {"A0 completo": pd.Series(True, index=tr.index), "A1 solo departamentos": depto,
                f"A5 deptos con área construida, 6 sectores, {lo:.0f}-{hi:.0f} m²":
                    a4 & tr.area_principal_m2.between(lo, hi)}
    mod = Promedio([pipeline_ridge_v2(100), rf(1, 0.6), lgbm(15, 10, 0.03, 1500, 0.0, obj="l1")])

    def uno(nombre, mask, r, k, itr, iva):
        itr, iva = itr[mask[itr]], iva[mask[iva]]
        m = clone(mod).fit(tr.iloc[itr], y[itr])
        e, v = metricas(y[itr], m.predict(tr.iloc[itr])), metricas(y[iva], m.predict(tr.iloc[iva]))
        return {"alcance": nombre, "n_train": int(mask.sum()), "train_MAPE": e["MAPE"],
                **{f"val_{c}": v[c] for c in v}}
    filas = Parallel(n_jobs=-1)(delayed(uno)(n, m.to_numpy(), *f)
                                for n, m in alcances.items() for f in folds)
    df = pd.DataFrame(filas).groupby("alcance", sort=False).mean(numeric_only=True).round(3)
    df.reset_index().to_csv(P12 / "resultados/tablas/p2_stacking_alcance_resumen.csv", index=False)
    print(df.to_string())


if __name__ == "__main__":
    main()
