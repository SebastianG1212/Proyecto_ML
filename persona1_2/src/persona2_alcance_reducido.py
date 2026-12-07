"""Persona 2 — Alcances reducidos declarados ANTES de mirar resultados (solo entrenamiento, 10x10).

Cada alcance se define con variables de ENTRADA (aplicables a un anuncio nuevo), nunca con
el precio ni con residuos. Sobre cada alcance se evalúa el mismo Ridge (log precio, log
superficies, texto) en los mismos folds, restringiendo ajuste y validación al alcance.

Alcances declarados:
  A1 solo departamentos
  A2 solo viviendas con área construida explícita (ficha o texto)
  A3 solo Plusvalía (portal con campos más completos)
  A4 departamentos con área construida explícita en los 6 sectores con más datos de train
  A5 A4 con superficie entre P5 y P95 de esos departamentos

Uso (desde la raíz): python persona1_2/src/persona2_alcance_reducido.py

# Nota sobre uso de IA (guía del curso): redactado con ayuda de Claude (Anthropic).
# Prompt: "Evalúa el Ridge en alcances reducidos definidos solo con variables de entrada,
# en los mismos folds, y reporta n, MAPE y cobertura ±5/10/20 %".
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from modelo_persona2 import pipeline_ridge
from persona2_mejoras import evaluar
from protocolo import P12, X_y, cargar_folds, cargar_train_test

warnings.filterwarnings("ignore")


def main():
    tr, _ = cargar_train_test()
    _, y = X_y(tr)
    folds = cargar_folds(tr)
    depto = tr.property_type.eq("departamento")
    constr = tr.area_principal_origen.isin(["construida", "construida_texto"])
    top6 = tr.sector_normalized.value_counts().head(6).index
    a4 = depto & constr & tr.sector_normalized.isin(top6)
    lo, hi = np.nanpercentile(tr.loc[a4, "area_principal_m2"], [5, 95])
    alcances = {
        "A0 completo": pd.Series(True, index=tr.index),
        "A1 solo departamentos": depto,
        "A2 solo con área construida explícita": constr,
        "A3 solo Plusvalía": tr.source.eq("plusvalia"),
        f"A4 deptos con área construida en 6 sectores ({', '.join(top6)})": a4,
        f"A5 A4 con superficie {lo:.0f}-{hi:.0f} m²": a4 & tr.area_principal_m2.between(lo, hi),
    }
    filas, todos = [], []
    for nombre, mask in alcances.items():
        best = None
        for a in [10.0, 31.6, 100.0]:
            r = evaluar(nombre, pipeline_ridge(True, True, a, "all", texto=True), tr, y, folds,
                        alcance=mask.to_numpy())
            if best is None or r.MAPE.mean() < best.MAPE.mean():
                best = r.assign(alpha=a)
        todos.append(best)
        filas.append({"alcance": nombre, "n_train": int(mask.sum()),
                      "pct_del_train": round(100 * mask.mean(), 1), "alpha": best.alpha.iloc[0],
                      **best[["MAE", "RMSE", "R2", "MAPE", "MdAPE", "dentro_5", "dentro_10",
                              "dentro_20"]].mean().round(2).to_dict()})
        print(filas[-1], flush=True)
    pd.concat(todos).to_csv(P12 / "resultados/tablas/p2_alcance_reducido_por_fold.csv", index=False)
    pd.DataFrame(filas).to_csv(P12 / "resultados/tablas/p2_alcance_reducido_resumen.csv", index=False)


if __name__ == "__main__":
    main()
