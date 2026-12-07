"""Persona 2 — Stacking final de la ronda 2 y diagnóstico por segmento.

S4 = media geométrica (pesos iguales) de Ridge + TF-IDF, Random Forest y LightGBM L1 con SVD del
TF-IDF, con los hiperparámetros elegidos en persona2_ronda2.py (repeticiones 0-1). Se evalúa en
las repeticiones 2-9 y se guardan las predicciones fuera de fold de la repetición 2 (privadas)
para ver en qué segmentos se concentra el error.

Uso (desde la raíz): PYTHONWARNINGS=ignore python persona1_2/src/persona2_ronda2_final.py

# Nota sobre uso de IA (guía del curso): redactado con ayuda de Claude (Anthropic).
# Prompt: "Evalúa el stacking final y resume el error fuera de fold por segmento".
"""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone

from persona2_diagnostico_ajuste import REP_BUSQUEDA, Promedio, evaluar, rf
from persona2_ronda2 import TEXTOS, gbm_svd, ridge_tfidf
from protocolo import P12, X_y, cargar_folds, cargar_train_test, metricas

warnings.filterwarnings("ignore")
TAB = P12 / "resultados/tablas"


def main():
    train, _ = cargar_train_test()
    _, y = X_y(train)
    tx = pd.read_parquet(TEXTOS).set_index("property_id").texto
    X = train.assign(texto=train.property_id.map(tx).fillna("")).reset_index(drop=True)
    folds = cargar_folds(train)
    fe = [f for f in folds if f[0] not in REP_BUSQUEDA]
    s4 = Promedio([ridge_tfidf(100, 4.0), rf(1, 0.6), gbm_svd(15, 10, 1500, 0.0)])
    nombre = "S4_Stacking (Ridge TF-IDF + RF + LightGBM SVD)"
    df = evaluar(nombre, s4, X, y, fe)
    df.to_csv(TAB / "p2_ronda2_s4_folds.csv", index=False)
    print(f"{nombre}: train={df.train_MAPE.mean():.2f} val={df.val_MAPE.mean():.2f} "
          f"sd={df.val_MAPE.std():.2f} ±5%={df.val_dentro_5.mean():.1f} ±10%={df.val_dentro_10.mean():.1f}")
    res = pd.read_csv(TAB / "p2_ronda2_resumen.csv")
    g = df.groupby("modelo")
    fila = pd.DataFrame({"modelo": [nombre], "MAPE_train": g.train_MAPE.mean().values,
                         "MAPE_val": g.val_MAPE.mean().values, "MAPE_val_sd": g.val_MAPE.std().values,
                         "brecha_pp": (g.val_MAPE.mean() - g.train_MAPE.mean()).values,
                         "R2_val": g.val_R2.mean().values, "MAE_val": g.val_MAE.mean().values,
                         "RMSE_val": g.val_RMSE.mean().values, "MdAPE_val": g.val_MdAPE.mean().values,
                         "dentro_5_val": g.val_dentro_5.mean().values,
                         "dentro_10_val": g.val_dentro_10.mean().values,
                         "dentro_20_val": g.val_dentro_20.mean().values}).round(3)
    pd.concat([res[res.modelo != nombre], fila]).to_csv(TAB / "p2_ronda2_resumen.csv", index=False)

    # OOF de la repetición 2 para diagnóstico por segmento
    r2 = [f for f in folds if f[0] == 2]
    pred = np.empty(len(y))
    for _, _, tr, va in r2:
        pred[va] = clone(s4).fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
    ape = np.abs(pred - y) / y * 100
    q = pd.qcut(y, 5, labels=["Q1 barato", "Q2", "Q3", "Q4", "Q5 caro"])
    seg = {"rango_precio": q, "tipo": train.property_type.values,
           "origen_area": train.area_principal_origen.values,
           "coordenadas": np.where(train.latitude.notna(), "con lat/lon", "sin lat/lon"),
           "fuente": train.source.values,
           "texto": np.where(X.texto.str.len() > 200, "texto largo", "texto corto")}
    filas = []
    for s, v in seg.items():
        for k, m in pd.Series(ape).groupby(pd.Series(v).values):
            idx = pd.Series(v).values == k
            filas.append({"segmento": s, "valor": k, "n": int(idx.sum()), "MAPE": round(m.mean(), 2),
                          "sesgo_medio_pct": round(((pred[idx] - y[idx]) / y[idx]).mean() * 100, 2)})
    pd.DataFrame(filas).to_csv(TAB / "p2_ronda2_segmentos.csv", index=False)
    print(pd.DataFrame(filas).to_string())


if __name__ == "__main__":
    main()
