"""Persona 2 — Dispersión de precios entre viviendas comparables (solo entrenamiento).

Pares del mismo sector, tipo y dormitorios con superficie principal a menos de 5 %
(de grupos cv_group distintos): diferencia porcentual absoluta de precio respecto de su
media. Aproxima la variación que las variables disponibles no pueden explicar.

Uso (desde la raíz): python persona1_2/src/persona2_dispersion_comparables.py

# Nota sobre uso de IA (guía del curso): redactado con ayuda de Claude (Anthropic).
# Prompt: "Mide cuánto difieren en precio viviendas casi idénticas en las variables
# disponibles, para estimar un piso de error".
"""
import numpy as np
import pandas as pd

from protocolo import P12, cargar_train_test

tr, _ = cargar_train_test()
d = tr.dropna(subset=["area_principal_m2", "bedrooms", "sector_normalized"])
difs = []
for _, g in d.groupby(["sector_normalized", "property_type", "bedrooms"]):
    a, p, c = g.area_principal_m2.values, g.price_usd.values, g.cv_group.values
    for i in range(len(g)):
        for j in range(i + 1, len(g)):
            if abs(a[i] - a[j]) / max(a[i], a[j]) <= 0.05 and c[i] != c[j]:
                difs.append(abs(p[i] - p[j]) / ((p[i] + p[j]) / 2) * 100)
difs = np.array(difs)
out = pd.Series({"n_pares": len(difs), "mediana_dif_pct": np.median(difs), "media_dif_pct": difs.mean(),
                 "pct_pares_dif_5": 100 * (difs <= 5).mean(), "pct_pares_dif_10": 100 * (difs <= 10).mean()}).round(2)
out.to_csv(P12 / "resultados/tablas/p2_dispersion_comparables_train.csv", header=["valor"])
print(out)
