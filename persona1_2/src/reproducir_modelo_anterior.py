"""Reproduce el modelo anterior del equipo (ridge-fa1bf7e41110, congelado el 2-dic-2026)
sobre las MISMAS particiones 10x10 de esta versión, para medir la mejora de forma emparejada.

Usa el código original sin modificarlo: scripts/modelo_quito.py (OfertaRegressor) con la
configuración de resultados/modelo_2026-11-30/especificaciones.json.

Uso (desde la raíz):  python persona1_2/src/reproducir_modelo_anterior.py

# Nota sobre uso de IA (guía del curso): redactado con ayuda de Claude (Anthropic).
# Prompt: "Evalúa el Ridge congelado del equipo con su propio código en los folds 10x10
# nuevos y guarda métricas por repetición y fold con el mismo formato".
"""
from __future__ import annotations

import json
import sys
import warnings

import pandas as pd
from sklearn.base import clone

from protocolo import P12, ROOT, X_y, cargar_folds, cargar_train_test, metricas

sys.path.insert(0, str(ROOT))
from scripts.modelo_quito import OfertaRegressor  # noqa: E402  (código original del equipo)

warnings.filterwarnings("ignore")
ESPEC = json.loads((ROOT / "resultados/modelo_2026-11-30/especificaciones.json").read_text())
ID = ESPEC["ids"]["operativo"]
CFG = ESPEC["configuraciones"][ID]
APROBADAS = json.loads((ROOT / "data/training/2026-11-30-remediado/colab_handoff.json")
                       .read_text())["approved_features"]


def main():
    train, _ = cargar_train_test()
    X = train[APROBADAS].copy()
    _, y = X_y(train)
    modelo = OfertaRegressor(APROBADAS, CFG)
    filas, oof = [], []
    for r, k, tr, va in cargar_folds(train):
        m = clone(modelo).fit(X.iloc[tr], y[tr])
        pred = m.predict(X.iloc[va])
        filas.append({"modelo": f"Anterior_{ID}", "repeticion": r, "fold": k, "n_val": len(va),
                      **metricas(y[va], pred)})
        oof.append(pd.DataFrame({"modelo": f"Anterior_{ID}", "repeticion": r, "fold": k,
                                 "property_id": train.property_id.iloc[va].values,
                                 "y_true": y[va], "y_pred": pred}))
    res = pd.DataFrame(filas)
    res.to_csv(P12 / "resultados/tablas/p2_metricas_modelo_anterior_mismos_folds.csv", index=False)
    pd.concat(oof).to_csv(P12 / "resultados/tablas/p2_oof_modelo_anterior_mismos_folds.csv",
                          index=False)
    print(ID, CFG)
    print(res.drop(columns=["modelo", "repeticion", "fold", "n_val"]).mean().round(3).to_string())


if __name__ == "__main__":
    main()
