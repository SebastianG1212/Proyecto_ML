"""Persona 2 — Ronda 4: variables de calidad extraídas del texto (feature extraction).

Compara, con el stacking de la ronda 3 (Ridge TF-IDF + RF + LightGBM SVD con reglas de
coherencia), cuatro variantes:
  S5   referencia (sin variables nuevas)
  S8   + completar años, piso, baños y parqueaderos faltantes con lo leído en el texto
  S9   + variables de calidad cal_* (estado, acabados, vista, piso alto, amenidades, remodelado)
  S10  ambas
La variante se elige con las repeticiones 0-1 y todas se reportan en las 2-9.

Uso (desde la raíz): PYTHONWARNINGS=ignore python persona1_2/src/persona2_ronda4.py

# Nota sobre uso de IA (guía del curso): redactado con ayuda de Claude (Anthropic).
# Prompt: "Evalúa las variables de calidad del texto en el stacking con el mismo protocolo".
"""
import time
import warnings

import pandas as pd
from sklearn.pipeline import Pipeline

from calidad_texto import COLS_CALIDAD, CalidadTexto, extraer
from persona2_diagnostico_ajuste import REP_BUSQUEDA, Promedio, evaluar, rf
from persona2_ronda2 import TEXTOS, gbm_svd, ridge_tfidf
from persona2_ronda3 import ConReglas
from protocolo import P12, X_y, cargar_folds, cargar_train_test

warnings.filterwarnings("ignore")
TAB = P12 / "resultados/tablas"


def stack(rellenar, calidad):
    extra = COLS_CALIDAD if calidad else ()
    piezas = [ridge_tfidf(100, 4.0, extra=extra), rf(1, 0.6, extra=extra),
              gbm_svd(15, 10, 1500, 0.0, extra=extra)]
    if rellenar or calidad:
        piezas = [Pipeline([("cal", CalidadTexto(rellenar, calidad)), ("m", p)]) for p in piezas]
    return Promedio([ConReglas(p) for p in piezas])


def main():
    t0 = time.time()
    train, _ = cargar_train_test()
    _, y = X_y(train)
    t = pd.read_parquet(TEXTOS).set_index("property_id")
    X = train.assign(texto=train.property_id.map(t.texto).fillna(""),
                     texto_crudo=train.property_id.map(t.texto_crudo).fillna("")).reset_index(drop=True)
    e = extraer(X.texto_crudo, X.property_condition)
    cob = pd.DataFrame({"cobertura_pct": (e.notna().mean() * 100).round(1),
                        "positivos_o_media": e.mean().round(3)})
    cob.rename_axis("variable").reset_index().to_csv(TAB / "p2_ronda4_cobertura.csv", index=False)
    print(cob.to_string())

    folds = cargar_folds(train)
    fb = [f for f in folds if f[0] in REP_BUSQUEDA]
    fe = [f for f in folds if f[0] not in REP_BUSQUEDA]
    variantes = {"S5_referencia (reglas, sin variables nuevas)": (False, False),
                 "S8_+ completar campos desde el texto": (True, False),
                 "S9_+ variables de calidad del texto": (False, True),
                 "S10_+ completar campos + calidad": (True, True)}
    filas, res = [], []
    for nombre, (r, c) in variantes.items():
        db = evaluar(nombre, stack(r, c), X, y, fb)
        de = evaluar(nombre, stack(r, c), X, y, fe)
        res.append(de)
        filas.append({"modelo": nombre, "MAPE_val_rep01": db.val_MAPE.mean(),
                      "MAPE_train": de.train_MAPE.mean(), "MAPE_val": de.val_MAPE.mean(),
                      "MAPE_val_sd": de.val_MAPE.std(), "brecha_pp": de.val_MAPE.mean() - de.train_MAPE.mean(),
                      "R2_val": de.val_R2.mean(), "MAE_val": de.val_MAE.mean(), "RMSE_val": de.val_RMSE.mean(),
                      "MdAPE_val": de.val_MdAPE.mean(), "dentro_5_val": de.val_dentro_5.mean(),
                      "dentro_10_val": de.val_dentro_10.mean(), "dentro_20_val": de.val_dentro_20.mean()})
        print(f"{nombre:46s} rep01={db.val_MAPE.mean():6.2f} | train={de.train_MAPE.mean():6.2f} "
              f"val={de.val_MAPE.mean():6.2f} ±5%={de.val_dentro_5.mean():5.1f}", flush=True)
    pd.concat(res).to_csv(TAB / "p2_ronda4_folds.csv", index=False)
    out = pd.DataFrame(filas).round(3)
    out["elegida_por_rep01"] = out.MAPE_val_rep01 == out.MAPE_val_rep01.min()
    out.to_csv(TAB / "p2_ronda4_resumen.csv", index=False)
    print(out.to_string())
    print(f"Tiempo total: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
