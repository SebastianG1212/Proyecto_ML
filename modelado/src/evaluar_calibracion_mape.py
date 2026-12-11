"""Evalúa una calibración del ensamble mediante validación cruzada anidada."""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Evalúa si una calibración por tipo y tramo de precio mejora el MAPE del ensamble, usando validación cruzada anidada para no filtrar información"

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from persona2_diagnostico_ajuste import lgbm
from modelo_persona2 import preparacion_v2
from persona3_comparables import predecir_comparables_ajustados
from persona3_texto import preparar_anuncios
from protocolo import DATA_PATH, SEED, X_y, metricas


def predecir(datos, ajuste, consulta, *, mismo_tipo=False, extra_cat=(), modelo=None):
    anuncios = pd.concat([datos.iloc[ajuste], datos.iloc[consulta]], ignore_index=True)
    X, y = X_y(anuncios)
    for columna in extra_cat:
        X[columna] = anuncios[columna]
    limpio, texto = preparar_anuncios(anuncios, X)
    tr = np.arange(len(ajuste))
    va = np.arange(len(ajuste), len(anuncios))
    if modelo is None:
        modelo = lgbm(23, 10, 0.03, 1500, 0.0, obj="l1")
    if extra_cat:
        modelo.regressor.set_params(prep=preparacion_v2(extra_cat=extra_cat))
    _, pred = predecir_comparables_ajustados(
        modelo, X, limpio, y[tr], texto, tr, va, mismo_tipo=mismo_tipo
    )
    return pred


def calibrar(pred_oof, real, tipos_oof, pred, tipos):
    """Ajusta factores hacia 1 para limitar el efecto de muestras pequeñas."""
    corregido = pred.copy()
    for tipo in np.unique(tipos_oof):
        mascara = tipos_oof == tipo
        cortes = np.unique(np.quantile(pred_oof[mascara], [1 / 3, 2 / 3]))
        tramo_oof = np.searchsorted(cortes, pred_oof)
        tramo = np.searchsorted(cortes, pred)
        for segmento in range(len(cortes) + 1):
            filas = mascara & (tramo_oof == segmento)
            n = filas.sum()
            if n < 20:
                continue
            razones = real[filas] / pred_oof[filas]
            pesos = 1 / razones
            orden = np.argsort(razones)
            posicion = np.searchsorted(pesos[orden].cumsum(), pesos.sum() / 2)
            mediana = razones[orden[posicion]]
            factor = 1 + n / (n + 40) * (mediana - 1)
            corregido[(tipos == tipo) & (tramo == segmento)] *= np.clip(factor, 0.85, 1.15)
    return corregido


def main():
    ruta = DATA_PATH.with_name(DATA_PATH.stem + "_completado.csv")
    datos = pd.read_csv(ruta)
    datos = datos.loc[datos.split.eq("train")].reset_index(drop=True)
    grupos = datos.cv_group.to_numpy()
    precios = datos.price_usd.to_numpy(dtype=float)
    tipos = datos.property_type.to_numpy()
    base = np.empty(len(datos))
    calibrada = np.empty(len(datos))
    exterior = GroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    for fold, (tr, va) in enumerate(exterior.split(datos, groups=grupos), 1):
        interior = GroupKFold(n_splits=3, shuffle=True, random_state=SEED + fold)
        oof = np.empty(len(tr))
        for i, (ajuste, consulta) in enumerate(interior.split(tr, groups=grupos[tr]), 1):
            oof[consulta] = predecir(datos, tr[ajuste], tr[consulta])
            print(f"Fold externo {fold}/3, calibración {i}/3", flush=True)
        base[va] = predecir(datos, tr, va)
        calibrada[va] = calibrar(oof, precios[tr], tipos[tr], base[va], tipos[va])
        print(f"Fold externo {fold}/3 evaluado", flush=True)

    filas = []
    for segmento in ["Total", *np.unique(tipos)]:
        mascara = np.ones(len(datos), dtype=bool) if segmento == "Total" else tipos == segmento
        for nombre, pred in (("Mezcla", base), ("Calibrada", calibrada)):
            filas.append({"segmento": segmento, "modelo": nombre, "n": mascara.sum(),
                          **metricas(precios[mascara], pred[mascara])})
    print(pd.DataFrame(filas)[["segmento", "modelo", "n", "MAPE", "MAE", "RMSE", "R2"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
