"""Evalúa restaurar faltantes originales en cinco campos poco observados."""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Evalúa si devolver a vacío los valores completados de cinco campos poco observados cambia el MAPE en los mismos folds"

from concurrent.futures import ProcessPoolExecutor
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from comparar_areas_revisadas import cargar_entrenamiento
from evaluar_calibracion_mape import predecir
from protocolo import DATA_PATH, ROOT, SEED, metricas


def evaluar_fold(base, variante, fold, tr, va):
    precios = base.price_usd.iloc[va].to_numpy()
    filas = []
    with threadpool_limits(limits=1):
        for nombre, datos in (("Base", base), ("Faltantes restaurados", variante)):
            pred = predecir(datos, tr, va)
            fila = metricas(precios, pred)
            filas.append({"modelo": nombre, "fold": fold, **fila})
            print(f"Fold {fold}/5 | {nombre} | {fila['MAPE']:.3f} %", flush=True)
    return filas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terreno-estado", action="store_true",
                        help="Prueba terreno, estado y antigüedad sobre la mejor base.")
    parser.add_argument("--semilla", type=int,
                        help="Permite repetir la prueba con otra partición agrupada.")
    opciones = parser.parse_args()
    comunes = cargar_entrenamiento("completado_paso1_corregido")
    sufijo = "faltantes_restaurados" if opciones.terreno_estado else "comparable"
    ruta = ROOT / f"data/training/viviendas_norte_quito_v20261207b_paso2_{sufijo}.csv"
    paso2 = pd.read_csv(ruta).set_index("property_id")
    train = paso2.loc[paso2.split.eq("train")]
    altas = train.loc[~train.index.isin(comunes.index)]
    base = pd.concat([train.loc[comunes.index], altas])
    extras = np.arange(len(comunes), len(base))

    original = pd.read_csv(DATA_PATH).set_index("property_id").loc[comunes.index]
    variante = base.copy()
    campos = ("usable_area_m2", "terrace_area_m2", "patio_area_m2", "unit_floor", "floors")
    confirmaciones = pd.DataFrame()
    semilla = SEED
    if opciones.terreno_estado:
        campos = ("land_m2", "property_condition", "age_years")
        semilla += 1
        ruta_revision = DATA_PATH.parent / "confirmaciones_y_altas_casas_criticas.csv"
        confirmaciones = pd.read_csv(ruta_revision).set_index("property_id")
    for campo in campos:
        ids = original.index[original[campo].isna()]
        campo_confirmado = f"{campo}_confirmado"
        if campo_confirmado in confirmaciones:
            ids = ids.difference(confirmaciones[campo_confirmado].dropna().index)
        variante.loc[ids, campo] = np.nan
        print(f"{campo}: {base.loc[ids, campo].notna().sum()} valores restaurados a faltante.",
              flush=True)

    if opciones.semilla is not None:
        semilla = opciones.semilla
    cv = GroupKFold(n_splits=5, shuffle=True, random_state=semilla)
    filas = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        tareas = [
            pool.submit(evaluar_fold, base, variante, fold, np.r_[tr, extras], va)
            for fold, (tr, va) in enumerate(cv.split(comunes, groups=comunes.cv_group), 1)
        ]
        for tarea in tareas:
            filas.extend(tarea.result())
    tabla = pd.DataFrame(filas)
    print(tabla.pivot(index="fold", columns="modelo", values="MAPE").round(3).to_string())
    print(tabla.groupby("modelo")[["MAPE", "MAE", "RMSE"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
