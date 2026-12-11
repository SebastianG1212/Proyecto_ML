"""Compara las dos versiones del CSV en los mismos folds de entrenamiento."""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Compara dos versiones del CSV de entrenamiento en los mismos folds y comprueba que tengan las mismas viviendas, precios y grupos"

import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from evaluar_calibracion_mape import predecir
from protocolo import DATA_PATH, PREDICTORES, SEED, metricas


def cargar_entrenamiento(sufijo):
    ruta = DATA_PATH.with_name(f"{DATA_PATH.stem}_{sufijo}.csv")
    datos = pd.read_csv(ruta)
    return datos.loc[datos.split.eq("train")].set_index("property_id", verify_integrity=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sufijo", nargs="?", default="areas_revisadas")
    parser.add_argument("--filas-comunes", action="store_true",
                        help="Evalúa únicamente las viviendas presentes en ambos CSV.")
    opciones = parser.parse_args()
    base = cargar_entrenamiento("completado")
    revisado = cargar_entrenamiento(opciones.sufijo)
    if opciones.filas_comunes:
        comunes = base.index.intersection(revisado.index)
        print(f"Viviendas de entrenamiento compartidas: {len(comunes)} "
              f"(de {len(base)} y {len(revisado)})", flush=True)
        base, revisado = base.loc[comunes], revisado.loc[comunes]
    if set(base.index) != set(revisado.index):
        raise ValueError("Las viviendas de entrenamiento deben ser las mismas.")
    revisado = revisado.loc[base.index]
    for columna in ("price_usd", "canonical_url", "snapshot_id"):
        pd.testing.assert_series_equal(base[columna], revisado[columna])
    grupos = pd.DataFrame({"base": base.cv_group, "revisado": revisado.cv_group}).drop_duplicates()
    if grupos.isna().any().any() or grupos.base.duplicated().any() or grupos.revisado.duplicated().any():
        raise ValueError("Cambió la composición de los grupos de viviendas.")
    cambios = base[PREDICTORES].compare(revisado[PREDICTORES])
    print(f"Viviendas con cambios en predictores: {len(cambios)}", flush=True)
    print("Columnas modificadas:", ", ".join(cambios.columns.get_level_values(0).unique()), flush=True)

    cv = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(cv.split(base, groups=base.cv_group))
    resultados = []
    mapes_por_fold = []
    for nombre, datos in (("Completado", base), (opciones.sufijo, revisado)):
        pred = np.empty(len(datos))
        for k, (tr, va) in enumerate(folds, 1):
            pred[va] = predecir(datos, tr, va)
            mape = metricas(datos.price_usd.iloc[va].to_numpy(), pred[va])["MAPE"]
            mapes_por_fold.append({"CSV": nombre, "fold": k, "MAPE": mape})
            print(f"{nombre}, fold {k}/{len(folds)}", flush=True)
        for segmento, seleccion in (("Total", np.ones(len(datos), dtype=bool)),
                                    ("Casas", datos.property_type.eq("casa").to_numpy())):
            resultados.append({"CSV": nombre, "Segmento": segmento, "n": seleccion.sum(),
                               **metricas(datos.price_usd.to_numpy()[seleccion], pred[seleccion])})
    columnas = ["CSV", "Segmento", "n", "MAPE", "MAE", "RMSE"]
    print(pd.DataFrame(resultados)[columnas].round(3).to_string(index=False))
    print("MAPE medio de los cinco folds:")
    print(pd.DataFrame(mapes_por_fold).pivot(index="fold", columns="CSV", values="MAPE")
          .pipe(lambda tabla: pd.concat([tabla, tabla.mean().to_frame().T.rename(index={0: "Media"})]))
          .round(3).to_string())


if __name__ == "__main__":
    main()
