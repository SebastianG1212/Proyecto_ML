"""Evaluación de la mezcla de LightGBM y Ridge en los folds compartidos."""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Evalúa la mezcla de LightGBM y Ridge en los folds compartidos"

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge

from protocolo import metricas


def predecir_mezcla(modelo_ajustado, X_train, y_train, X_val, configuracion):
    exponente_area, peso_area, peso_ridge, factor_precio = configuracion
    pipeline = modelo_ajustado.regressor
    log_precios = np.log(y_train)

    # Los errores en viviendas económicas pesan más en el MAPE.
    pesos = np.sqrt(np.median(y_train) / y_train)
    preparador = clone(pipeline.named_steps["prep"])
    train_preparado = preparador.fit_transform(X_train, log_precios)
    val_preparado = preparador.transform(X_val)

    lightgbm = clone(pipeline.named_steps["gbm"])
    lightgbm.fit(train_preparado, log_precios, sample_weight=pesos)
    ridge = Ridge(alpha=100)
    ridge.fit(train_preparado, log_precios, sample_weight=pesos)

    prediccion_tabular = (
        (1 - peso_ridge) * lightgbm.predict(val_preparado)
        + peso_ridge * ridge.predict(val_preparado)
    )

    # Completo el área con medianas calculadas dentro del entrenamiento del fold.
    area_train = X_train["area_principal_m2"].where(X_train["area_principal_m2"] > 0)
    area_val = X_val["area_principal_m2"].where(X_val["area_principal_m2"] > 0)
    medianas = area_train.groupby(X_train["property_type"]).median()
    area_train = area_train.fillna(X_train["property_type"].map(medianas)).fillna(
        area_train.median()
    )
    area_val = area_val.fillna(X_val["property_type"].map(medianas)).fillna(
        area_train.median()
    )
    ajuste_train = exponente_area * np.log(area_train.to_numpy() / 100)
    ajuste_val = exponente_area * np.log(area_val.to_numpy() / 100)

    modelo_area = clone(pipeline).set_params(prep__vecinos__resta_area=False)
    modelo_area.fit(X_train, log_precios - ajuste_train, gbm__sample_weight=pesos)
    prediccion_area = modelo_area.predict(X_val) + ajuste_val

    log_prediccion = peso_area * prediccion_area + (1 - peso_area) * prediccion_tabular
    return factor_precio * np.exp(log_prediccion)


def evaluar_mezcla(modelo_ajustado, X, y, folds, configuracion):
    filas = []
    for repeticion, fold, idx_train, idx_val in folds:
        predicciones = predecir_mezcla(
            modelo_ajustado,
            X.iloc[idx_train],
            y[idx_train],
            X.iloc[idx_val],
            configuracion,
        )
        fila = metricas(y[idx_val], predicciones)
        fila["repeticion"] = repeticion
        fila["fold"] = fold
        filas.append(fila)

        if len(filas) % 10 == 0:
            print(f"{len(filas)}/{len(folds)} particiones completas")

    return pd.DataFrame(filas)
