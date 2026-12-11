"""Evaluación de la mezcla calibrada con texto de los anuncios."""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Agrega el texto de los anuncios (TF-IDF de palabras y caracteres) al ensamble y evalúa la mezcla en los mismos folds"

from contextlib import closing
import json
import re
import sqlite3

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.base import clone
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from calidad_texto import RELLENO, extraer
from persona1_validacion import CAPTURAS_HIST, CAPTURAS_REM, _norm
from persona2_ronda3 import reglas_coherencia
from persona3_mezcla import predecir_mezcla
from protocolo import SEED, metricas


def unir_campos(datos, campos):
    return " . ".join(str(datos.get(campo) or "") for campo in campos)


def preparar_anuncios(entrenamiento, X):
    with closing(sqlite3.connect(CAPTURAS_HIST.as_uri() + "?mode=ro", uri=True)) as conexion:
        filas = conexion.execute(
            "SELECT l.canonical_url, s.payload FROM listing_snapshots s "
            "JOIN listings l USING (listing_id) ORDER BY s.scraped_at_utc"
        )
        historico = {
            url: unir_campos(json.loads(payload), ("title", "description"))
            for url, payload in filas
        }

    with closing(sqlite3.connect(CAPTURAS_REM.as_uri() + "?mode=ro", uri=True)) as conexion:
        filas = conexion.execute("SELECT internal_id, payload FROM listing_snapshots")
        capturas = {
            id_captura: unir_campos(
                json.loads(payload)["facts"], ("title_tokens", "description_tokens")
            )
            for id_captura, payload in filas
        }

    texto_crudo = pd.Series(
        [
            _norm(historico.get(url, "") + " . " + capturas.get(id_captura, ""))
            for url, id_captura in zip(entrenamiento.canonical_url, entrenamiento.snapshot_id)
        ],
        index=X.index,
    )

    X_completo = reglas_coherencia(X)
    datos_texto = extraer(texto_crudo, X["property_condition"])
    for columna, origen in RELLENO.items():
        X_completo[columna] = X_completo[columna].fillna(datos_texto[origen])

    texto = texto_crudo.str.replace(r"https?://\S+|\S+@\S+", " ", regex=True)
    texto = texto.str.replace(r"\b(?:usd|dolares|precio|us)\b", " ", regex=True)
    texto = texto.str.replace(r"[^a-z ]+", " ", regex=True)
    texto = texto.str.replace(r" +", " ", regex=True).str.strip()
    return X_completo, texto


def predecir_con_texto(modelo, X, X_completo, y, texto, idx_train, idx_val):
    X_entrena, X_valida = X.iloc[idx_train], X.iloc[idx_val]
    y_entrena = y[idx_train]
    prediccion_base = predecir_mezcla(
        modelo, X_entrena, y_entrena, X_valida, (0.6, 0.5, 0.4, 0.98)
    )

    log_precios = np.log(y_entrena)
    pesos = np.sqrt(np.median(y_entrena) / y_entrena)
    preparador = clone(modelo.regressor.named_steps["prep"])
    datos_train = preparador.fit_transform(X_completo.iloc[idx_train], log_precios)
    datos_val = preparador.transform(X_completo.iloc[idx_val])
    texto_train, texto_val = texto.iloc[idx_train], texto.iloc[idx_val]

    diccionarios = [
        TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=5000, sublinear_tf=True),
        TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), min_df=4, max_features=6000,
            sublinear_tf=True,
        ),
    ]
    predicciones_texto = []
    for diccionario in diccionarios:
        matriz_train = diccionario.fit_transform(texto_train)
        matriz_val = diccionario.transform(texto_val)
        ridge = Ridge(alpha=75)
        ridge.fit(hstack([datos_train, 12 * matriz_train], format="csr"), log_precios,
                  sample_weight=pesos)
        predicciones_texto.append(
            ridge.predict(hstack([datos_val, 12 * matriz_val], format="csr"))
        )

    palabras_train = diccionarios[0].transform(texto_train)
    palabras_val = diccionarios[0].transform(texto_val)
    reduccion = TruncatedSVD(n_components=36, random_state=SEED)
    palabras_train = reduccion.fit_transform(palabras_train)
    palabras_val = reduccion.transform(palabras_val)
    lightgbm = clone(modelo.regressor.named_steps["gbm"]).set_params(
        num_leaves=15, n_estimators=1200
    )
    lightgbm.fit(np.c_[datos_train, palabras_train], log_precios, sample_weight=pesos)
    predicciones_texto.append(lightgbm.predict(np.c_[datos_val, palabras_val]))

    prediccion_texto = 0.98 * np.exp(np.mean(predicciones_texto, axis=0))
    return 0.99 * np.sqrt(prediccion_base * prediccion_texto)


def evaluar_mezcla_texto(modelo, entrenamiento, X, y, folds):
    X_completo, texto = preparar_anuncios(entrenamiento, X)
    filas = []
    for repeticion, fold, idx_train, idx_val in folds:
        predicciones = predecir_con_texto(modelo, X, X_completo, y, texto, idx_train, idx_val)
        fila = metricas(y[idx_val], predicciones)
        fila["repeticion"] = repeticion
        fila["fold"] = fold
        filas.append(fila)

        if len(filas) % 10 == 0:
            print(f"{len(filas)}/{len(folds)} particiones completas")

    return pd.DataFrame(filas)
