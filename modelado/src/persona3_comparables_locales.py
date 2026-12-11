"""Medianas de precio por m² a partir de anuncios reales del fold de entrenamiento."""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Calcula medianas de precio por m² de los anuncios reales del fold de entrenamiento para usarlas como referencia local"

import numpy as np
import pandas as pd
from sklearn.base import clone

from modelo_persona2 import preparacion_v2
from protocolo import X_y, metricas


VARIABLES_COMPARABLES = ("precio_m2_comparables", "cantidad_comparables")
MIN_COMPARABLES = 5
MAX_COMPARABLES = 10
TOLERANCIA_AREA = 0.25


def _campos_comparacion(anuncios):
    campos = anuncios[[
        "cv_group", "property_type", "sector_normalized", "parish", "area_principal_origen",
    ]].fillna("").copy()
    # Ambas fuentes representan área construida; el área total del portal se compara aparte.
    campos["area_principal_origen"] = campos["area_principal_origen"].replace(
        {"construida_texto": "construida"}
    )
    return campos.to_numpy(dtype=str).T


def _elegir_vecinos(candidatos, diferencia_area, recencia, grupos):
    orden = np.lexsort((recencia[candidatos], diferencia_area[candidatos]))
    ordenados = candidatos[orden]
    _, primera_aparicion = np.unique(grupos[ordenados], return_index=True)
    return ordenados[np.sort(primera_aparicion)[:MAX_COMPARABLES]]


def referencias_locales(referencias, consultas):
    """Calcula dos predictores y registra si la mediana viene de sector o parroquia."""
    grupos, tipos, sectores, parroquias, origenes = _campos_comparacion(referencias)
    area_ref = referencias["area_principal_m2"].to_numpy(dtype=float, na_value=np.nan)
    precio_ref = referencias["price_usd"].to_numpy(dtype=float, na_value=np.nan)
    validas = (grupos != "") & (area_ref > 0) & np.isfinite(area_ref)
    validas &= (precio_ref > 0) & np.isfinite(precio_ref)
    precio_m2 = np.divide(precio_ref, area_ref, out=np.full(len(area_ref), np.nan), where=validas)
    fechas = pd.to_datetime(referencias["capture_date"], errors="coerce")
    recencia = fechas.rank(ascending=False, na_option="bottom").to_numpy()

    area_consulta = consultas["area_principal_m2"].to_numpy(dtype=float, na_value=np.nan)
    consultas_campos = _campos_comparacion(consultas).T
    filas = []
    for (grupo, tipo, sector, parroquia, origen), area in zip(consultas_campos, area_consulta):
        mediana, cantidad, fuente = np.nan, 0, "insuficiente"
        if np.isfinite(area) and area > 0 and tipo and origen:
            diferencia = np.abs(area_ref - area) / area
            similares = validas & (tipos == tipo) & (origenes == origen)
            similares &= (grupos != grupo) & (diferencia <= TOLERANCIA_AREA)
            for nombre, ubicacion, ubicaciones in (
                ("sector", sector, sectores), ("parroquia", parroquia, parroquias),
            ):
                if not ubicacion:
                    continue
                candidatos = np.flatnonzero(similares & (ubicaciones == ubicacion))
                vecinos = _elegir_vecinos(candidatos, diferencia, recencia, grupos)
                cantidad = max(cantidad, len(vecinos))
                if len(vecinos) >= MIN_COMPARABLES:
                    mediana, cantidad, fuente = np.median(precio_m2[vecinos]), len(vecinos), nombre
                    break
        filas.append((mediana, cantidad, fuente))
    return pd.DataFrame(filas, index=consultas.index, columns=[*VARIABLES_COMPARABLES, "fuente"])


def evaluar_comparables_locales(modelo_base, entrenamiento, folds):
    """Ajusta el mismo LightGBM con las dos variables adicionales en cada fold."""
    X, y = X_y(entrenamiento)
    modelo_local = clone(modelo_base).set_params(
        regressor__prep=preparacion_v2(extra_num=VARIABLES_COMPARABLES),
    )
    filas = []
    for repeticion, fold, tr, va in folds:
        anuncios_train = entrenamiento.iloc[tr]
        datos_train = referencias_locales(anuncios_train, anuncios_train)
        datos_val = referencias_locales(anuncios_train, entrenamiento.iloc[va])
        X_train = X.iloc[tr].join(datos_train[list(VARIABLES_COMPARABLES)])
        X_val = X.iloc[va].join(datos_val[list(VARIABLES_COMPARABLES)])
        modelo = clone(modelo_local).fit(X_train, y[tr])
        filas.append({
            "repeticion": repeticion,
            "fold": fold,
            **metricas(y[va], modelo.predict(X_val)),
            "nivel_sector_pct": 100 * datos_val["fuente"].eq("sector").mean(),
            "nivel_parroquia_pct": 100 * datos_val["fuente"].eq("parroquia").mean(),
            "sin_referencia_pct": 100 * datos_val["fuente"].eq("insuficiente").mean(),
        })
    return pd.DataFrame(filas)
