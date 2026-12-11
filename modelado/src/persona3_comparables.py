"""Mezcla exploratoria con comparables por tamaño, ubicación y texto."""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Agrega al modelo una predicción por comparables (similitud de ubicación, tamaño y texto con las viviendas de entrenamiento) y mézclala con el ensamble"

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import euclidean_distances

from persona3_texto import predecir_con_texto, preparar_anuncios
from protocolo import X_y, metricas

CAMPOS = [
    "area_principal_m2", "construction_m2", "land_m2", "total_m2", "bedrooms",
    "full_bathrooms", "parking_spaces", "age_years", "unit_floor", "hoa_monthly_usd",
]
ESCALAS = np.array([0.65, 1.0, 2.3, 1.0, 1.8, 1.65, 2.0, 1.8, 4.0, 2.0])
CAMPOS_LOG = [
    "area_principal_m2", "construction_m2", "land_m2", "total_m2", "hoa_monthly_usd",
]


def coincidencia(A, B, columna):
    izquierda = A[columna].fillna("").to_numpy()[:, None]
    derecha = B[columna].fillna("").to_numpy()[None, :]
    return (izquierda == derecha).astype(float)


def _componentes_similitud(A, B, numericas_A, numericas_B, geo_A, geo_B):
    distancia_fisica = euclidean_distances(numericas_A, numericas_B, squared=True)
    distancia_geo = euclidean_distances(geo_A, geo_B, squared=True)
    fisica = 0.6 * np.exp(-0.33 * distancia_fisica) + 0.4 * np.exp(-0.12 * distancia_fisica)
    geo = 0.6 * np.exp(-0.30 * distancia_geo) + 0.4 * np.exp(-1.1 * distancia_geo)
    zona = 0.4 * coincidencia(A, B, "parish") + 0.6 * coincidencia(A, B, "sector_normalized")
    tipo = coincidencia(A, B, "property_type")
    return tipo, fisica, geo, zona


def matriz_similitud(A, B, numericas_A, numericas_B, geo_A, geo_B, similitud_texto):
    tipo, fisica, geo, zona = _componentes_similitud(A, B, numericas_A, numericas_B, geo_A, geo_B)
    return _similitud_original((tipo, fisica, geo, zona), similitud_texto)


def _similitud_original(componentes, similitud_texto):
    tipo, fisica, geo, zona = componentes
    return (0.30 + 0.70 * tipo) * (0.30 + fisica) * (
        0.30 + 0.45 * geo + 0.25 * zona + 0.90 * similitud_texto
    )


def _similitud_aditiva(componentes, caracteres, palabras):
    tipo, fisica, geo, zona = componentes
    return (0.35 + 0.65 * tipo) * (
        0.24 + 0.55 * fisica + 0.30 * geo + 0.28 * zona + 1.20 * caracteres
        + 0.60 * palabras ** 2 + 0.50 * fisica * (geo + zona)
    )


def _ajuste_vecinos(A, B, areas_A, areas_B, precios, texto_A, texto_B, prediccion):
    diccionario = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=6000, sublinear_tf=True,
    )
    texto_train = diccionario.fit_transform(texto_A)
    similitud_texto = (diccionario.transform(texto_B) @ texto_train.T).toarray()

    diferencia_area = np.log(areas_B[:, None] / areas_A)
    mediana_dormitorios = A["bedrooms"].median()
    dormitorios_A = A["bedrooms"].fillna(mediana_dormitorios).to_numpy(dtype=float)
    dormitorios_B = B["bedrooms"].fillna(mediana_dormitorios).to_numpy(dtype=float)
    diferencia_dormitorios = np.abs(dormitorios_B[:, None] - dormitorios_A)
    geo_A = A[["latitude", "longitude"]].to_numpy(dtype=float) * 111
    geo_B = B[["latitude", "longitude"]].to_numpy(dtype=float) * 111
    hay_geo = np.isfinite(geo_B).all(axis=1)[:, None] & np.isfinite(geo_A).all(axis=1)
    distancia = euclidean_distances(np.nan_to_num(geo_B), np.nan_to_num(geo_A))
    distancia = np.where(hay_geo, distancia, 15)

    sector = coincidencia(B, A, "sector_normalized").astype(bool)
    sector &= B["sector_normalized"].notna().to_numpy()[:, None]
    parroquia = coincidencia(B, A, "parish").astype(bool)
    parroquia &= B["parish"].notna().to_numpy()[:, None]
    tipo = coincidencia(B, A, "property_type").astype(bool)
    duplicado = (similitud_texto >= 0.92) & (np.abs(diferencia_area) < 0.049)
    duplicado &= (diferencia_dormitorios == 0) & (sector | (distancia < 0.2))

    similitud = np.exp(-2.5 * np.abs(diferencia_area) - 0.35 * diferencia_dormitorios) * (
        0.06 + 0.22 * sector + 0.15 * parroquia + 0.22 * np.exp(-distancia / 1.6)
        + 3.6 * similitud_texto ** 3
    )
    similitud = np.where(tipo & ~duplicado, similitud, 0)
    indices = np.argpartition(similitud, -5, axis=1)[:, -5:]
    seleccion = np.take_along_axis(similitud, indices, axis=1)
    precios_ajustados = precios[indices] * np.exp(0.70 * np.take_along_axis(diferencia_area, indices, axis=1))
    orden = np.argsort(precios_ajustados, axis=1)
    precios_ordenados = np.take_along_axis(precios_ajustados, orden, axis=1)
    pesos = np.take_along_axis(seleccion ** 2 / precios_ajustados, orden, axis=1)
    # La ponderación inversa al precio minimiza el APE ponderado de los cinco comparables.
    mitad = 0.5 * pesos.sum(axis=1)[:, None]
    posicion = np.argmax(np.cumsum(pesos, axis=1) > mitad, axis=1)
    referencia = precios_ordenados[np.arange(len(B)), posicion]
    usar = (seleccion.max(axis=1) >= 0.65) & ((seleccion > 0).sum(axis=1) == 5)
    return np.where(usar, prediccion ** 0.80 * referencia ** 0.20, prediccion)


def predecir_comparables(modelo, X, X_limpio, y, texto, tr, va):
    referencia, _ = _predecir_comparables(modelo, X, X_limpio, y, texto, tr, va, ajustar=False)
    return referencia


def predecir_comparables_ajustados(modelo, X, X_limpio, y, texto, tr, va, *, mismo_tipo=False):
    """Devuelve las predicciones de la mezcla original y de la mezcla ajustada."""
    return _predecir_comparables(modelo, X, X_limpio, y, texto, tr, va,
                                ajustar=True, mismo_tipo=mismo_tipo)


def _predecir_comparables(modelo, X, X_limpio, y, texto, tr, va, ajustar, mismo_tipo=False):
    base = predecir_con_texto(modelo, X, X_limpio, y, texto, tr, va)
    A, B = X_limpio.iloc[tr], X_limpio.iloc[va]
    A_fisica, B_fisica = A[CAMPOS].copy(), B[CAMPOS].copy()
    for datos in (A_fisica, B_fisica):
        datos[CAMPOS_LOG] = np.log1p(datos[CAMPOS_LOG].clip(lower=0))
        datos["age_years"] = np.sqrt(datos["age_years"].clip(lower=0))
    medianas = A_fisica.median().fillna(0)
    A_num = np.c_[
        A_fisica.fillna(medianas).to_numpy() / ESCALAS, 0.22 * A_fisica.isna().to_numpy()
    ]
    B_num = np.c_[
        B_fisica.fillna(medianas).to_numpy() / ESCALAS, 0.22 * B_fisica.isna().to_numpy()
    ]

    A_geo, B_geo = [datos[["latitude", "longitude"]].copy() for datos in (A, B)]
    for columna in ("latitude", "longitude"):
        centro_por_parroquia = A_geo.groupby(A.parish)[columna].median()
        A_geo[columna] = A_geo[columna].fillna(A.parish.map(centro_por_parroquia)).fillna(
            A_geo[columna].median()
        )
        B_geo[columna] = B_geo[columna].fillna(B.parish.map(centro_por_parroquia)).fillna(
            A_geo[columna].median()
        )
    A_geo, B_geo = A_geo.to_numpy() * 111, B_geo.to_numpy() * 111

    codificador = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), min_df=4, max_features=6000, sublinear_tf=True,
    )
    texto_train, texto_val = texto.iloc[tr], texto.iloc[va]
    A_texto = codificador.fit_transform(texto_train)
    B_texto = codificador.transform(texto_val)
    caracteres_train = (A_texto @ A_texto.T).toarray() ** 2
    caracteres_val = (B_texto @ A_texto.T).toarray() ** 2
    cmp_train = _componentes_similitud(A, A, A_num, A_num, A_geo, A_geo)
    cmp_val = _componentes_similitud(B, A, B_num, A_num, B_geo, A_geo)
    K_train = _similitud_original(cmp_train, caracteres_train)
    K_val = _similitud_original(cmp_val, caracteres_val)
    if mismo_tipo:
        K_train *= cmp_train[0]
        K_val *= cmp_val[0]

    area_train = A.area_principal_m2.where(A.area_principal_m2 > 0)
    area_val = B.area_principal_m2.where(B.area_principal_m2 > 0)
    medianas_area = area_train.groupby(A.property_type).median()
    mediana_area = area_train.median()
    area_train = area_train.fillna(A.property_type.map(medianas_area)).fillna(mediana_area)
    area_val = area_val.fillna(B.property_type.map(medianas_area)).fillna(mediana_area)
    ajuste_train = 0.65 * np.log(area_train.to_numpy() / 100)
    ajuste_val = 0.65 * np.log(area_val.to_numpy() / 100)
    precios = y[tr]
    pesos = np.sqrt(np.median(precios) / precios)
    objetivo = np.log(precios) - ajuste_train
    centro = np.average(objetivo, weights=pesos)
    reg = KernelRidge(alpha=0.03, kernel="precomputed")
    reg.fit(K_train, objetivo - centro, sample_weight=pesos)
    comparables = 0.98 * np.exp(centro + ajuste_val + reg.predict(K_val))
    referencia = 0.99 * base ** 0.75 * comparables ** 0.25
    if not ajustar:
        return referencia, None

    palabras = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=9000, sublinear_tf=True)
    A_palabras = palabras.fit_transform(texto_train)
    B_palabras = palabras.transform(texto_val)
    K_train = _similitud_aditiva(cmp_train, caracteres_train, (A_palabras @ A_palabras.T).toarray())
    K_val = _similitud_aditiva(cmp_val, caracteres_val, (B_palabras @ A_palabras.T).toarray())
    if mismo_tipo:
        K_train *= cmp_train[0]
        K_val *= cmp_val[0]
    log_area_train = np.log(area_train.to_numpy() / 100)
    log_area_val = np.log(area_val.to_numpy() / 100)
    objetivo = np.log(precios) - log_area_train
    pesos = (np.median(precios) / precios) ** 0.75
    centro = np.average(objetivo, weights=pesos)
    reg = KernelRidge(alpha=0.60, kernel="precomputed")
    reg.fit(K_train, objetivo - centro, sample_weight=pesos)
    regularizada = 0.98 * np.exp(centro + log_area_val + reg.predict(K_val))
    mezcla = referencia ** 0.75 * regularizada ** 0.25
    ajustada = _ajuste_vecinos(
        A, B, area_train.to_numpy(), area_val.to_numpy(), precios, texto_train, texto_val, mezcla,
    )
    return referencia, ajustada


def evaluar_comparables_ajustados(modelo, entrenamiento, folds):
    """Compara ambas mezclas en las mismas particiones del entrenamiento."""
    X, y = X_y(entrenamiento)
    X_limpio, texto = preparar_anuncios(entrenamiento, X)
    filas = []
    for r, k, tr, va in folds:
        referencia, propuesta = predecir_comparables_ajustados(modelo, X, X_limpio, y, texto, tr, va)
        for nombre, prediccion in (("Mezcla anterior", referencia), ("Mezcla ajustada", propuesta)):
            filas.append({"modelo": nombre, "repeticion": r, "fold": k, **metricas(y[va], prediccion)})
    return pd.DataFrame(filas)
