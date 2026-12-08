"""Mezcla exploratoria con comparables por tamaño, ubicación y texto."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics.pairwise import euclidean_distances

from persona3_texto import predecir_con_texto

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


def matriz_similitud(A, B, numericas_A, numericas_B, geo_A, geo_B, similitud_texto):
    distancia_fisica = euclidean_distances(numericas_A, numericas_B, squared=True)
    distancia_geo = euclidean_distances(geo_A, geo_B, squared=True)
    fisica = 0.6 * np.exp(-0.33 * distancia_fisica) + 0.4 * np.exp(-0.12 * distancia_fisica)
    geo = 0.6 * np.exp(-0.30 * distancia_geo) + 0.4 * np.exp(-1.1 * distancia_geo)
    zona = 0.4 * coincidencia(A, B, "parish") + 0.6 * coincidencia(A, B, "sector_normalized")
    tipo = coincidencia(A, B, "property_type")
    return (0.30 + 0.70 * tipo) * (0.30 + fisica) * (
        0.30 + 0.45 * geo + 0.25 * zona + 0.90 * similitud_texto
    )


def predecir_comparables(modelo, X, X_limpio, y, texto, tr, va):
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
    A_texto = codificador.fit_transform(texto.iloc[tr])
    B_texto = codificador.transform(texto.iloc[va])
    K_train = matriz_similitud(
        A, A, A_num, A_num, A_geo, A_geo, (A_texto @ A_texto.T).toarray() ** 2
    )
    K_val = matriz_similitud(
        B, A, B_num, A_num, B_geo, A_geo, (B_texto @ A_texto.T).toarray() ** 2
    )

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
    return 0.99 * base ** 0.75 * comparables ** 0.25
