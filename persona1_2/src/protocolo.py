"""Protocolo compartido entre Persona 2 y Persona 3.

Contiene TODO lo que debe ser idéntico para que la comparación estadística sea válida:
  * versión del dataset y cómo cargarlo
  * lista de predictores (y columnas que NUNCA entran al modelo)
  * partición entrenamiento / prueba (histórica, conservada)
  * folds repetidos 10x10 con grupos (cv_group) guardados en disco
  * funciones de métricas en escala original (USD)

Persona 3:  from protocolo import *   (ver docs/entrega_persona3.md)

# Nota sobre uso de IA (guía del curso): módulo redactado con ayuda de Claude
# (Anthropic). Prompt: "Crea un módulo con el protocolo común (datos, predictores,
# folds repetidos agrupados y métricas en USD) para que dos técnicas se comparen
# con exactamente las mismas viviendas en cada fold".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)

ROOT = Path(__file__).resolve().parents[2]   # raíz del repositorio
P12 = ROOT / "persona1_2"
DATASET_VERSION = "v20261207b"
DATA_PATH = ROOT / f"data/training/2026-12-07-pame/viviendas_norte_quito_{DATASET_VERSION}.csv"
FOLDS_PATH = P12 / "resultados/particiones/folds_10x10_train.csv"
SPLIT_PATH = P12 / "resultados/particiones/split_train_test.csv"

SEED = 202610          # semilla única del proyecto (período 202610)
N_REPEATS = 10
N_FOLDS = 10
TARGET = "price_usd"

# ---------------------------------------------------------------- predictores
AREA_COLS = ["construction_m2", "total_m2", "land_m2", "usable_area_m2",
             "terrace_area_m2", "patio_area_m2", "area_principal_m2"]
COUNT_COLS = ["bedrooms", "full_bathrooms", "half_bathrooms", "parking_spaces",
              "age_years", "unit_floor", "floors"]
MONEY_COLS = ["hoa_monthly_usd"]
GEO_COLS = ["latitude", "longitude", "dist_intercambiador_la_y_km",
            "dist_bicentenario_km", "dist_borde_norte_carolina_km",
            "dist_metro_labrador_km", "dist_metro_inaquito_km",
            "dist_metro_jipijapa_km", "dist_north_la_y_km"]
BOOL_COLS = ["elevator", "gated", "security_24h", "terrace", "balcony", "patio",
             "storage", "pool", "gym"]
CAT_COLS = ["property_type", "sector_normalized", "parish", "property_condition",
            "area_principal_origen"]
# Indicadores extraídos del texto del anuncio por Persona 1 (vocabulario fijo; NaN = sin texto)
TXT_COLS = ["texto_disponible", "txt_estudio", "txt_terraza", "txt_jardin", "txt_piscina",
            "txt_gimnasio", "txt_bbq", "txt_vista", "txt_remodelado", "txt_estrenar", "txt_lujo",
            "txt_suite", "txt_chimenea", "txt_duplex", "txt_ascensor", "txt_guardiania",
            "txt_conjunto", "txt_bodega", "txt_balcon", "txt_patio", "txt_amoblado",
            "txt_credito", "txt_oportunidad", "txt_para_remodelar", "txt_comunal", "txt_sauna",
            "txt_acabados", "txt_servicio", "txt_family", "txt_walkin", "txt_parqueo_visitas",
            "txt_independiente", "txt_esquinera"]
NUM_COLS = AREA_COLS + COUNT_COLS + MONEY_COLS + GEO_COLS
PREDICTORES = NUM_COLS + BOOL_COLS + TXT_COLS + CAT_COLS

# Columnas que se conservan para auditoría pero NUNCA entran a X:
EXCLUIDAS = ["price_usd", "price_currency", "property_id", "canonical_url", "source",
             "source_listing_id", "capture_date", "capture_at", "snapshot_id",
             "geo_band", "geo_basis", "quality_flags", "split_group", "split",
             "cv_group", "dataset_version"]
assert not set(PREDICTORES) & set(EXCLUIDAS)


def cargar_datos() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    assert (df["dataset_version"] == DATASET_VERSION).all()
    return df


def cargar_train_test():
    """Devuelve (train, test) con índices reiniciados. NO usar test hasta la evaluación final."""
    df = cargar_datos()
    train = df[df.split == "train"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    return train, test


def X_y(df: pd.DataFrame):
    return df[PREDICTORES].copy(), df[TARGET].to_numpy(dtype=float)


# ---------------------------------------------------------------- folds
def generar_folds(train: pd.DataFrame) -> pd.DataFrame:
    """Repeated group k-fold: los grupos (cv_group) se barajan con SEED+r y se reparten
    en N_FOLDS. Devuelve una fila por vivienda y repetición con su fold de validación."""
    grupos = np.array(sorted(train["cv_group"].unique()))
    filas = []
    for r in range(N_REPEATS):
        rng = np.random.default_rng(SEED + r)
        perm = rng.permutation(grupos)
        fold_de = {g: i % N_FOLDS for i, g in enumerate(perm)}
        for pid, g in zip(train["property_id"], train["cv_group"]):
            filas.append({"property_id": pid, "repeticion": r, "fold": fold_de[g]})
    return pd.DataFrame(filas)


def cargar_folds(train: pd.DataFrame):
    """Lista de (repeticion, fold, idx_entrenamiento, idx_validacion) con índices
    posicionales sobre `train` (tal como lo devuelve cargar_train_test)."""
    folds = pd.read_csv(FOLDS_PATH)
    pos = pd.Series(np.arange(len(train)), index=train["property_id"])
    salida = []
    for (r, k), g in folds.groupby(["repeticion", "fold"]):
        val = pos.loc[g["property_id"]].to_numpy()
        tr = np.setdiff1d(np.arange(len(train)), val)
        salida.append((int(r), int(k), tr, val))
    return salida


def cv_splits(train: pd.DataFrame):
    """Iterable (idx_train, idx_val) para pasar como `cv=` a GridSearchCV / learning_curve."""
    return [(tr, va) for _, _, tr, va in cargar_folds(train)]


# ---------------------------------------------------------------- métricas
def metricas(y_true, y_pred) -> dict:
    """Métricas en escala original (USD). MAPE y coberturas en PORCENTAJE (0-100)."""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    ape = np.abs(y_pred - y_true) / np.abs(y_true)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": r2_score(y_true, y_pred),
        # sklearn devuelve fracción (0.20 = 20 %); se multiplica por 100 explícitamente
        "MAPE": 100 * mean_absolute_percentage_error(y_true, y_pred),
        "MdAPE": 100 * float(np.median(ape)),
        "dentro_5": 100 * float(np.mean(ape <= 0.05)),
        "dentro_10": 100 * float(np.mean(ape <= 0.10)),
        "dentro_20": 100 * float(np.mean(ape <= 0.20)),
    }
