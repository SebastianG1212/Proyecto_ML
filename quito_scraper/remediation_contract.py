"""Esquema observado, lista blanca y estratificación agrupada para Colab."""

import json
import math

import numpy as np
import pandas as pd

from .remediation_evidence import PHYSICAL
from .remediation_geo import DISTANCES
from .schema import FIELDS

SEED = 20261125
TARGET_FRACTION = .18
APPROVED = ("property_type", "sector_normalized", "parish", *PHYSICAL, "latitude", "longitude", *DISTANCES)
PROHIBITED = (
    "price_usd", "price_currency", "precio_por_m2", "precio_por_m2_construido", "precio_por_m2_total",
    "price_per_m2", "usd_m2", "quality_flags", "price_source", "price_date", "price_changed",
    "canonical_url", "url", "property_id", "source_listing_id", "listing_id", "internal_id",
    "snapshot_id", "run_id", "split_group", "split", "matrix_row", "source", "sources", "*_source",
    "capture_date", "capture_at", "scraped_at_utc", "geo_band", "geo_basis", "construction_year",
    "title", "description", "address", "address_hint", "sector_raw", "features_json", "text", "texto_crudo",
    "raw_text", "html", "price_quantile",
)
MASTER_COLUMNS = (
    "property_id", "canonical_url", "source", "source_listing_id", "capture_date", "capture_at",
    "snapshot_id", "price_currency", "price_usd", "geo_band", "geo_basis", "quality_flags",
    *APPROVED, "split_group", "split",
)
TEXT_COLUMNS = {
    "property_id", "canonical_url", "source", "source_listing_id", "capture_date", "capture_at",
    "snapshot_id", "price_currency", "geo_band", "geo_basis", "quality_flags", "property_type",
    "sector_normalized", "parish", "property_condition", "split_group", "split",
}
BOOLEAN = {"elevator", "gated", "security_24h", "terrace", "balcony", "patio", "storage", "pool", "gym"}
INTEGER = {"bedrooms", "full_bathrooms", "half_bathrooms", "parking_spaces", "age_years", "unit_floor", "floors"}


def master_frame(records):
    frame = pd.DataFrame(records, columns=MASTER_COLUMNS)
    return cast_master(frame)


def cast_master(frame):
    types = {
        name: "string" if name in TEXT_COLUMNS else "boolean" if name in BOOLEAN
        else "Int64" if name in INTEGER else "float64"
        for name in frame.columns
    }
    return frame.astype(types)


def partition(records, developed, prior_test):
    """Preserva test elegible y completa con grupos de URLs nuevas no exploradas."""
    records = sorted(records, key=lambda r: r["property_id"])
    frame = pd.DataFrame(records)
    if frame.empty:
        return {}, {}, pd.DataFrame(columns=["property_type", "price_quantile", "total", "train", "test"])
    frame["price_quantile"] = frame.groupby("property_type")["price_usd"].transform(
        lambda v: pd.qcut(v, min(5, v.nunique()), labels=False, duplicates="drop").fillna(0).astype("int64")
    )
    strata = frame[["property_type", "price_quantile"]].value_counts().sort_index()
    ordered_strata = list(strata.index)
    index = {key: i for i, key in enumerate(ordered_strata)}
    vectors = {}
    pool, preserved = [], []
    roles = {}
    priority = dict(zip(sorted(frame.split_group.unique()), np.random.default_rng(SEED).random(frame.split_group.nunique()), strict=True))
    for group, rows in frame.groupby("split_group", sort=True):
        lineage = {identifier for identifiers in rows.lineage for identifier in identifiers}
        member_elegible = all(
            not row.explored or bool(set(row.lineage) & prior_test) for row in rows.itertuples()
        )
        eligible = not bool(lineage & developed) and member_elegible and not any(rows.development_overlap)
        counts = np.zeros(len(strata), dtype=int)
        for row in rows.itertuples():
            counts[index[(row.property_type, row.price_quantile)]] += 1
        vectors[group] = counts
        if eligible and lineage & prior_test:
            preserved.append(group)
            roles[group] = "test_previo_elegible"
        elif eligible:
            pool.append(group)
            roles[group] = "grupo_nuevo_no_explorado"
        else:
            roles[group] = "desarrollo_o_inventario_previo"
    total = len(frame)
    target = int(TARGET_FRACTION * total + .5)
    cap = math.floor(.20 * total)
    floor = math.ceil(.15 * total)
    desired = np.asarray(strata) * TARGET_FRACTION
    selected = set(preserved)
    observed = sum((vectors[g] for g in selected), np.zeros(len(strata), dtype=int))

    def cost(counts):
        size_penalty = (counts.sum() - target) ** 2 / max(target, 1)
        return size_penalty + np.sum((counts - desired) ** 2 / np.maximum(desired, 1))

    pending = set(pool)
    while pending:
        choices = [g for g in pending if observed.sum() + vectors[g].sum() <= cap]
        if not choices:
            break
        best = min(choices, key=lambda g: (cost(observed + vectors[g]), priority[g], g))
        variation = observed + vectors[best]
        if observed.sum() >= floor and cost(variation) >= cost(observed):
            break
        selected.add(best)
        pending.remove(best)
        observed = variation
    assignment = {g: "test" if g in selected else "train" for g in vectors}
    split_strata = pd.DataFrame([
        {"property_type": kind, "price_quantile": q + 1, "total": int(strata.iloc[i]),
         "train": int(strata.iloc[i] - observed[i]), "test": int(observed[i])}
        for i, (kind, q) in enumerate(ordered_strata)
    ])
    return assignment, roles, split_strata


def nulls(frame, columns):
    return {
        col: {"nulos": int(frame[col].isna().sum()),
              "pct_nulo": round(float(frame[col].isna().mean()) * 100, 4) if len(frame) else None}
        for col in columns
    }


def dictionary(frame):
    rows = []
    groups = list(frame.groupby(["source", "property_type"], sort=True))
    for col in frame:
        typ = str(frame[col].dtype)
        unit, definition = "", "Metadato de identificación, evidencia o partición"
        if col in FIELDS:
            _, unit, definition = FIELDS[col]
        if col in DISTANCES:
            unit, definition = "km", "Haversine a hito fijo o al paralelo de La Y, solo con pin individual verificado"
        if col == "full_bathrooms":
            unit, definition = "baños completos", "Cantidad explícita o deducible de desglose de baños"
        if col == "unit_floor":
            unit, definition = "planta", "Nivel de la unidad con evidencia explícita en su ficha"
        if col == "sector_normalized":
            definition = "Barrio explícito del catálogo o parroquia acreditada"
        if col == "age_years":
            definition = "Edad explícita o derivada de año de construcción y fecha de captura"
        zero = (
            "False exige negación explícita" if col in BOOLEAN else "0 indica planta baja explícita" if col == "unit_floor"
            else "0 exige valor explícito; edad también se deriva del año" if col in INTEGER or col == "hoa_monthly_usd"
            else "0 km si coincide con la referencia" if col in DISTANCES else "sin interpretación de cero"
        )
        basis = "ficha propia SQLite/JSONL o derivación geográfica documentada" if col in APPROVED else "ledger y mapa sellado"
        stats = nulls(frame, [col])[col]
        by_source_type = {
            f"{source}/{kind}": {"total": len(group), **nulls(group, [col])[col]}
            for (source, kind), group in groups
        }
        rows.append({
            "column": col, "unit": unit, "dtype": typ, "definition": definition, "origin": basis,
            "semantics_zero": zero, **stats, "allow_in_X": col in APPROVED,
            "coverage_by_source_type": json.dumps(by_source_type, separators=(",", ":")),
        })
    return pd.DataFrame(rows)


def coverage(frame):
    rows = []
    for (source, kind), group in frame.groupby(["source", "property_type"], sort=True):
        for name, numbers in nulls(group, APPROVED).items():
            rows.append({"source": source, "property_type": kind, "column": name, "total": len(group), **numbers})
    return pd.DataFrame(rows, columns=["source", "property_type", "column", "total", "nulos", "pct_nulo"])


def contract(frame):
    return {
        "target": "price_usd", "group_col": "split_group", "split_col": "split", "seed": SEED,
        "approved_features": list(APPROVED), "prohibited_columns": list(PROHIBITED),
        "master_parquet": "viviendas_limpias.parquet", "master_csv": "viviendas_limpias.csv",
        "split_map": "split_map.csv", "schema": "feature_schema.yaml", "manifest": "manifest.json",
        "null_coverage": nulls(frame, APPROVED),
        "train_null_coverage": nulls(frame.loc[frame.split.eq("train")], APPROVED),
        "coverage_by_source_and_type": "auditoria/cobertura_por_fuente_tipo.csv",
        "preprocessing": {
            "scope": "Ajustar imputación, codificación, escalado y selección filter dentro de sklearn.pipeline.Pipeline en cada fold",
            "cv": "Usar solo train y respetar split_group en cada fold",
            "test": "Mantener sellado hasta la evaluación final del proyecto",
        },
    }
