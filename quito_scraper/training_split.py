"""Partición por grupos y transformación numérica ajustada exclusivamente con entrenamiento."""

import random
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from .common import fold

SPLITS = {"train": 0.8, "validation": 0.1, "test": 0.1}
SEED = 20261125
MODEL_NUMBERS = (
    "total_m2",
    "construction_m2",
    "bedrooms",
    "full_bathrooms",
    "half_bathrooms",
    "parking_spaces",
    "age_years",
    "latitude",
    "longitude",
)
CATEGORIES = ("property_type", "sector")


def assign_splits(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["split_group"]].append(r)
    if len(groups) < 3:
        raise ValueError("Se necesitan al menos tres grupos independientes.")

    def counts(group):
        hist = Counter((r["property_type"], r["geo_band"]) for r in group)
        hist["total"] = len(group)
        return hist

    count_all = counts(rows)
    demand = {s: {k: v * f for k, v in count_all.items()} for s, f in SPLITS.items()}
    used = {s: Counter() for s in SPLITS}
    rng = random.Random(SEED)
    tie = {g: rng.random() for g in sorted(groups)}
    assigned = {}

    def incremental_cost(s, hist):
        return sum(n * (2 * (used[s][k] - demand[s][k]) + n) / max(1, demand[s][k]) for k, n in hist.items())

    for g, group in sorted(groups.items(), key=lambda item: (-len(item[1]), tie[item[0]])):
        hist = counts(group)
        s = min(SPLITS, key=lambda name, h=hist: incremental_cost(name, h))
        assigned[g] = s
        used[s].update(hist)
    if set(assigned.values()) != set(SPLITS):
        raise ValueError("La distribución de grupos no permite las tres particiones.")
    for r in rows:
        r["split"] = assigned[r["split_group"]]


def fit_preprocessor(training):
    if training.empty or (training["split"] != "train").any():
        raise ValueError("El ajuste exige exclusivamente filas de entrenamiento.")
    spec = {
        "numeric": {},
        "categories": {},
        "seed": SEED,
        "target": "price_usd",
        "training_rows": len(training),
        "split_fractions": SPLITS,
    }
    for k in MODEL_NUMBERS:
        values = pd.to_numeric(training[k], errors="raise")
        if not values.notna().any():
            continue
        median = values.median()
        by_type = training.assign(_value=values).groupby("property_type")["_value"].median().dropna()
        spec["numeric"][k] = {"median": float(median), "by_type": {t: float(v) for t, v in by_type.items()}}
    for k in CATEGORIES:
        labels = sorted(training[k].dropna().unique().tolist())
        spec["categories"][k] = {v: k + "__" + re.sub(r"\W+", "_", fold(v)).strip("_") for v in labels}
        if len(set(spec["categories"][k].values())) != len(labels):
            raise ValueError(f"Categorías ambiguas tras normalizar {k}")
    spec["features"] = list(transform_features(training, spec).columns)
    return spec


def transform_features(data, spec):
    """Convierte campos físicos observados a X. No accede a la variable objetivo."""
    result = {}
    for field, rule in spec["numeric"].items():
        values = pd.to_numeric(data[field], errors="raise")
        fills = data["property_type"].map(rule["by_type"]).astype(float).fillna(rule["median"])
        result[field] = values.astype(float).fillna(fills)
        result[field + "__faltante"] = values.isna().astype("int8")
    for k, mapping in spec["categories"].items():
        for label, name in mapping.items():
            result[name] = data[k].eq(label).fillna(False).astype("int8")
        result[k + "__otra"] = (~data[k].isin(mapping)).astype("int8")
    result["en_franja_sur"] = data["geo_band"].eq("franja_sur").astype("int8")
    frame = pd.DataFrame(result, index=data.index)
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Quedaron valores faltantes o infinitos en X.")
    return frame[spec["features"]] if "features" in spec else frame
