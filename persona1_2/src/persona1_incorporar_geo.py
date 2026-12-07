"""Persona 1 — Incorporación de la extracción propia de Geo Propiedades del 7-dic-2026.

Entrada : data/imports/2026-12-07-geo/geo_nuevos_2026-12-07.csv (600 fichas capturadas hoy
          con el scraper del grupo, robots.txt en modo enforce, 1 solicitud cada ~3 s)
          data/training/2026-12-07-pame/viviendas_norte_quito_v20261207.csv (base validada)
          data/training/2026-11-30-remediado/auditoria/ledger_filas.csv (historial completo)
Salida  : data/training/2026-12-07-pame/viviendas_norte_quito_v20261207b.csv
          persona1_2/resultados/tablas/p1b_*.csv

Reglas (en orden, cada una se cuenta):
  1. Venta, casa/departamento, USD, precio > 0.
  2. Validador territorial del equipo = "included" (pin individual al norte de La Y en
     parroquia admitida). Los "needs_review" (pin en franja de incertidumbre, conflictos de
     superficie/precio) NO se admiten.
  3. La URL ya está en la base validada -> es la misma vivienda (recaptura): se conserva la
     fila existente.
  4. Historial: si la URL fue excluida o puesta en cuarentena antes, solo se admite cuando la
     nueva captura resuelve ESE motivo. Único motivo resoluble con una captura propia:
     "precio_historico_sin_recaptura_acreditada". Los demás (pares ambiguos, pin compartido,
     tipo fuera del universo, etc.) siguen fuera.
  5. Deduplicación por características contra TODA la base (entrenamiento y prueba) y dentro
     de las nuevas: mismo tipo, precio, dormitorios y superficie ±3 %. Si coincide con una
     vivienda existente, se descarta la nueva.
  Las filas admitidas entran SOLO a entrenamiento; la prueba (186) no cambia.

Uso (desde la raíz): python persona1_2/src/persona1_incorporar_geo.py

# Nota sobre uso de IA (guía del curso): redactado con ayuda de Claude (Anthropic).
# Prompt: "Integra la nueva extracción de Geo con las mismas reglas de admisión, historial
# de exclusiones y deduplicación contra entrenamiento y prueba, sin tocar la prueba".
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from shapely.geometry import shape

from persona1_validacion import VOCAB, _norm, area_desde_texto, sha256
from remediacion_distancias import haversine

ROOT = Path(__file__).resolve().parents[2]
P12 = ROOT / "persona1_2"
NUEVO = ROOT / "data/imports/2026-12-07-geo/geo_nuevos_2026-12-07.csv"
BASE = ROOT / "data/training/2026-12-07-pame/viviendas_norte_quito_v20261207.csv"
LEDGER = ROOT / "data/training/2026-11-30-remediado/auditoria/ledger_filas.csv"
OUT = ROOT / "data/training/2026-12-07-pame/viviendas_norte_quito_v20261207b.csv"
TAB = P12 / "resultados/tablas"
RESOLUBLE = {"precio_historico_sin_recaptura_acreditada"}


def distancias(lat, lon):
    hitos = {k: tuple(v["point"]) for k, v in yaml.safe_load(
        (ROOT / "config/hitos_norte.yaml").read_text()).items() if isinstance(v, dict)}
    la_y = shape(json.loads((ROOT / "config/la_y.geojson").read_text())["geometry"]).centroid
    hitos["dist_intercambiador_la_y_km"] = (la_y.y, la_y.x)
    out = {k: haversine((lat, lon), p) for k, p in hitos.items()}
    out["dist_north_la_y_km"] = haversine((lat, lon), (la_y.y, lon))
    return out


def main():
    base = pd.read_csv(BASE)
    g = pd.read_csv(NUEVO)
    log = [("0. Fichas de Geo capturadas el 7-dic", len(g))]
    g = g[(g.operation == "venta") & g.property_type.isin(["casa", "departamento"])
          & (g.price_currency == "USD") & (g.price_usd > 0)]
    log.append(("1. Venta de casa/departamento con precio total en USD", len(g)))
    g = g[g.inclusion_status == "included"]
    log.append(("2. Validador territorial del equipo: incluida (norte de La Y)", len(g)))
    rec = g.canonical_url.isin(base.canonical_url)
    g = g[~rec]
    log.append((f"3. No es recaptura de una vivienda ya en la base ({int(rec.sum())} recapturas)", len(g)))

    led = pd.read_csv(LEDGER, usecols=["canonical_url", "decision", "motivo"])
    led = led[led.canonical_url.isin(g.canonical_url)]
    previo = led.groupby("canonical_url").agg(decisiones=("decision", lambda s: "|".join(sorted(set(s)))),
                                              motivos=("motivo", lambda s: "|".join(sorted(set(map(str, s))))))
    g = g.merge(previo, left_on="canonical_url", right_index=True, how="left")

    def admisible(r):
        if pd.isna(r.decisiones):
            return True, "sin_historial"
        if "maestro" in r.decisiones:
            return False, "ya_representada_en_maestro"
        mot = set(r.motivos.split("|")) - {"nan"}
        if mot and mot <= RESOLUBLE:
            return True, "precio_recapturado_hoy_resuelve_exclusion"
        return False, "exclusion_previa_no_resuelta:" + "|".join(sorted(mot))

    dec = g.apply(admisible, axis=1, result_type="expand")
    g["admitida_historial"], g["motivo_historial"] = dec[0], dec[1]
    g[["canonical_url", "decisiones", "motivos", "motivo_historial"]].to_csv(
        TAB / "p1b_historial_nuevas.csv", index=False)
    g = g[g.admitida_historial]
    log.append(("4. Historial: sin exclusión previa o con motivo resuelto por la nueva captura", len(g)))

    # --------------------------------------------------- mapeo al esquema de la base
    filas = []
    for r in g.itertuples(index=False):
        texto = _norm(f"{r.title or ''} . {r.description or ''}")
        d = distancias(r.latitude, r.longitude) if pd.notna(r.latitude) else {}
        constr_txt = area_desde_texto(texto) if pd.isna(r.construction_m2) else np.nan
        fila = {
            "property_id": hashlib.md5(r.canonical_url.encode()).hexdigest(),
            "canonical_url": r.canonical_url, "source": "geo",
            "source_listing_id": str(r.source_listing_id), "capture_date": "2026-12-07",
            "capture_at": r.scraped_at_utc, "snapshot_id": np.nan, "price_currency": "USD",
            "price_usd": float(r.price_usd), "geo_band": "norte", "geo_basis": "pin_urbano",
            "quality_flags": "[]", "property_type": r.property_type,
            "sector_normalized": r.sector_normalized if pd.notna(r.sector_normalized) else r.parish,
            "parish": r.parish, "construction_m2": r.construction_m2, "land_m2": r.land_m2,
            "total_m2": r.total_m2, "usable_area_m2": r.usable_area_m2,
            "terrace_area_m2": np.nan, "patio_area_m2": np.nan, "bedrooms": r.bedrooms,
            # 'bathrooms' del normalizador = baños completos declarados (los medios van aparte)
            "full_bathrooms": r.bathrooms, "half_bathrooms": r.half_bathrooms,
            "parking_spaces": r.parking_spaces, "age_years": r.age_years,
            "property_condition": r.property_condition, "unit_floor": r.floor, "floors": r.floors,
            "hoa_monthly_usd": r.hoa_monthly_usd,
            **{c: {True: 1.0, False: 0.0, "True": 1.0, "False": 0.0}.get(getattr(r, c), np.nan)
               for c in ["elevator", "gated", "security_24h", "terrace", "balcony", "patio",
                         "storage", "pool", "gym"]},
            "latitude": r.latitude, "longitude": r.longitude, **d,
            "split_group": None, "split": "train",
            "texto_disponible": float(len(texto) > 20),
            **{c: float(bool(re.search(p, texto))) if len(texto) > 20 else np.nan for c, p in VOCAB.items()},
            "_constr_txt": constr_txt,
        }
        filas.append(fila)
    n = pd.DataFrame(filas)
    n["split_group"] = n["property_id"]
    # Mismas reglas de valores imposibles y de superficie principal que la base
    for col in ["construction_m2", "total_m2"]:
        n.loc[(n[col] < 30) & (n.bedrooms >= 2), col] = np.nan
    n.loc[(n.property_type == "departamento") & (n.bedrooms > 10), "bedrooms"] = np.nan
    rec_txt = n.construction_m2.isna() & n._constr_txt.notna() & ~(n._constr_txt > 1.5 * n.total_m2)
    constr = n.construction_m2.where(n.construction_m2.notna(), n._constr_txt.where(rec_txt))
    n["area_principal_m2"] = constr.fillna(n.total_m2)
    n["area_principal_origen"] = np.select([n.construction_m2.notna(), rec_txt, n.total_m2.notna()],
                                           ["construida", "construida_texto", "total_portal"], "sin_dato")
    n = n.drop(columns="_constr_txt")

    # --------------------------------------------------- deduplicación por características
    def clave(df):
        area = df.construction_m2.fillna(df.total_m2)
        return df.property_type + "|" + df.price_usd.round(0).astype(str) + "|" + df.bedrooms.astype(str), area
    kb, ab = clave(base)
    kn, an = clave(n)
    dup_base, dup_split = [], []
    for i in range(len(n)):
        m = (kb == kn.iloc[i]) & ((ab - an.iloc[i]).abs() <= 0.03 * np.maximum(ab, an.iloc[i]))
        dup_base.append(bool(m.any()))
        dup_split.append("|".join(sorted(base.loc[m, "split"].unique())) if m.any() else "")
    n["dup_base"], n["dup_split"] = dup_base, dup_split
    n[["property_id", "canonical_url", "dup_base", "dup_split"]].to_csv(TAB / "p1b_dedup_nuevas.csv", index=False)
    log.append((f"5a. Sin duplicado por características en la base "
                f"({sum(dup_base)} coinciden; {sum('test' in s for s in dup_split)} con prueba)",
                int((~n.dup_base).sum())))
    n = n[~n.dup_base].drop(columns=["dup_base", "dup_split"])
    kn, an = clave(n)
    dup_int = pd.Series(False, index=n.index)
    for i in range(len(n)):
        for j in range(i):
            if kn.iloc[i] == kn.iloc[j] and abs(an.iloc[i] - an.iloc[j]) <= 0.03 * max(an.iloc[i], an.iloc[j]):
                dup_int.iloc[i] = True
    n = n[~dup_int.values]
    log.append(("5b. Sin duplicados internos entre las nuevas", len(n)))

    n["cv_group"] = n["property_id"]
    n["dataset_version"] = "v20261207b"
    out = pd.concat([base.assign(dataset_version="v20261207b"), n[base.columns]], ignore_index=True)
    out = out.sort_values("property_id").reset_index(drop=True)
    assert out.property_id.is_unique and out.canonical_url.is_unique
    assert (out.split == "test").sum() == (base.split == "test").sum()
    out.to_csv(OUT, index=False)
    conteo = pd.DataFrame(log, columns=["paso", "filas"])
    conteo.to_csv(TAB / "p1b_conteos_incorporacion_geo.csv", index=False)
    meta = {"version": "v20261207b", "archivo_nuevo": str(NUEVO.relative_to(ROOT)),
            "sha256_nuevo": sha256(NUEVO), "sha256_salida": sha256(OUT),
            "filas_salida": len(out), "train": int((out.split == "train").sum()),
            "test": int((out.split == "test").sum()), "nuevas_admitidas": len(n),
            "nuevas_por_tipo": n.property_type.value_counts().to_dict()}
    (TAB / "p1b_metadatos.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(conteo.to_string(index=False)); print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
