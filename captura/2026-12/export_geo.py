"""Exporta filas normalizadas de geo capturadas en una fecha dada, sin datos de contacto."""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Exporta las filas normalizadas de Geo capturadas en una fecha, sin columnas de contacto"
import json
import re
import sqlite3
import sys

import pandas as pd

db_path, day, out = sys.argv[1], sys.argv[2], sys.argv[3]

COLS = [
    "source", "source_listing_id", "canonical_url", "scraped_at_utc",
    "operation", "property_type", "price_usd", "price_currency", "price_raw",
    "total_m2", "construction_m2", "land_m2", "usable_area_m2",
    "bedrooms", "bathrooms", "half_bathrooms", "parking_spaces",
    "age_years", "construction_year", "floor", "floors", "property_condition",
    "hoa_monthly_usd", "parish", "sector_raw", "sector_normalized", "neighborhood",
    "latitude", "longitude",
    "balcony", "communal_area", "elevator", "furnished", "garden", "gated",
    "green_areas", "gym", "patio", "pool", "security_24h", "storage", "terrace",
    "features_json", "title", "description",
    "inclusion_status", "exclusion_reason", "validation_errors",
]
CONTACT_KEYS = re.compile(r"phone|telefono|tel[eé]fono|whatsapp|email|correo|contact|agent|broker|seller", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# Teléfonos ecuatorianos: +593 / 09xx / 02-xxx..., con separadores
PHONE = re.compile(r"(?<![\d$.,])(?:\+?\s?593[\s().-]*0?|\(?0)[2-79]\)?(?:[\s.-]?\d){7,8}(?![\d,])|(?<![\d.,$])\d{9,13}(?![\d.,])")


def scrub(text):
    if not isinstance(text, str):
        return text
    return PHONE.sub("[omitido]", EMAIL.sub("[omitido]", text))


d = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
rows = [json.loads(p) for (p,) in d.execute(
    "SELECT n.payload FROM normalized n JOIN listings l USING(listing_id) WHERE l.source='geo'")]
rows = [r for r in rows if str(r.get("scraped_at_utc", "")).startswith(day)]
df = pd.DataFrame(rows)
df = df.drop(columns=[c for c in df.columns if CONTACT_KEYS.search(c)], errors="ignore")
for c in COLS:
    if c not in df.columns:
        df[c] = None
df = df[COLS]
for c in ("title", "description", "features_json", "sector_raw"):
    df[c] = df[c].map(scrub)
df.to_csv(out, index=False, encoding="utf-8-sig")
print(len(df), "filas;", df["operation"].value_counts(dropna=False).to_dict(),
      df["property_type"].value_counts(dropna=False).to_dict(),
      df["inclusion_status"].value_counts(dropna=False).to_dict())
