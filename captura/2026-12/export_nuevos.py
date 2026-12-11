"""Exporta anuncios capturados en una fecha (todas las fuentes) al formato pedido.

Solo copia lo que el anuncio publica: no imputa nada. Quita datos de contacto del texto.
Uso: python export_nuevos.py <db> <fecha YYYY-MM-DD> <dataset_actual.csv> <salida.csv>
"""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Exporta los anuncios capturados en una fecha al formato pedido, sin imputar nada y quitando datos de contacto del texto"
import json
import re
import sqlite3
import sys

import pandas as pd

db_path, day, current_csv, out = sys.argv[1:5]

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<![\d$.,])(?:\+?\s?593[\s().-]*0?|\(?0)[2-79]\)?(?:[\s.-]?\d){7,8}(?![\d,])|(?<![\d.,$])\d{9,13}(?![\d.,])")


def scrub(text):
    if not isinstance(text, str):
        return text
    return PHONE.sub("[omitido]", EMAIL.sub("[omitido]", text))


d = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
rows = [json.loads(p) for (p,) in d.execute("SELECT payload FROM normalized")]
rows = [r for r in rows if str(r.get("scraped_at_utc", "")).startswith(day)]
df = pd.DataFrame(rows)
print("capturados hoy (todas las clases):", len(df))
print(df.groupby(["source", "property_type"], dropna=False).size().to_string())

op = df["operation"].fillna("").str.lower()
tipo = df["property_type"].fillna("").str.lower()
df = df[op.str.contains("venta") & tipo.isin(["casa", "departamento"])].copy()


def first(r, *keys):
    for k in keys:
        v = r.get(k)
        if v is not None and not (isinstance(v, float) and pd.isna(v)):
            return v
    return None


out_df = pd.DataFrame({
    "url": df["canonical_url"].fillna(df.get("url")),
    "fuente": df["source"],
    "id_fuente": df["source_listing_id"],
    "fecha_captura": df["scraped_at_utc"],
    "tipo": df["property_type"].str.lower(),
    "precio_usd": df["price_usd"],
    "area_construida_m2": df["construction_m2"],
    "area_terreno_m2": df["land_m2"],
    "area_total_m2": df["total_m2"],
    "area_util_m2": df["usable_area_m2"],
    "dormitorios": df["bedrooms"],
    "banos_completos": df["bathrooms"],
    "medios_banos": df["half_bathrooms"],
    "parqueaderos": df["parking_spaces"],
    "antiguedad_anios": df["age_years"],
    "alicuota_usd": df["hoa_monthly_usd"],
    "sector": df["sector_normalized"].fillna(df["sector_raw"]),
    "latitud": df["latitude"],
    "longitud": df["longitude"],
    "titulo": df["title"].map(scrub),
    "descripcion": df["description"].map(scrub),
    # columnas extra de control (no son variables del modelo)
    "estado_filtro": df["inclusion_status"],
    "motivo_filtro": df["exclusion_reason"],
})

# Duplicados dentro del CSV: misma URL o mismo (fuente, id)
out_df = out_df.sort_values("fecha_captura", ascending=False)
out_df = out_df.drop_duplicates("url")
out_df = out_df[~(out_df["id_fuente"].notna() & out_df.duplicated(["fuente", "id_fuente"]))]

cur = pd.read_csv(current_csv, usecols=["canonical_url", "source", "source_listing_id"], dtype=str)
known_urls = set(cur["canonical_url"].dropna())
known_ids = set(zip(cur["source"], cur["source_listing_id"]))
out_df["en_dataset_actual"] = [
    int(u in known_urls or (f, str(i)) in known_ids)
    for u, f, i in zip(out_df["url"], out_df["fuente"], out_df["id_fuente"])
]

out_df.to_csv(out, index=False, encoding="utf-8")
print("\nfilas exportadas:", len(out_df))
print(out_df.groupby(["fuente", "tipo"]).size().to_string())
print("\nestado_filtro:", out_df["estado_filtro"].value_counts(dropna=False).to_dict())
print("ya en dataset actual:", int(out_df["en_dataset_actual"].sum()))
ok = out_df[(out_df["estado_filtro"] == "included") & (out_df["en_dataset_actual"] == 0)]
print("incluidas (norte de La Y) y nuevas:", len(ok), ok["tipo"].value_counts().to_dict())
