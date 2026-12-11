"""Exporta los anuncios capturados en una fecha al CSV pedido (columnas fijas).

Solo copia lo que el anuncio publica: no imputa nada. Quita teléfonos y correos del texto.
Salida principal: venta, casa/departamento, norte de La Y (inclusion_status == included),
sin duplicados y que no estén ya en el dataset actual (rama correcciones).
Salida de control (<salida>_control.csv): todas las filas venta casa/depto con el motivo del filtro.

Uso: python export_nuevos_v2.py <db> <YYYY-MM-DD> <salida.csv> <ref1.csv> [<ref2.csv> ...]
"""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Igual que export_nuevos, separando lo incluido por el validador territorial de lo que queda en revisión"
import json
import re
import sqlite3
import sys

import pandas as pd

db_path, day, out, *refs = sys.argv[1:]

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
print("capturados en la fecha (todas las clases):", len(df))
print(df.groupby(["source", "operation", "property_type"], dropna=False).size().to_string())

op = df["operation"].fillna("").str.lower()
tipo = df["property_type"].fillna("").str.lower()
df = df[op.str.contains("venta") & tipo.isin(["casa", "departamento"])].copy()


def col(name):
    return df[name] if name in df else pd.Series([None] * len(df), index=df.index)


out_df = pd.DataFrame({
    "url": col("canonical_url").fillna(col("url")),
    "fuente": col("source"),
    "id_fuente": col("source_listing_id"),
    "fecha_captura": col("scraped_at_utc"),
    "tipo": col("property_type").str.lower(),
    "precio_usd": col("price_usd"),
    "area_construida_m2": col("construction_m2"),
    "area_terreno_m2": col("land_m2"),
    "area_total_m2": col("total_m2"),
    "area_util_m2": col("usable_area_m2"),
    "dormitorios": col("bedrooms"),
    "banos_completos": col("bathrooms"),
    "medios_banos": col("half_bathrooms"),
    "parqueaderos": col("parking_spaces"),
    "antiguedad_anios": col("age_years"),
    "alicuota_usd": col("hoa_monthly_usd"),
    "sector": col("sector_normalized").fillna(col("sector_raw")),
    "latitud": col("latitude"),
    "longitud": col("longitude"),
    "titulo": col("title").map(scrub),
    "descripcion": col("description").map(scrub),
})
SPEC = list(out_df.columns)
out_df["estado_filtro"] = col("inclusion_status")
out_df["motivo_filtro"] = col("exclusion_reason")

out_df = out_df.sort_values("fecha_captura", ascending=False)
out_df = out_df.drop_duplicates("url")
out_df = out_df[~(out_df["id_fuente"].notna() & out_df.duplicated(["fuente", "id_fuente"]))]

known_urls, known_ids = set(), set()
for ref in refs:
    cur = pd.read_csv(ref, dtype=str, encoding="utf-8-sig")
    for c in ("canonical_url", "url"):
        if c in cur:
            known_urls |= set(cur[c].dropna())
    if "source" in cur and "source_listing_id" in cur:
        known_ids |= set(zip(cur["source"], cur["source_listing_id"]))
out_df["en_dataset_actual"] = [
    int(u in known_urls or (f, str(i)) in known_ids)
    for u, f, i in zip(out_df["url"], out_df["fuente"], out_df["id_fuente"])
]

control = out.replace(".csv", "_control.csv")
out_df.to_csv(control, index=False, encoding="utf-8")
ok = out_df[(out_df["estado_filtro"] == "included") & (out_df["en_dataset_actual"] == 0)]
ok[SPEC].to_csv(out, index=False, encoding="utf-8")

print("\nventa casa/depto únicos:", len(out_df))
print("estado_filtro:", out_df["estado_filtro"].value_counts(dropna=False).to_dict())
print("motivos exclusión:", out_df["motivo_filtro"].value_counts().head(10).to_dict())
print("ya en dataset actual:", int(out_df["en_dataset_actual"].sum()))
print("\nCSV final (norte de La Y y nuevos):", len(ok))
print(ok.groupby(["fuente", "tipo"]).size().to_string() if len(ok) else "(vacío)")
