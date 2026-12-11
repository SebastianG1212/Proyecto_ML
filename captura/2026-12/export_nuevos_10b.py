"""Segunda tanda del 2026-12-10: exporta anuncios nuevos con las mismas columnas que la primera.

Igual que export_nuevos_v2.py (no imputa nada, tapa teléfonos y correos), pero:
- toma lo capturado desde <desde_utc> (ISO, comparación de texto);
- quita todo lo que ya está en las referencias (dataset de la rama correcciones y
  los CSV de la primera tanda: principal y _revisar), por URL o por (fuente, id_fuente);
- escribe <salida>.csv (estado included del validador territorial) y
  <salida>_revisar.csv (needs_review, sin los que el motivo ubica al sur de La Y o en La Carolina).

Uso: python export_nuevos_10b.py <db> <desde_utc> <salida.csv> <ref1.csv> [<ref2.csv> ...]
"""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Exporta la segunda tanda quitando lo que ya está en el repositorio, tapando teléfonos y correos, y separando lo que queda en revisión"
import json
import re
import sqlite3
import sys

import pandas as pd

db_path, since, out, *refs = sys.argv[1:]

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<![\d$.,])(?:\+?\s?593[\s().-]*0?|\(?0)[2-79]\)?(?:[\s.-]?\d){7,8}(?![\d,])|(?<![\d.,$])\d{9,13}(?![\d.,])")
SOUTH = re.compile(r"sur de La Y|La Carolina|fuera de las 32 parroquias|Zona excluida", re.I)


def scrub(text):
    if not isinstance(text, str):
        return text
    return PHONE.sub("[omitido]", EMAIL.sub("[omitido]", text))


d = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
rows = [json.loads(p) for (p,) in d.execute("SELECT payload FROM normalized")]
rows = [r for r in rows if str(r.get("scraped_at_utc", "")) >= since]
df = pd.DataFrame(rows)
print("capturados desde", since, "(todas las clases):", len(df))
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
            known_urls |= set(cur[c].dropna().str.strip())
    for s, i in (("source", "source_listing_id"), ("fuente", "id_fuente")):
        if s in cur and i in cur:
            known_ids |= {(a, b) for a, b in zip(cur[s], cur[i]) if isinstance(a, str) and isinstance(b, str)}


def norm_id(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v)
    return s[:-2] if s.endswith(".0") else s


out_df["ya_conocido"] = [
    int(u in known_urls or (f, norm_id(i)) in known_ids)
    for u, f, i in zip(out_df["url"], out_df["fuente"], out_df["id_fuente"])
]

control = out.replace(".csv", "_control.csv")
out_df.to_csv(control, index=False, encoding="utf-8")
new = out_df[out_df["ya_conocido"] == 0]
ok = new[new["estado_filtro"] == "included"]
ok[SPEC].to_csv(out, index=False, encoding="utf-8")
rev = new[(new["estado_filtro"] == "needs_review") & ~new["motivo_filtro"].fillna("").str.contains(SOUTH)]
rev[SPEC + ["motivo_filtro"]].to_csv(out.replace(".csv", "_revisar.csv"), index=False, encoding="utf-8")

print("\nventa casa/depto únicos:", len(out_df))
print("estado_filtro:", out_df["estado_filtro"].value_counts(dropna=False).to_dict())
print("ya conocidos (dataset o primera tanda):", int(out_df["ya_conocido"].sum()))
print("\nCSV principal:", len(ok))
print(ok.groupby(["fuente", "tipo"]).size().to_string() if len(ok) else "(vacío)")
print("\nCSV revisar:", len(rev))
print(rev.groupby(["fuente", "tipo"]).size().to_string() if len(rev) else "(vacío)")
