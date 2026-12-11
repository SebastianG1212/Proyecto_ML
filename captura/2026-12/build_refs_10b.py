"""Junta todas las URL e ids de fuente que ya existen en la rama origin/correcciones.

Lee cada CSV de data/ en esa rama (sin cambiar de rama) y guarda un CSV con
columnas canonical_url, source, source_listing_id para usarlo como referencia.
Uso: python build_refs_10b.py <repo> <salida.csv>
"""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Junta todas las URL e ids de fuente que ya están en la rama correcciones para no volver a traer esos anuncios"
import io
import subprocess
import sys

import pandas as pd

repo, out = sys.argv[1:]
ref = "origin/correcciones"
names = subprocess.run(
    ["git", "-C", repo, "ls-tree", "-r", "--name-only", ref, "data/"],
    capture_output=True, text=True, check=True,
).stdout.split()
urls, ids = set(), set()
URL_COLS = ("canonical_url", "url", "enlace", "source_url", "url_fuente")
for n in names:
    if not n.endswith(".csv"):
        continue
    raw = subprocess.run(["git", "-C", repo, "show", f"{ref}:{n}"], capture_output=True, check=True).stdout
    try:
        df = pd.read_csv(io.BytesIO(raw), dtype=str, encoding="utf-8-sig", on_bad_lines="skip")
    except Exception as exc:  # noqa: BLE001
        print("omitido", n, exc)
        continue
    for c in df.columns:
        if c in URL_COLS or c.endswith("_url"):
            urls |= {u.strip() for u in df[c].dropna() if str(u).startswith("http")}
    for s, i in (("source", "source_listing_id"), ("fuente", "id_fuente")):
        if s in df and i in df:
            ids |= {(a, b) for a, b in zip(df[s], df[i]) if isinstance(a, str) and isinstance(b, str)}
rows = [{"canonical_url": u, "source": None, "source_listing_id": None} for u in sorted(urls)]
rows += [{"canonical_url": None, "source": a, "source_listing_id": b} for a, b in sorted(ids)]
pd.DataFrame(rows).to_csv(out, index=False, encoding="utf-8")
print("urls:", len(urls), "ids:", len(ids))
