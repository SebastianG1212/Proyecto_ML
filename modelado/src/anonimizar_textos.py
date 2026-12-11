"""Quita de los textos de anuncios los nombres de asesores/agentes y sus códigos internos,
además de teléfonos y correos que hayan quedado. Se aplica a los CSV de data/imports/ (columnas
titulo y descripcion) y a las bases SQLite de capturas (campos de texto de los payload JSON).
Uso (desde la raíz): python modelado/src/anonimizar_textos.py archivo1 [archivo2 ...]"""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Quita de los textos de anuncios nombres de asesores, sus códigos internos, teléfonos y correos, en los CSV de capturas y en las bases SQLite"
import json, re, sqlite3, sys
from pathlib import Path
import pandas as pd

MAY = r"(?!C[oó]digo\b)[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+"
REGLAS = [
    # "Asesor: Sandra Alvarez", "Agente encargado/a: Nombre Apellido", "Agente encargado Nombre Apellido"
    (re.compile(rf"((?i:asesor(?:a)?|agente(?:\s+encargad[oa](?:/a)?)?)\s*(?i:inmobiliari[oa])?\s*:?\s*)(?:{MAY})(?:\s+{MAY}){{0,2}}"), r"\1[omitido]"),
    # códigos internos del asesor: "Código Goldman: UIO 50220", "Codigo Goldman UIO50185", "UIO50290"
    (re.compile(r"C[oó]digo\s+Goldman\s*:?\s*[A-Z]{0,3}\s?\d+", re.I), "[omitido]"),
    (re.compile(r"\bUIO\s?\d{4,6}\b"), "[omitido]"),
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[omitido]"),
    (re.compile(r"(?<![\d$.,])(?:\+?\s?593[\s().-]*0?|\(?0)9\)?(?:[\s.-]?\d){8}(?![\d,])"), "[omitido]"),
]


def limpiar(t):
    if not isinstance(t, str):
        return t
    for patron, reemplazo in REGLAS:
        t = patron.sub(reemplazo, t)
    return t


def limpiar_json(v):
    if isinstance(v, str):
        return limpiar(v)
    if isinstance(v, list):
        return [limpiar_json(x) for x in v]
    if isinstance(v, dict):
        return {k: limpiar_json(x) for k, x in v.items()}
    return v


def csv(ruta):
    d = pd.read_csv(ruta, dtype=str, keep_default_na=False)
    antes = d.copy()
    for c in ("titulo", "descripcion", "title", "description"):
        if c in d:
            d[c] = d[c].map(limpiar)
    n = int((d != antes).sum().sum())
    if n:
        d.to_csv(ruta, index=False, encoding="utf-8")
    return n


def base(ruta):
    con = sqlite3.connect(ruta); n = 0
    with con:
        for (tabla,) in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
            cols = [r[1] for r in con.execute(f'PRAGMA table_info("{tabla}")') if r[2].upper() in ("TEXT", "")]
            for c in cols:
                filas = con.execute(f'SELECT rowid, "{c}" FROM "{tabla}" WHERE "{c}" IS NOT NULL').fetchall()
                for rowid, v in filas:
                    if not isinstance(v, str):
                        continue
                    try:
                        nuevo = json.dumps(limpiar_json(json.loads(v)), ensure_ascii=False) if v[:1] in "{[" else limpiar(v)
                    except ValueError:
                        nuevo = limpiar(v)
                    if nuevo != v and (v[:1] not in "{[" or json.loads(nuevo) != json.loads(v)):
                        con.execute(f'UPDATE "{tabla}" SET "{c}"=? WHERE rowid=?', (nuevo, rowid)); n += 1
    con.execute("VACUUM"); con.close()
    return n


if __name__ == "__main__":
    for r in sys.argv[1:]:
        print(r, csv(r) if r.endswith(".csv") else base(r), "celdas cambiadas")
