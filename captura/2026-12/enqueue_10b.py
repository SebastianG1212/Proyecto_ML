"""Prepara la segunda tanda del 2026-12-10 en la base del raspador (cambios reversibles).

- icasas: encola catálogos públicos de CASAS en venta del norte (la configuración solo traía departamentos).
- geo: deja primero las fichas pendientes de casas; las demás pasan a 'diferida_10b'.
Uso: python enqueue_10b.py <db> prepare|restore
"""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Encola catálogos públicos de casas en venta del norte en iCasas y prioriza las fichas de casas en Geo, con cambios reversibles"
import sqlite3
import sys

sys.path.insert(0, ".")
from quito_scraper.storage import enqueue_query  # noqa: E402

db_path, action = sys.argv[1:]
db = sqlite3.connect(db_path)
if action == "prepare":
    with db:
        for slug in ("norte-quito", "inaquito", "kennedy", "jipijapa", "cochapamba", "rumipamba",
                     "belisario-quevedo", "el-condado", "carcelen", "ponceano", "cotocollao",
                     "san-isidro-del-inca", "monteserrin", "quito-tenis", "comite-del-pueblo"):
            enqueue_query(db, "icasas", "sector", f"https://www.icasas.ec/venta/casas/quito/{slug}")
        cur = db.execute(
            """UPDATE discovered_urls SET state='diferida_10b' WHERE source='geo' AND state='pending'
            AND url NOT IN (SELECT url FROM discoveries WHERE source='geo'
                            AND json_extract(card,'$.category') LIKE 'Casa%')"""
        )
        print("geo diferidas:", cur.rowcount)
elif action == "restore":
    with db:
        print("urls restauradas:", db.execute(
            "UPDATE discovered_urls SET state='pending' WHERE state='diferida_10b'").rowcount)
        print("páginas restauradas:", db.execute(
            "UPDATE pages SET state='pending' WHERE state='diferida_10b'").rowcount)
print(db.execute("SELECT source,state,count(*) FROM discovered_urls WHERE source IN ('geo','icasas') GROUP BY 1,2").fetchall())
