"""Tercera tanda (2026-12-11): encola catálogos públicos de CASAS del norte aún no recorridos.

- icasas: sectores de casas en venta que no estaban en la cola.
- doomos: zonas del norte que no estaban en la cola.
Solo agrega consultas (enqueue_query es idempotente); no borra ni cambia estados.
Uso: python enqueue_11.py <db>
"""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Encola catálogos públicos de casas del norte que aún no se recorrieron en iCasas y Doomos, sin borrar ni cambiar estados"
import sqlite3
import sys

sys.path.insert(0, ".")
from quito_scraper.storage import enqueue_query  # noqa: E402

db = sqlite3.connect(sys.argv[1])
with db:
    for slug in ("el-inca", "la-concepcion", "san-carlos", "el-bosque", "la-florida", "la-luz",
                 "andalucia", "el-labrador", "ponceano-alto", "agua-clara", "los-laureles"):
        enqueue_query(db, "icasas", "sector", f"https://www.icasas.ec/venta/casas/quito/{slug}")
    for slug in ("kennedy", "cotocollao", "la-concepcion", "el-inca", "comite-del-pueblo", "rumipamba",
                 "cochapamba", "belisario-quevedo", "la-florida", "el-labrador", "andalucia", "san-carlos"):
        enqueue_query(db, "doomos", "sector", f"https://www.doomos.com.ec/inmuebles/quito/zona/{slug}")
print(db.execute("SELECT q.source,p.state,count(*) FROM pages p JOIN search_queries q USING(query_id) "
                 "WHERE q.source IN ('icasas','doomos','tupropiedad') GROUP BY 1,2").fetchall())

# Segunda pasada: slugs reales que publica iCasas y páginas 11-18 del catálogo de casas del norte
# (533 resultados; antes se recorrieron solo las 10 primeras).
if len(sys.argv) > 2 and sys.argv[2] == "pasada2":
    with db:
        for slug in ("amagasi-inca", "concepcion", "san-isidro-inca", "ponceano-", "pusuqui", "mariscal-sucre"):
            enqueue_query(db, "icasas", "sector", f"https://www.icasas.ec/venta/casas/quito/{slug}")
        for n in range(11, 19):
            enqueue_query(db, "icasas", "sector", f"https://www.icasas.ec/venta/casas/quito/norte-quito/p_{n}")
    print("pasada2 encolada")

# Tercera pasada: páginas 11-20 del catálogo de departamentos del norte (antes solo las 10 primeras).
if len(sys.argv) > 2 and sys.argv[2] == "pasada3":
    with db:
        for n in range(11, 21):
            enqueue_query(db, "icasas", "sector", f"https://www.icasas.ec/venta/departamentos/quito/norte-quito/p_{n}")
    print("pasada3 encolada")
