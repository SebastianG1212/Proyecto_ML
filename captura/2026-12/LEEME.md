# Capturas de diciembre (7, 10 y 11 de diciembre de 2026)

Scripts de las tres tandas de anuncios nuevos. Usan el raspador del grupo (`quito_scraper/`): se encolan catálogos, se recorren las fichas (una conexión por portal, pausas de unos 3 segundos) y se exporta un CSV con lo que publica cada anuncio. Se respetó `robots.txt` y no se insistió cuando un portal bloqueó el acceso.

| Script | Para qué sirve |
|---|---|
| `export_geo.py` | Exporta la captura de Geo Propiedades del 7/12 |
| `export_nuevos.py`, `export_nuevos_v2.py` | Exportan la primera tanda (10/12) |
| `build_refs_10b.py` | Junta las URL ya conocidas para no repetirlas |
| `enqueue_10b.py` | Encola la segunda tanda (10/12 b) |
| `export_nuevos_10b.py` | Exporta las tandas 2 y 3 sin lo ya conocido |
| `enqueue_11.py`, `crawl_11.sh` | Encolan y recorren la tercera tanda (11/12) |

Los textos exportados se anonimizaron con `modelado/src/anonimizar_textos.py`.

Ejemplo (tercera tanda), desde la raíz:

```bash
python captura/2026-12/enqueue_11.py data/quito.sqlite3
bash captura/2026-12/crawl_11.sh
python -m quito_scraper normalize
python -m quito_scraper validate
python captura/2026-12/export_nuevos_10b.py data/quito.sqlite3 2026-12-11T00:00 \
  data/imports/2026-12-11-nuevos/nuevos_anuncios_2026-12-11.csv refs.csv
python modelado/src/anonimizar_textos.py data/imports/2026-12-11-nuevos/*.csv
```

Los CSV resultantes están en `data/imports/2026-12-10-nuevos/` y `data/imports/2026-12-11-nuevos/`. Las capturas se hicieron desde un computador del grupo porque los portales bloquean las IP de la nube.
