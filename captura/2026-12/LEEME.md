# Capturas de diciembre (7, 10 y 11 de diciembre de 2026)

Estos scripts se usaron para las tres tandas de anuncios nuevos. Todos se apoyan en el raspador del grupo (`quito_scraper/`): primero se encolan catálogos públicos, luego `python -m quito_scraper crawl` recorre las fichas con una sola conexión por portal y pausas de unos 3 segundos, y al final se exporta un CSV con solo lo que publica cada anuncio. Se respetó `robots.txt`; cuando Plusvalía respondió con un desafío de acceso (403) no se insistió.

| Script | Para qué sirve |
|---|---|
| `export_geo.py` | Exporta la captura de Geo Propiedades del 7/12 sin columnas de contacto |
| `export_nuevos.py`, `export_nuevos_v2.py` | Primera tanda (10/12): exporta lo capturado en el día, sin imputar nada |
| `build_refs_10b.py` | Junta las URL e ids que ya están en el repositorio para no volver a traerlos |
| `enqueue_10b.py` | Segunda tanda (10/12 b): encola catálogos de casas de iCasas y prioriza casas en Geo |
| `export_nuevos_10b.py` | Exporta las tandas 2 y 3 quitando lo ya conocido; separa lo que queda "en revisión" |
| `enqueue_11.py`, `crawl_11.sh` | Tercera tanda (11/12): catálogos de casas del norte en iCasas, Doomos y TuPropiedad |

Los textos exportados pasan por un filtro que tapa teléfonos y correos con `[omitido]`. Después se aplicó `modelado/src/anonimizar_textos.py`, que además quita nombres de asesores y sus códigos internos.

Ejemplo (tercera tanda), desde la raíz:

```bash
python captura/2026-12/enqueue_11.py data/quito.sqlite3
bash captura/2026-12/crawl_11.sh
python -m quito_scraper normalize
python -m quito_scraper validate           # validador territorial (norte de La Y)
python captura/2026-12/export_nuevos_10b.py data/quito.sqlite3 2026-12-11T00:00 \
  data/imports/2026-12-11-nuevos/nuevos_anuncios_2026-12-11.csv refs.csv
python modelado/src/anonimizar_textos.py data/imports/2026-12-11-nuevos/*.csv
```

Los CSV resultantes están en `data/imports/2026-12-10-nuevos/` y `data/imports/2026-12-11-nuevos/`. Las capturas se hicieron desde el computador de una integrante del grupo, no desde la nube, porque los portales bloquean las IP de centros de datos.
