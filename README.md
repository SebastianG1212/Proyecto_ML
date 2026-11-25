# Vivienda en venta al norte de La Y, Quito

Este repositorio construye un dataset de precios de oferta de casas y departamentos a partir de fichas públicas. La base SQLite incluida guarda el historial de consultas, tarjetas, capturas, errores y decisiones. El informe de la extracción está en [reports/scraping_report.md](reports/scraping_report.md).

## Dataset integrado para entrenamiento

El corte ampliado conserva el ID y la partición de las viviendas del corte de referencia. Sus matrices mantienen el orden de los 41 predictores. El maestro incorpora la URL, la fuente, la fecha del precio y el origen de los atributos añadidos. [Corte ampliado](data/training/2026-11-25-ampliado/informe.md) · [Crecimiento por fuente](reports/source_yield.csv)

Con la instantánea local de SQLite del corte ampliado, ambos comandos reconstruyen la entrega sin conexión.

~~~powershell
.\.venv\Scripts\python -m quito_scraper all
.\.venv\Scripts\python -m quito_scraper.training
~~~

El comando `python -m quito_scraper.growth --freeze` sella la base una vez concluidas las corridas de adquisición. El corte de referencia se puede reproducir en un directorio aparte con `python -m quito_scraper.training --historical --output RUTA`.

El corte del 25 de noviembre incorpora la base histórica y los CSV de Geo Propiedades Ecuador y Plusvalía. El archivo maestro reúne los atributos observados y la partición de cada vivienda. [Maestro limpio en Parquet](data/training/2026-11-25/viviendas_limpias.parquet) · [Maestro limpio en CSV](data/training/2026-11-25/viviendas_limpias.csv)

Para predecir el precio de oferta en USD, usa `price_usd` como objetivo. Los tres CSV numéricos se leen con el mismo esquema. [Entrenamiento](data/training/2026-11-25/train.csv) · [Validación](data/training/2026-11-25/validation.csv) · [Prueba](data/training/2026-11-25/test.csv)

El corte de referencia identifica la franja urbana de hasta 1 km al sur de La Y. Su informe documenta los duplicados, los filtros y la imputación. [Informe de referencia](data/training/2026-11-25/informe.md)

## Instalación en Windows

Abre esta carpeta en VS Code y elige **Terminal → Nueva terminal → PowerShell**. Se necesita Python 3.11 o superior. La ejecución de entrega utilizó Python 3.13. Los comandos invocan el intérprete del entorno directamente para que funcionen incluso cuando PowerShell restringe la activación de scripts.

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m quito_scraper doctor
.\.venv\Scripts\python -m pytest -q
~~~

Para reconstruir el entorno de la entrega con Python 3.13 en Windows, sustituye el archivo de instalación por requirements-lock.txt. En Linux o macOS usa python3 -m venv .venv y .venv/bin/python en los comandos siguientes. Ejecuta desde la raíz del repositorio.

## Delimitación

El límite sur es una línea este–oeste que pasa por el intercambiador de La Y. Se usa el centroide de su isleta central, con latitud aproximada −0,167606°. La pertenencia territorial se comprueba con los polígonos de las 32 parroquias urbanas del Municipio de Quito. Los valles quedan fuera, incluso cuando el portal usa «Quito» como ciudad de comercialización. La Carolina, Quito Tenis, Iñaquito o cualquier otro rótulo de búsqueda requieren evidencia espacial suficiente. Las fichas limítrofes pasan a revisión. El procedimiento, fuentes y archivos cartográficos están en [docs/methodology.md](docs/methodology.md).

## Ejecución

~~~powershell
.\.venv\Scripts\python -m quito_scraper sources
.\.venv\Scripts\python -m quito_scraper discover --source geo --max-pages 3
.\.venv\Scripts\python -m quito_scraper crawl --source geo --limit 20
.\.venv\Scripts\python -m quito_scraper crawl --source virtux --mode full
.\.venv\Scripts\python -m quito_scraper crawl --all
.\.venv\Scripts\python -m quito_scraper all
.\.venv\Scripts\python -m quito_scraper status
~~~

**all** sin selector reconstruye el corte ampliado desde su instantánea local. **all --online** y **crawl --all** ejecutan corridas de red. El perfil de desarrollo procesa como máximo tres páginas y veinte fichas por fuente. **--mode full** usa límites explícitos configurados por portal. **--max-pages 0** procesa la cola de fichas existente. Los presupuestos de las corridas de ampliación quedan en auditoria/corridas.csv.

**Reanudar** consiste en repetir el comando sin --refresh. Puedes interrumpirlo con Ctrl+C. **--retry-errors** vuelve a poner en cola los errores anteriores. Para observar cambios en los catálogos y precios se puede iniciar otra medición con **--refresh**. Este último parámetro conserva las capturas previas. Si deseas un piloto real nuevo sobre la base entregada, utiliza la segunda línea del bloque siguiente.

~~~powershell
.\.venv\Scripts\python -m quito_scraper crawl --source geo --mode full --retry-errors
.\.venv\Scripts\python -m quito_scraper crawl --source geo --max-pages 1 --limit 20 --refresh
.\.venv\Scripts\python -m quito_scraper all
~~~

**Reconstrucción sin Internet** a partir de SQLite. Cada comando posterior incorpora sus prerrequisitos de procesamiento. build y report regeneran todos los derivados con la misma lógica.

~~~powershell
.\.venv\Scripts\python -m quito_scraper doctor --offline
.\.venv\Scripts\python -m quito_scraper normalize
.\.venv\Scripts\python -m quito_scraper validate
.\.venv\Scripts\python -m quito_scraper deduplicate
.\.venv\Scripts\python -m quito_scraper build
.\.venv\Scripts\python -m quito_scraper report
~~~

## Archivos

- **data/quito.sqlite3**. Base relacional, colas, evidencia de descubrimiento y capturas históricas. El archivo se puede explorar con DB Browser for SQLite.
- **data/raw/raw_listings.parquet**. Una fila por captura, con metadatos y JSON de campos originales saneados.
- **data/normalized/normalized_listings.parquet**. Última captura procesada por anuncio y decisión de inclusión.
- **data/final/unique_properties.csv** y **.parquet**. Representantes de los grupos elegibles. El Parquet conserva tipos, nulos y texto. El CSV protege las cadenas que podrían interpretarse como fórmulas en Excel.
- **reports/filter_summary.csv**, **filter_decisions.csv**, **excluded_records.csv**. Embudo, decisión por regla y exclusiones o casos de revisión.
- **reports/duplicate_candidates.csv**, **duplicate_groups.csv**, **duplicate_group_sizes.csv**. Pares, evidencia, miembros y tamaño de grupo.
- **reports/sources.csv**, **scraping_runs.csv**, **search_queries.csv**, **discovery_evidence.csv**, **extraction_errors.csv**. Fuentes, tiempos, URL de cada consulta, páginas, tarjetas y errores.
- **reports/coverage_by_source.csv**, **coverage_by_sector.csv**, **source_by_sector.csv**, **sector_by_type.csv**, **property_types.csv**, **distributions.csv** y **distributions.png**. Anuncios, inmuebles únicos y distribuciones.
- **reports/missing_values.csv**, **quality_summary.csv**, **data_dictionary.csv** y **scraping_report.md**. Diagnóstico y diccionario de todas las columnas finales.
- **reports/manual_review_sample.csv**, **review_history.csv**. Muestra reproducible y registro de revisiones importadas.
- **logs/**. Eventos de solicitudes en JSONL. SQLite conserva los eventos de todas las corridas, incluidos los pilotos.
- **tests/fixtures/**. Fragmentos recortados de HTML real y manifiesto de origen. Las pruebas generan su propia base bajo un directorio temporal.

Las versiones reemplazadas de archivos derivados se conservan en el subdirectorio history del archivo correspondiente. Las escrituras se publican mediante reemplazo atómico. En PowerShell, la siguiente consulta permite inspeccionar los tipos y el número de filas.

~~~powershell
.\.venv\Scripts\python -c "import pyarrow.parquet as p; t=p.read_table('data/final/unique_properties.parquet'); print(t.schema); print(t.num_rows)"
~~~

## Configuración

config/sources.yaml controla los catálogos y las semillas. config/scraping.yaml controla límites, retraso, concurrencia, reintentos, timeout, fecha de referencia, rutas y semilla de auditoría. config/sectors.yaml contiene alias, zonas excluidas y ancho de franja. config/validation.yaml contiene rangos de revisión, tipos aceptados, umbrales de similitud y vecindades de comparación. La unidad geográfica principal siempre queda acotada por la cartografía urbana y La Y. Revisa la auditoría antes de agregar un portal. [Auditoría por fuente](docs/source_audit.md)

Los adaptadores activos leen HTML y datos estructurados publicados. La cola persistente y SQLite registran páginas y fichas. El cliente descarga robots y registra el veredicto y los sitemaps. El perfil de ampliación aplica `robots_policy: ignore`. Ante un desafío o un rechazo de acceso se detiene la fuente. El intervalo mínimo es de 2 segundos. Si una fuente nueva requiere un navegador, se debe verificar su recorrido público antes de activarla.

~~~powershell
.\.venv\Scripts\python -m pip install playwright
.\.venv\Scripts\python -m playwright install chromium
~~~

La entrega usa el área principal. El perfil secundario de Calderón es optativo y guarda sus datos bajo data/secondary y reports/secondary. Para seleccionarlo en una sesión de PowerShell, usa `$env:QUITO_AREA = 'secondary'`. Para volver al estudio desde La Y, usa `$env:QUITO_AREA = 'main'`. La cartografía y los enlaces de consulta están en [las fuentes geográficas](docs/geography_sources.md).

## Revisión de datos y duplicados

Para contrastar automáticamente una segunda representación de los campos de hasta 80 fichas reales ya muestreadas, ejecuta `.\.venv\Scripts\python -m quito_scraper audit --limit 80`. reports/field_audit.csv distingue coincidencias, diferencias, ausencia de valor y ausencia de evidencia independiente. El contraste automático no registra una aprobación humana.

Copia manual_review_sample.csv a un archivo de trabajo. Contrasta los campos con la URL y conserva los identificadores de anuncio y captura. Usa **verificado** o **corregido** en review_status. Escribe las observaciones en observations y un objeto JSON en corrected_fields, por ejemplo {"price_raw":"USD 125000"}. Las correcciones se aplican con el siguiente build sobre la versión de contenido revisada. Para pares usa **confirmada** o **rechazada** en una copia de duplicate_candidates.csv y agrega observations si corresponde. Las fichas RAW se conservan.

~~~powershell
.\.venv\Scripts\python -m quito_scraper import-reviews .\revisiones_fichas.csv
.\.venv\Scripts\python -m quito_scraper import-reviews .\revisiones_pares.csv --pairs
.\.venv\Scripts\python -m quito_scraper build
~~~

## Estados y diagnóstico

- **pending** identifica trabajo reanudable, **screened** una tarjeta amplia fuera del área, **done** una lectura persistida y **failed** un error registrado. **gone** identifica una ficha retirada con HTTP 404 o 410. Las visitas repetidas aparecen en http_events y listing_snapshots.
- **included** indica que se superaron los filtros. **excluded** indica incompatibilidad. **needs_review** indica ambigüedad o contradicción. **extraction_failed** en el informe identifica una URL sin ficha recuperable.
- Un 401, 403, 429 o desafío de acceso detiene la fuente. La pausa queda registrada en pauses y contempla Retry-After. Revisa el acceso antes de reanudar. Un cambio de plantilla se puede investigar en extraction_errors.csv y con los fragmentos de tests.
- Cierra el CSV si Excel lo bloquea durante un build. Dos procesos sobre la misma fuente compiten por un bloqueo de archivo. El procesamiento usa una copia transaccional de SQLite y un bloqueo independiente. Puedes construir un corte coherente mientras el rastreador continúa. reports/manifest.json conserva los hashes, las fechas y el trabajo pendiente del corte.
- Si el comando python apunta a otra instalación, utiliza el ejecutable de .venv indicado arriba. Las fuentes deshabilitadas carecen de un adaptador disponible y sources explica el motivo.
- Un sector sin filas puede reflejar falta de cobertura, anuncios al sur de La Y o ubicaciones imprecisas. Los conteos de tarjetas y de inmuebles representan etapas distintas. Las tablas por fuente distinguen representantes y presencia en cualquier miembro del grupo.

## Ampliar una fuente

Documenta las condiciones y robots, captura una tarjeta y una ficha públicas, identifica los campos y el enlace de paginación observado. Implementa dos funciones específicas en quito_scraper/adapters.py, regístralas en ADAPTERS y configura las semillas del dominio. El descubrimiento devuelve tarjetas, siguiente página y consultas derivadas. La ficha devuelve exclusivamente campos del inmueble y su URL canónica. Añade pruebas de plantilla, precio, ubicación y ausencia de datos. Ejecuta primero una ficha, después veinte y finalmente el catálogo completo.
