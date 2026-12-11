# Vivienda en venta al norte de La Y, Quito

El proyecto reúne anuncios de casas y departamentos en venta al norte de La Y, en Quito. El modelo usa esos anuncios para estimar el precio que pide el vendedor. La base SQLite conserva las consultas, las tarjetas de los anuncios, las capturas, los errores y las decisiones de revisión. El [informe de extracción](reports/scraping_report.md) explica cómo se recopilaron los datos.

## Modelo de precio de oferta · entrega ML 202610

Abra el [notebook ejecutado y su guía de defensa](notebooks/modelo_precios_quito.ipynb). El [plan sellado](resultados/modelo_2026-11-30/plan_F1.json), la [comparación emparejada](resultados/modelo_2026-11-30/comparacion_pareada.csv) y las [métricas del test](resultados/modelo_2026-11-30/metricas_test.json) permiten auditar la selección y la evaluación. El insumo canónico del modelo es el CSV sellado del 30 de noviembre. El flujo de análisis comienza en C00 y utiliza los scripts importables del repositorio.

### Abrir desde Colab con acceso privado

Desde Google Colab, use Archivo → Abrir cuaderno → Subir y seleccione el archivo `modelo_precios_quito.ipynb`, o ábralo desde el Drive autorizado. Antes de ejecutar C00, prepare el directorio desde un cuaderno auxiliar en la misma sesión o una celda temporal de preparación. Comparta una única carpeta persistente de resultados para este proyecto y corte en los tres modos. Al trasladar la entrega desde Windows, copie **todo** `resultados/modelo_2026-11-30/`, incluido el sello existente, y compruebe su huella. Ejecutar todo con sello completo verifica los archivos y reproduce los resultados. La corrida inicial corresponde al historial anterior al sello.

~~~python
import os
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")
privado = Path("/content/drive/MyDrive/quito-ml-privado")
privado.mkdir(exist_ok=True)
raiz = privado / "proyecto"
estado = privado / "resultados" / "modelo_2026-11-30"
os.environ["QUITO_ROOT"] = str(raiz)
os.environ["QUITO_RESULTADOS"] = str(estado)
~~~

1. **Subida manual.** Prepare un ZIP privado con la estructura de la lista de entrega inferior y con el estado completo. Suba ese ZIP al Drive personal si excede la memoria del navegador. Para una subida de archivo desde el equipo use el siguiente bloque. La extracción comprueba rutas y conserva los bytes. En una reconexión se reutiliza el directorio persistente.
2. **Drive.** Copie el proyecto autorizado bajo `privado/proyecto`. Si el estado entregado está en la carpeta relativa de resultados del proyecto, use esa misma carpeta para `QUITO_RESULTADOS` de manera consistente en todos los modos. Mantenga el directorio en Drive al desconectar el runtime.
3. **Clon privado.** El propietario puede habilitar acceso de lectura al repositorio privado desde Colab Secrets. El bloque posterior usa la credencial solo en el proceso de Git. Restaure por separado los artefactos privados, incluido el sello, desde su copia persistente.

~~~python
from google.colab import files
import io, zipfile
subida = files.upload()
assert len(subida) == 1
with zipfile.ZipFile(io.BytesIO(next(iter(subida.values())))) as paquete:
    for miembro in paquete.infolist():
        destino = (raiz / miembro.filename).resolve()
        if not destino.is_relative_to(raiz.resolve()) or destino.exists() and destino.is_file():
            raise ValueError("Compruebe la ruta y use la carpeta persistente existente si ya está restaurada.")
    paquete.extractall(raiz)
del subida
~~~

Para el clon, sustituya el propietario y repositorio por los de su organización. El token fino de solo lectura debe limitarse a ese repositorio. El proceso utiliza una URL limpia y desactiva los gestores de credenciales persistentes.

~~~python
from google.colab import userdata
import os, subprocess, tempfile
from pathlib import Path
url = "https://github.com/PROPIETARIO/REPOSITORIO.git"
with tempfile.TemporaryDirectory() as td:
    script = Path(td) / "askpass"
    script.write_text('#!/bin/sh\ncase "$1" in *Username*) echo x-access-token;; *) printf "%s\\n" "$QUITO_GIT_TOKEN";; esac\n')
    script.chmod(0o700)
    entorno = dict(os.environ, GIT_ASKPASS=str(script), GIT_TERMINAL_PROMPT="0")
    entorno["QUITO_GIT_TOKEN"] = userdata.get("QUITO_REPO_READ")
    try:
        proc = subprocess.run(["git", "-c", "credential.helper=", "clone", "--quiet", url, str(raiz)],
                              env=entorno, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if proc.returncode:
            raise RuntimeError("Revise el permiso de lectura y el directorio de destino.")
    finally:
        entorno.pop("QUITO_GIT_TOKEN", None)
~~~

Para usar la **entrega ya evaluada**, compruebe que el estado de Drive corresponde al que recibió antes de abrir el notebook. Si se restauró el ZIP bajo la raíz, asigne `estado = raiz / "resultados/modelo_2026-11-30"` y `os.environ["QUITO_RESULTADOS"] = str(estado)`. Utilice siempre esa ubicación canónica. El siguiente bloque comprueba el sello y los vectores. Instale las versiones del proyecto con el Python del kernel. Si el runtime requiere reiniciar tras instalar, repita el montaje, las rutas y esta comprobación.

~~~python
import hashlib, json, sys, subprocess
sello = json.loads((estado / "test_usado.flag").read_text())
assert sello["estado"] == "completo"
assert hashlib.sha256((estado / "predicciones_test.parquet").read_bytes()).hexdigest() == sello["predicciones_sha"]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-r", str(raiz / "requirements.txt")])
~~~

### Entorno y uso local

El runtime de construcción y reproducción es Windows x64, Python 3.13.5 en CPU, con el kernel Jupyter de un entorno independiente. Versiones de análisis: NumPy 2.2.6, pandas 2.2.3, SciPy 1.15.3, scikit-learn 1.6.1, PyArrow 19.0.1, Matplotlib 3.10.3 y joblib 1.5.1. C00 verifica las firmas de RMSE, one-hot, frecuencia mínima, salida dispersa, t-SNE e imputación. La verificación específica del servicio alojado de Google Colab y de las reconexiones reales en Drive está pendiente. Los tiempos locales quedan en los JSON de tiempo bajo resultados. La evidencia de IA figura en C00 y en el [Prompt B original](prompt_colab_modelo.md).

~~~powershell
py -3.13 -m venv .venv-modelo
.\.venv-modelo\Scripts\python -m pip install -r requirements.txt
.\.venv-modelo\Scripts\python -m ipykernel install --prefix .venv-modelo --name quito-modelo
.\.venv-modelo\Scripts\python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=quito-modelo --ExecutePreprocessor.timeout=3600 notebooks/modelo_precios_quito.ipynb
~~~

Para estimar nuevas ofertas, ejecute desde la raíz, con la misma versión de scikit-learn. `nuevas` es un DataFrame privado de viviendas nuevas con los atributos brutos documentados, los booleanos explícitos y los faltantes preservados. Los módulos de `scripts/` deben estar disponibles para deserializar el modelo. Cargue únicamente el joblib entregado y verificado con `congelacion.json`.

~~~python
import json, joblib
from pathlib import Path
d = Path("data/training/2026-11-30-remediado")
a = Path("resultados/modelo_2026-11-30")
columnas = json.loads((d / "colab_handoff.json").read_text())["approved_features"]
modelo = joblib.load(a / "modelo_final.joblib")
ofertas_usd = modelo.predict(nuevas.loc[:, columnas])
~~~

### Procedencia del corte

Las capturas del 21, 25 y 30 de noviembre de 2026 acreditan ventas individuales de casas y departamentos al norte de La Y. Los precios corresponden a ofertas publicadas. La admisión territorial requiere un pin fiable o evidencia de parroquia admisible. Los cinco casos de parroquia ambigua conservan NA. La deduplicación combina identidad, capturas, atributos y dictamen de pares. Se separaron los casos dudosos antes de partir por grupo. Consulte el [informe del corte](data/training/2026-11-30-remediado/informe.md), la [cartografía](docs/geography_sources.md), las [reglas de identidad](docs/deduplication.md) y la [auditoría histórica de condiciones](docs/source_audit.md).

Los registros de corrida del corte documentan concurrencia 1, intervalo configurado 2,05 s, mínimo 2 s y `robots_policy=ignore`. La configuración general del proyecto fija 2,9 s con jitter 0,30. La diferencia entre configuración general y corridas observadas importa para su interpretación. Plusvalía restringe el uso de herramientas externas, iCasas restringe la extracción o compilación y Doomos documenta restricciones de recorrido. La evidencia histórica de acceso público no otorga un derecho general de redistribución. El archivo sellado enumera altas, errores y retiros por portal. [Corridas verificadas](data/training/2026-11-30-remediado/auditoria/corridas.csv) · [Configuración](config/scraping.yaml)

Catálogos históricos. [Geo Propiedades Ecuador](https://geopropiedadesecuador.com/propiedades/quito/carcelen/casas-en-venta) · [VirtuxEstate](https://virtuxestate.com/status/en-venta/) · [Arrienda y Vende](https://arriendayvende.com/busqueda-avanzada/) · [AC Real Estate](https://acrealestateuio.com/venta/) · [Doomos Ecuador](https://www.doomos.com.ec/inmuebles/quito/zona/el-condado) · [Plusvalía](https://www.plusvalia.com/venta/departamentos/pichincha/quito/ponceano) · [TuPropiedad.ec](https://tupropiedad.ec/mas-propiedades/departamentos-de-venta-en-el-norte-de-quito/) · [Pichincha Inmobiliario](https://bienesinmuebles.pichincha.com/propiedades/departamento/quito) · [iCasas Ecuador](https://www.icasas.ec/venta/departamentos/quito/norte-quito)

### Lista de entrega y acceso

El propietario puede crear en GitHub un repositorio con visibilidad **Private**, revisar colaboradores y verificar desde una sesión sin autenticar que el contenido requiere autorización. Revise la selección explícita antes de añadir archivos. El análisis se entrega localmente.

- Código y documentación del modelo: `notebooks/modelo_precios_quito.ipynb`, `scripts/{validar_F0_modelo,plan_modelo_quito,modelo_quito,experimento_quito,analisis_quito,informe_quito}.py`, `README.md`, `requirements.txt`, `prompt_colab_modelo.md` y los documentos de procedencia indicados.
- Solo en almacenamiento privado autorizado: maestro CSV, diccionario, mapa, contrato JSON/YAML, manifiesto, informe y los anexos de auditoría usados en F0/C05. Mantenga el ledger y los pares con identificadores bajo custodia restringida. Son suficientes el CSV canónico y los anexos explícitos enumerados en `AUDITS` y `HASHES` del validador. Preserve la carpeta entregada para reproducir el informe.
- Material agregado compartible dentro del equipo: figuras, métricas, embudos, comparación, plan, rondas, linaje y checklist. Las predicciones individuales, OOF, folds, cachés con estimadores, modelos, mapas y sello permanecen en la copia privada persistente. Restaure el estado completo al cambiar de máquina. Cada equipo debe apuntar al mismo directorio de custodia por corte.
- Excluya de cualquier publicación HTML, fotos, capturas brutas, bases SQLite, contactos, texto libre de anuncios, credenciales, tokens, cachés privados y filas de predicciones individuales. Para reproducir la extracción histórica use las instrucciones de adquisición siguientes y los scripts del corte. Para ejecutar el modelo basta el corte cerrado.


## Corte estricto y sellado para Colab

El corte `2026-11-30-remediado` reúne viviendas individuales en venta al norte de La Y, con precio total en USD y evidencia propia por ficha. La franja sur se entrega en un anexo de auditoría. El maestro conserva los faltantes originales y los atributos observados. [Parquet](data/training/2026-11-30-remediado/viviendas_limpias.parquet) · [CSV](data/training/2026-11-30-remediado/viviendas_limpias.csv) · [Validación](data/training/2026-11-30-remediado/auditoria/validacion.json)

En Colab, carga el Parquet y selecciona los predictores mediante `approved_features`. Usa `price_usd` como objetivo, `split` para seleccionar train y `split_group` para respetar los grupos en validación cruzada. Ajusta imputación, codificación, escalado y selección de variables dentro de `sklearn.pipeline.Pipeline` en cada fold de train. Conserva test para la evaluación final. [Contrato de entrega](data/training/2026-11-30-remediado/colab_handoff.json) · [Mapa sellado](data/training/2026-11-30-remediado/split_map.csv) · [Manifiesto SHA-256](data/training/2026-11-30-remediado/manifest.json)

El auditor local vuelve a derivar la procedencia, los grupos, la partición y los predictores a partir de las capturas selladas. También verifica las tres mutaciones en memoria.

~~~powershell
.\.venv\Scripts\python scripts/auditar_corte_ml.py --inventario
.\.venv\Scripts\python scripts/validar_corte_colab.py data/training/2026-11-30-remediado
~~~

La adquisición usa el agente del proyecto y registra los estados HTTP en SQLite, con un trabajador por dominio, intervalo de al menos dos segundos y parada inmediata ante una barrera. La reanudación por error de transporte se limita a solicitudes sin respuesta HTTP. [Embudo por fuente](data/training/2026-11-30-remediado/auditoria/embudo_fuentes.csv) · [Cartografía y distancias](docs/geography_sources.md)

## Cortes históricos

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
