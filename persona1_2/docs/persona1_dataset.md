# Persona 1: construcción y calidad del dataset (versiones `v20261207` y `v20261207b`)

Responsable: Pamela Barbosa. Fecha: 7 de diciembre de 2026. Entorno probado: Linux x86-64, Python 3.13, scikit-learn 1.9.1, pandas 3.1.2 y NumPy 2.5.5 (no se probó en Colab).

## 1. Qué archivo es la base que recibimos

| Comprobación | Resultado |
|---|---|
| Archivo adjunto | `viviendas_norte_quito_verificadas.csv`: 1.168 filas × 50 columnas |
| Huella SHA-256 | `7b8b197d784c5a38d408628c24d7c7b3eb0b6efdb6b73e7880a009d8ba70d87e` |
| Coincidencia | Es **idéntico byte a byte** a `data/training/2026-11-30-remediado/viviendas_limpias.csv`, el corte maestro sellado del 30 nov. La misma huella aparece en `resultados/modelo_2026-11-30/test_usado.flag` (`datos`) |
| ¿Maestro, histórico o extracción adicional? | **Maestro del 30 nov.** No es el histórico de 1.689 (`2026-11-25-ampliado`, 88 columnas) ni la extracción de Geo de 634 anuncios |
| Partición | 982 de entrenamiento y 186 de prueba, mismos `split` que el maestro |

## 2. Scraping propio: qué evidencia hay

El repositorio contiene el scraper del grupo (`quito_scraper/`, `config/sources.yaml`, `config/scraping.yaml`) y su base de capturas (`data/quito.sqlite3`, `data/training/2026-11-30-remediado/auditoria/capturas_remediacion.sqlite3`). Las 1.164 viviendas finales provienen de capturas fechadas el **21 nov (283), el 25 nov (201) y el 30 nov (680)** (`capture_date`, ver `resultados/tablas/p1_fuente_por_fecha_captura.csv`). El 30 nov se registraron 14 corridas en `auditoria/corridas.csv` con concurrencia 1 e intervalo de 2,05 s.

| Fuente | Catálogo semilla (ejemplo) | URLs descubiertas | Fichas leídas | Viviendas en el maestro | Viviendas finales |
|---|---|---:|---:|---:|---:|
| Plusvalía | plusvalia.com/venta/departamentos/pichincha/quito/ponceano | 322 | 1.013 | 694 | 694 |
| Geo Propiedades | geopropiedadesecuador.com/propiedades/quito | 592 | 211 | 343 | 340 |
| iCasas | icasas.ec/venta/departamentos/quito/norte-quito | 622 | 432 | 51 | 50 |
| TuPropiedad | tupropiedad.ec/…/departamentos-de-venta-en-el-norte-de-quito | 221 | 149 | 44 | 44 |
| Doomos | doomos.com.ec/inmuebles/quito/zona/el-condado | 184 | 105 | 17 | 17 |
| Arrienda y Vende | arriendayvende.com/busqueda-avanzada | 235 | 159 | 13 | 13 |
| VirtuxEstate | virtuxestate.com/status/en-venta | 27 | 4 | 3 | 3 |
| Pichincha Inmobiliario | bienesinmuebles.pichincha.com/propiedades | 32 | 1 | 3 | 3 |

Fuente de los conteos: `auditoria/embudo_fuentes.csv` y `resultados/tablas/p1_conteos_por_filtro_y_fuente.csv`.

**Limitaciones que hay que decir en la defensa:**
- Las corridas registran `robots_policy=ignore`. El README del grupo reconoce que Plusvalía restringe herramientas externas, que iCasas restringe la extracción y que Doomos limita el recorrido. **No hice scraping nuevo.** Cualquier nueva extracción requiere revisar antes los términos de cada portal.
- La auditoría del equipo del 30 nov (`docs/auditoria_ml_2026-11-30.md`) documenta que el corte histórico dependía de un CSV de Plusvalía sin procedencia propia. El corte del 30 nov conserva solo los precios que concuerdan con una captura propia.
- Los artefactos no guardan HTML, fotos, contactos ni texto libre. En esta versión el texto se usa en memoria y solo se guardan indicadores binarios.

## 3. Zona y criterios de admisión

- **Norte de Quito** = viviendas al norte del paralelo de La Y (−0,167606°) en 12 parroquias urbanas: Carcelén, Cochapamba, Comité del Pueblo, Cotocollao, El Condado, Iñaquito, Jipijapa, Kennedy, La Concepción, Ponceano, Rumipamba y San Isidro del Inca. Los sectores aceptados son 19 (tabla de la sección 6). Se excluyen Calderón, los valles, el Centro y el Sur, además de la franja sur de 63 viviendas, que el equipo separó en un anexo.
- Se admiten casas y departamentos en **venta**, con **precio total en USD**. Arriendos, terrenos, proyectos "desde", cuotas y precios por m² quedaron fuera en el corte del 30 nov (`auditoria/cuarentena.csv`, `casos_prioritarios.csv`).
- El tipo de inmueble y la operación vienen de la ficha capturada (`property_type`, `operation` en las capturas). Los casos ambiguos se resolvieron en `casos_prioritarios.csv`.
- En esta versión volví a comprobar las reglas de admisión: las 1.168 filas las cumplen (paso 1 de la tabla de conteos).

## 4. Reglas de limpieza aplicadas en esta versión

Todas son deterministas, se aplican fila por fila y **anulan el campo, no la vivienda**. Ninguna usa el precio ni los residuos del modelo.

| Regla | Filas afectadas | Efecto |
|---|---:|---|
| Superficie < 30 m² con 2 o más dormitorios → NaN | 3 (dos `construction_m2`, un `total_m2`) | Valor imposible |
| Departamento con más de 10 dormitorios → NaN | 1 (16 dormitorios en 107 m²) | Error de captura |
| Departamento sin área construida y con > 300 m² totales por dormitorio → `total_m2` NaN | 1 (984 m²) | El campo probablemente es el terreno del conjunto |
| Amenidades: True=1, False=0, sin mención=NaN | 9 columnas | "No mencionado" no se confunde con "no tiene" |
| Estacionamientos: se conserva NaN (desconocido) distinto de 0 | 190 NaN, 1 cero | Sin imputación en el archivo |

Detalle por vivienda: `resultados/tablas/p1_correcciones_campos.csv`.

**Superficie principal (`area_principal_m2`).** Se usa el área construida de la ficha cuando existe (819 viviendas). Si falta, se toma el área construida mencionada en el texto del anuncio (51 viviendas; solo frases como "180 m2 de construcción", con valores de 25 a 1.500 m² y nunca más de 1,5 veces el área total). Si tampoco hay, se usa el "área total" del portal (292 viviendas, con incertidumbre sobre su significado). 2 viviendas quedan sin dato. El origen queda en `area_principal_origen`.

**Extracción de variables del texto (feature extraction).** De los títulos y descripciones guardados en las capturas propias se derivan 32 indicadores con un vocabulario fijo definido de antemano (estudio, terraza, jardín, piscina, vista, remodelado, lujo, crédito, oportunidad, etc.), más `texto_disponible`. **No se guarda el texto** y el vocabulario no contiene cifras de precio.

## 5. Duplicados

1. Identidad exacta: 0 duplicados de `property_id`, URL canónica o id del portal.
2. **Candidatos con URL distinta:** mismo tipo, precio, dormitorios y superficie de la ficha. Aparecen **14 pares**. 2 ya tenían un dictamen previo del equipo de "distintos" (`pares_decisiones.csv`, con base en las fichas) y se respetó. Los otros 12 no estaban revisados:
   - **Duplicado probable** (mismo sector, sin conflictos en baños, estacionamientos, antigüedad ni alícuota, y pines a ≤ 0,5 km si existen): **3 pares**. Se elimina la copia con menos campos informados.
   - **Ambiguo**: 9 pares. Se conservan ambos, pero comparten `cv_group` y siempre caen en el mismo fold de CV.
   - **1 par ambiguo cruzaba entrenamiento y prueba** (Plusvalía en prueba y Geo en entrenamiento, misma casa de USD 129.000, 4 dormitorios y 172 m²). Por prudencia se retiró la copia de entrenamiento, para que la prueba no comparta una posible vivienda con el entrenamiento. **Esto significa que la evaluación histórica del 2 dic pudo tener una fuga de, como máximo, 1 de 186 viviendas.**
3. Detalle: `resultados/tablas/p1_pares_duplicados_candidatos.csv`.

## 6. Resultado

| Paso | Total | Plusvalía | Geo | iCasas | TuPropiedad | Doomos | AyV | Virtux | Pichincha |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Maestro recibido | 1.168 | 694 | 343 | 51 | 44 | 17 | 13 | 3 | 3 |
| Admisión | 1.168 | 694 | 343 | 51 | 44 | 17 | 13 | 3 | 3 |
| Sin duplicados exactos | 1.168 | 694 | 343 | 51 | 44 | 17 | 13 | 3 | 3 |
| Sin duplicados probables ni ambiguos cruzados | **1.164** | 694 | 340 | 50 | 44 | 17 | 13 | 3 | 3 |

- **1.164 inmuebles únicos: 438 casas y 726 departamentos. 978 son de entrenamiento y 186 de prueba** (la prueba quedó intacta).
- Diferencia con la base anterior (1.168): −4 viviendas, todas de entrenamiento: 3 duplicados probables y 1 posible duplicado de una vivienda de prueba.
- Cobertura por sector y tipo: `resultados/tablas/p1_cobertura_sector_tipo.csv`. Ponceano (169), El Condado (160), Carcelén (149) y Kennedy (119) concentran el 51 %. Iñaquito (5), El Batán (10) y San Carlos (11) tienen muy pocas viviendas.
- Faltantes principales: área construida 29,6 % (el 74 % en Geo y el 0,8 % en Plusvalía), antigüedad 41 %, baños completos 34 %, lat/lon 30 % y terreno 93 %. Detalle por tipo: `resultados/tablas/p1_faltantes.csv`.

**¿Alcanza para los experimentos?** Sí, para comparar dos técnicas con CV repetida 10×10 (unas 880 viviendas por ajuste). No alcanza para estimar precios con un error de ±5 %. La curva de aprendizaje se aplana desde unas 500 viviendas y faltan atributos clave: terreno en casas, área construida homogénea, piso, estado y microzona.

## 7. Archivos

- Dataset que debe cargar el notebook: **`data/training/2026-12-07-pame/viviendas_norte_quito_v20261207b.csv`** (87 columnas; huella en `resultados/tablas/p1b_metadatos.json`). La versión `v20261207` (1.164 viviendas) se conserva como paso intermedio.
- Diccionario: `persona1_2/resultados/diccionario_datos_v20261207.csv` (definición, unidad, tipo, % de faltantes y uso: predictor, objetivo o auditoría).
- Scripts reproducibles: `python persona1_2/src/persona1_validacion.py` y luego `python persona1_2/src/persona1_incorporar_geo.py` (desde la raíz del repositorio; ninguno hace solicitudes web).

## 8. Incorporación de datos nuevos (versión `v20261207b`)

**Extracción.** El 7 dic 2026 se capturaron 600 fichas de Geo desde el equipo de Pamela, con el scraper del grupo en modo `robots_policy=enforce`, una solicitud cada ~3 s, concurrencia 1, sin autenticación ni CAPTCHA y sin bloqueos (todas con HTTP 200). Geo permite la extracción en robots y términos revisados ese día. No se guardaron páginas, capturas, nombres ni teléfonos: solo los campos del esquema (`data/imports/2026-12-07-geo/geo_nuevos_2026-12-07.csv`, SHA-256 en `p1b_metadatos.json`). Ese archivo crudo **no se versiona**, porque las descripciones de algunos anuncios incluyen teléfonos: se comparte por la carpeta privada del equipo.

**Limpieza** (`persona1_2/src/persona1_incorporar_geo.py`, mismas reglas que la versión anterior):

| Paso | Filas |
|---|---:|
| Fichas de Geo capturadas el 7 dic | 600 |
| Venta de casa o departamento con precio total en USD | 375 |
| Validador territorial del equipo: incluida (norte de La Y) | 184 |
| No es recaptura de una vivienda ya en la base (45 recapturas) | 139 |
| Historial: sin exclusión previa o con motivo resuelto por la nueva captura | 89 |
| Sin duplicado por características en la base (34 coinciden; 3 con viviendas de prueba) | 55 |
| Sin duplicados internos entre las nuevas | **54** |

Las 54 viviendas (33 departamentos y 21 casas) entran solo al **entrenamiento**; la prueba sigue con las mismas 186. Se les aplican las mismas reglas de valores imposibles, indicadores de texto, superficie principal y distancias (hitos de `hitos_norte.yaml`). Detalle: `p1b_conteos_incorporacion_geo.csv` (versionado); `p1b_historial_nuevas.csv` y `p1b_dedup_nuevas.csv` tienen URL por vivienda y no se versionan (se regeneran con el script).

**Resultado:** **1.218 viviendas** (459 casas y 759 departamentos), **1.032 de entrenamiento** y 186 de prueba. Diferencia con la base recibida (1.168): +50 (−4 duplicados y +54 nuevas). Efecto en el modelo: el MAPE de validación pasó de 20,40 % a 20,35 %, lo que confirma que el límite no es el número de filas.
