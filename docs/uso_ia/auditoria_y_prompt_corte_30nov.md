# Fase 1 · Auditoría del dataset actual

**Corte auditado:** `data/training/2026-11-25-ampliado/viviendas_limpias.csv`, versión del 25 de noviembre. Auditoría del 30 de noviembre de 2026. **1.689 viviendas, 88 columnas, nueve portales.** Las huellas de los archivos de salida coinciden con el manifiesto. Distingo la etiqueta de origen del precio, la prueba de que el equipo lo recolectó y la verificación de los demás atributos.

### Alcance y ubicación

| Comprobación | Resultado |
|---|---|
| Tipos y moneda | 624 casas y 1.065 departamentos, todos con `price_usd` positivo y `price_currency = USD`. El maestro carece de `operation`. La operación se reconstruye en las fichas originales. |
| Línea de La Y | Línea este–oeste a −0,167606° de latitud. **1.626** filas `geo_band = norte` y **63** `franja_sur` (3,73 %, hasta 980,30 m). La franja autorizada en la integración anterior se separa del universo académico estricto. |
| Verificación espacial | 1.383 pines cotejados contra el polígono de las 32 parroquias urbanas. Cero pines exteriores, cero a más de 1 km al sur y cero con franja mal asignada. Cero referencias explícitas a zonas excluidas en `sector`/`parish` o en la URL según el catálogo de exclusión. |
| Sin coordenadas | 259 filas respaldadas por una parroquia íntegramente al norte. Otras **47** tienen `geo_basis = dos_parroquias_integramente_al_norte`, parroquia nula y sector genérico. La evidencia histórica respalda «norte» sin resolver el barrio. No asignarles un centroide de barrio. |
| Normalización | 34 etiquetas de sector. Ningún par de etiquetas difiere exclusivamente por mayúsculas, tildes o espacios después de normalizar. Persisten `El Pinar` / `El pinar, Quito`, `El Batán` / `El Batán, Quito` y `Av.↵Eloy Alfaro, Quito` / `Eloy Alfaro, Quito`. Una avenida puede cruzar barrios. Normalizar su escritura y conservar la parroquia corroborada. Los alias documentados incluyen Ponciano → Ponceano, Quito Tennis → Quito Tenis y El Inca → San Isidro del Inca. |
| Cobertura | Ponceano 224, Carcelén 222 y El Condado 214. **16 etiquetas reúnen solo 22 filas**. Con 3 cada una: Granados, Quito y Av. Eloy Alfaro, Quito. Con 2: Centro Norte de Quito y El Pinar. Con 1: Granda Centeno, De los Helechos, Quito; Bellavista, Quito; Santa Lucia, Quito; El Batán; De Los Motilones, Quito; El pinar, Quito; Amazonas, Quito; El Batán, Quito; Marcos Jofre, Quito; La Florida; Eloy Alfaro, Quito. Ninguna parroquia identificada tiene menos de 10. Ponceano Alto, La Carolina y Belisario Quevedo tienen cero filas con esas etiquetas exactas. |
| Venta residencial | **Cuatro** URLs históricas de Plusvalía conservan «renta», incluidas una que describe un departamento de renta y otra que ofrece venta o renta. **Nueve** mencionan terreno, todas etiquetadas como casa. La mención puede describir el lote de una casa. Revisar operación, unidad y precio de cada ficha. Una categoría de venta o el código de la URL no resuelven por sí solos estas contradicciones. |

Criterio para el corte estricto: vivienda individual, venta, importe total en USD, dentro del polígono y desde La Y al norte. También se admite evidencia textual inequívoca de una parroquia íntegramente al norte si falta un pin individual fiable. Excluir Calderón, los valles, Centro y Sur. Un nombre de búsqueda como «Centro Norte» resulta insuficiente por sí solo. [Delimitación y alias](../config/sectors.yaml) · [Método territorial](../quito_scraper/training_import.py)

### Trazabilidad y privacidad

| Evidencia sobre el precio elegido | Corpus completo | Norte estricto |
|---|---:|---:|
| Coincide en URL, portal, día, tipo, operación de venta e importe con una ficha de SQLite | 660 | 629 |
| Coincide adicionalmente con una verificación propia en JSONL | 7 | 7 |
| Solo acreditado por el CSV histórico de Plusvalía para ese enlace y fecha | **1.022** | **990** |
| **Total** | **1.689** | **1.626** |

- **La base de partida académica tiene como máximo 636 filas norteñas con el precio corroborado** (505 en el entrenamiento histórico). El total puede reducirse al verificar los atributos, las condiciones de adquisición, las unidades y los casos de ubicación ambigua. La prueba de una etiqueta no acredita automáticamente los campos heredados de otro anuncio.
- `source`, `canonical_url`, `capture_date` y `price_date` están completos. Faltan `snapshot_id` y `capture_at` en 1.356 filas. El cruce independiente recupera evidencia que el maestro no enlaza directamente. Faltan responsable, método, corridas, transformaciones y condiciones de adquisición del CSV histórico. Conservarlo con hash acredita la integridad del archivo. La autoría requiere evidencia adicional. [Registro de procedencia pendiente](provenance_plusvalia.md)
- Plusvalía aporta 1.136 precios y Geo 463. Juntos aportan **94,67 %**. El resto proviene de iCasas (32), TuPropiedad (24), Doomos (15), Arrienda y Vende (10), Virtux (5), Pichincha (3) y AC (1). Solo hay cuatro días de captura, del 19 al 25 de noviembre de 2026. El histórico del proyecto documenta `robots_policy: ignore`. Para la siguiente adquisición, verificar la vía permitida por fuente y conservar su evidencia. [Auditoría de fuentes](source_audit.md)
- **Privacidad del maestro.** Cero campos de contacto dedicados, cero filas con marcado HTML según la criba y cero correos/teléfonos plausibles tras revisar un falso positivo de teléfono dentro de un `property_id` hexadecimal. La prueba cubrió campos textuales y URLs decodificadas. Los nombres personales en texto o slugs necesitan revisión humana contextual. El repositorio versiona 12 fragmentos HTML de prueba recortados, con documentación de saneamiento. Ninguna imagen PNG/JPG/JPEG/WebP aparece en el índice Git revisado. El repositorio local carece de remoto configurado, por lo que la visibilidad privada en GitHub queda sin verificar. [Alcance de los fragmentos](../tests/fixtures/README.md)

**Embudo reproducible.** Contar candidatos, anuncios y viviendas como unidades distintas.

| Etapa | Entradas y salidas |
|---|---|
| Corte histórico | 758 filas de la base previa + 479 de Geo + 1.704 de Plusvalía = 2.941. Disposición mutuamente excluyente: 884 excluidas, 131 misma identidad, 314 duplicados confirmados, 187 en reserva, 1.425 representantes. Se conserva primera causa y decisión por fila. El proceso anterior a la exportación del CSV adjunto carece de registro propio verificable. |
| Ampliación, saldo después de cada primera regla de salida | 2.959 candidatas → identidad 2.947 → evidencia 2.946 → tipo 2.661 → venta 2.593 → precio 2.556 → unidad 2.362 → consistencia 2.142 → superficie 2.122 → ubicación 1.222 → identidades nuevas 264. |
| Conciliación | De las 1.222 elegibles, 718 enlazan con viviendas previas, 238 quedan en reserva y 2 son duplicados. **1.425 + 264 = 1.689**. Las 2.959 incluyen fichas reexaminadas. Sumarlas a las 2.941 como anuncios únicos inflaría la recolección. |

[Embudo incremental](../data/training/2026-11-25-ampliado/auditoria/embudo.csv) · [Auditoría histórica](../data/training/2026-11-25/informe.md)

### Deduplicación y particiones

| Prueba | Evidencia y alcance |
|---|---|
| Identidad exacta | 0 repeticiones de `property_id`, URL canónica e identidad nativa normalizada por portal. Los 41 predictores de las matrices tampoco producen vectores idénticos repetidos. |
| Separación conocida | 1.149 `split_group`, el mayor con 95 viviendas. Cero grupos cruzados y cero pares registrados con ambos extremos publicados en particiones diferentes en los dos registros de pares. Las particiones históricas contienen 1.343 / 172 / 174 filas. |
| Deduplicación previa | Registro incremental de 721 decisiones `confirmar`, 245 `reservar` y 136 `posible`. Son aristas entre anuncios, incluidas identidades recapturadas. No equivalen a 721 viviendas eliminadas. |
| Criba espacial independiente | Mismo tipo y dormitorios, ≤50 m, diferencia de precio ≤5 % y de un metraje homólogo ≤3 % respecto al mayor, sin conflicto conocido de piso, baños completos o parqueos. **1 par**, misma fuente, dentro de train. |
| Criba textual independiente del precio y del pin | Mismo tipo, parroquia y dormitorios, metraje homólogo ±3 %, títulos de ≥5 palabras y similitud `token_sort_ratio` ≥90/100. Título de la captura si existe y texto de la URL como respaldo. **13 pares candidatos**, seis entre portales, cero entre particiones. No sumar los resultados de ambas cribas sin unir pares. |
| Riesgo residual | Una unidad republicada puede cambiar de título, precio, parroquia declarada o metraje. Dos unidades distintas de una torre pueden compartir pin y anuncio de plantilla. Revisar casos por evidencia de unidad, registrar decisión y agrupar republicaciones antes de sellar particiones. Cero coincidencias detectadas entre train y test no demuestra exhaustividad. |

La asignación inicial balanceó tipo y franja, y la ampliación conservó grupos y usó hash para los nuevos. La semilla fue 20261125. **Nunca se estratificó por cuantiles de precio.** Las matrices numéricas usan reglas ajustadas con 1.139 filas históricas de entrenamiento. En validación cruzada sobre train podrían usar información del pliegue de validación. Usar el maestro observado y ajustar las transformaciones dentro de cada pliegue. `quality_flags` incluye marcas de precio calculadas sobre el maestro completo y debe quedar fuera de X. [Código de partición](../quito_scraper/training_split.py) · [Consolidación y marcas de precio](../quito_scraper/growth_master.py) · [scikit-learn, prevención de fugas](https://scikit-learn.org/stable/common_pitfalls.html)

### Faltantes, ceros y consistencia numérica

Porcentaje de nulos sobre las **1.689 filas**. La segunda tabla identifica cada columna de procedencia por su prefijo seguido de `_source`.

| % nulo | Columnas del maestro |
|---:|---|
| 0 | `property_id, split, matrix_row, split_group, property_type, sector, geo_band, geo_basis, price_usd, price_date, member_count, sources, price_source, canonical_url, source, capture_date, price_currency, price_changed, quality_flags` |
| 0,59 / 2,78 / 3,49 | `bedrooms` / `parish` / `total_m2` |
| 14,15 / 18,12 | `parking_spaces` / `latitude, longitude, distance_south_m` |
| 23,15 / 26,05 / 35,46 / 40,20 | `construction_m2` / `full_bathrooms` / `age_years` / `half_bathrooms` |
| 80,28 / 90,53 / 94,61 / 95,50 | `capture_at, snapshot_id` / `hoa_monthly_usd` / `elevator` / `usable_area_m2` |
| 96,03 / 96,63 / 97,34 / 97,39 | `land_m2` / `unit_type` / `balcony` / `construction_year` |
| 97,45 / 97,63 / 98,11 / 98,22 | `patio, terrace` / `property_condition` / `terrace_area_m2` / `view` |
| 98,76 / 98,82 / 98,88 | `parking_area_m2` / `patio_area_m2, garden, green_areas` / `storage_area_m2` |
| 99,11 / 99,17 / 99,35 / 99,53 | `floors, pool` / `storage` / `unit_floor` / `gym` |
| 99,76 / 99,94 / 100 | `security_24h` / `communal_area` / `gated, furnished, is_preventa` |

| % nulo | Campos de procedencia `<prefijo>_source` en el mismo orden |
|---|---|
| 44,23 / 45,47 / 62,52 / 81,35 / 81,88 / 85,14 / 87,03 | `bedrooms / total_m2 / parking_spaces / half_bathrooms / construction_m2 / full_bathrooms / age_years` |
| 90,65 / 94,67 / 96,03 / 96,63 / 97,45 | `hoa_monthly_usd / elevator / land_m2 / unit_type / balcony` |
| 97,51 / 97,63 / 98,22 / 98,82 | `construction_year, patio, terrace` / `property_condition` / `view` / `garden, green_areas` |
| 99,11 / 99,17 / 99,35 / 99,59 / 99,76 / 99,94 / 100 | `pool` / `floors, storage` / `unit_floor` / `gym` / `security_24h` / `communal_area` / `is_preventa, gated, furnished` |

- **Ceros.** Un `parking_spaces = 0`. Cero ceros en precios, áreas principales, dormitorios, baños completos, medios baños, antigüedad y alícuota. Cada fila conserva al menos una de las superficies construida o total. De 40 viviendas etiquetadas nuevas o a estrenar, 38 carecen de edad y dos dicen «a estrenar» con 6 y 12 años. Distinguir antigüedad cronológica y primera ocupación. El CSV histórico de Plusvalía carece de ceros también en parqueos, medios baños y antigüedad: su mecanismo de faltantes está indocumentado. Conservar cero solo con evidencia explícita. Hay 54 ascensores afirmados, 37 negados y 1.598 desconocidos.
- **Precio dudoso sin alerta.** Un departamento en El Condado figura por **USD 800 y 285 m²** (USD 2,81/m² global). La captura de Doomos lo rotula «Venta». El importe necesita confirmación como precio total de venta. Podría ser un arriendo, una unidad monetaria mal expresada u otro error. No hay evidencia que justifique multiplicarlo por mil.
- **Metraje dudoso sin alerta.** Una casa de **USD 165.000** tiene **18.358 m² construidos y 23.879 m² totales** (USD 8,99/m² construido). Son los números de los campos capturados. Verificar unidades y separadores con la ficha o una segunda observación. Otra vivienda tiene 8.152 m² totales y de terreno. En total hay **1 precio** fuera del rango de revisión configurado (12.000–5.000.000 USD) y **2 filas** con alguna superficie principal fuera de 10–5.000 m². Magnitud extrema y error confirmado son decisiones distintas.
- **Por qué pasaron.** La ampliación admite ciertos avisos numéricos y luego agrega marcas por desviación absoluta mediana (MAD). Hay 29 viviendas marcadas por precio y 7 por precio/m², con 3 en ambos grupos. Los casos de USD 800 y 23.879 m² conservan `quality_flags = []`. Cero filas exceden `construction_m2 > 1,05 × total_m2`. Esa regla tampoco detecta un error cuando ambas áreas se inflan juntas. [Validación incremental](../quito_scraper/growth_fields.py) · [Umbrales del proyecto](../config/validation.yaml)
- **Distribución en train.** Precio mínimo / P25 / mediana / P75 / P99 / máximo en USD: **800 / 95.000 / 134.900 / 199.806 / 960.000 / 4.000.000**. Asimetría **8,58**, o **0,37** con `log1p`. En las 1.035 viviendas con construcción observada, la mediana es **816,36 USD/m² construido**; en las 1.297 con área global observada, es **708,33 USD/m² total**. Mantener ambos diagnósticos separados y fuera de X.
- **Colinealidad en train.** Pearson por pares completos: `age_years`–`construction_year` **−0,9976** (n=34), `construction_m2`–`total_m2` **0,7249** (n=989) y `bedrooms`–`full_bathrooms` **0,6986** (n=996). VIF con las mismas seis variables y 755 filas completas: total **2,09**, construcción **3,26**, dormitorios **2,34**, baños completos **2,66**, parqueos **2,07**, antigüedad **1,15**. No extrapolar este VIF a filas incompletas o a un diseño con todas las dummies. Preferir antigüedad verificada sobre duplicar su información con el año.

### Prueba de realidad de la meta del 5 %

Predicciones fuera de pliegue, solo sobre el **train histórico**. Cinco pliegues disjuntos por `split_group`, asignados con semilla fija. La referencia de comparables predice la mediana de siete viviendas de ajuste más cercanas en superficie logarítmica, del mismo tipo y definición de área. Usa el mismo sector cuando hay siete ejemplos. Ambas referencias utilizan únicamente precios de otras viviendas del lado de ajuste. Todos los extremos permanecen en su evaluación. La validación y el test no recibieron predicciones.

| Población de entrenamiento | Referencia | MAPE | MdAPE | Predicciones con error ≤5 % |
|---|---|---:|---:|---:|
| 1.343 filas históricas | Mediana de train de cada pliegue | 59,53 % | 38,64 % | 6,85 % |
| 1.343 filas históricas | Siete comparables | 42,11 % | 21,37 % | 12,96 % |
| 505 filas norteñas con precio corroborado | Mediana de train de cada pliegue | 80,95 % | 39,15 % | 8,12 % |
| 505 filas norteñas con precio corroborado | Siete comparables | 67,48 % | 21,56 % | 12,28 % |

**El 5 % carece de respaldo empírico con este corte.** El MdAPE observado de los comparables ronda el 21 % en ambos ejercicios. Es el rendimiento de una regla sencilla, no una cota matemática para un modelo mejor. Un inmueble barato mal etiquetado puede multiplicar el MAPE, mientras que el MdAPE describe la vivienda central y oculta la cola. No se puede identificar el piso irreducible con estas observaciones. Harían falta mejor microzona, metrajes homogéneos, estado/remodelación, piso, parqueos, alícuota y observaciones independientes de la misma unidad a fecha comparable para separar error de medición, variación entre anuncios y error del modelo.

Solo **64 de 624 casas** tienen `land_m2`. En las filas del portal Geo falta `construction_m2` en **69,76 %** y en Plusvalía en **0,79 %**. El modelo podría reconocer el portal a través de campos ausentes aun excluyendo `source` de X. Las descripciones están fuera del maestro, aunque hay texto saneado en capturas propias. Extraer atributos verificables con negación explícita, y coordenadas de unidades con calidad conocida, ofrece una mejora más defendible que aumentar filas de un solo portal. Estos son precios anunciados en una ventana de siete días. La precisión sobre cierres o fechas posteriores requeriría una evaluación distinta.

[Script único de diagnóstico](../scripts/auditar_corte_ml.py) · [Diccionario del corte](../data/training/2026-11-25-ampliado/data_dictionary.csv)

# Fase 2 · Matriz de auditoría y dictamen

| Dimensión | Estado | Evidencia concreta | Impacto en error / rúbrica | Acción correctiva exacta |
|---|---|---|---|---|
| Scraping propio | BLOQUEANTE | 1.022 precios solo respaldados por CSV histórico, 990 al norte | Falla el requisito de construcción propia | Acreditar procedencia original o recapturar por vía permitida, con fecha real. Dejar en reserva lo no acreditado. |
| Universo geográfico | ALERTA | 63 filas al sur y 47 sin barrio resuelto | Cambia la población objetivo y la fiabilidad de ubicación | Separar `franja_sur`; resolver o documentar los 47 sin inventar parroquia. |
| Venta, unidad y valores | BLOQUEANTE | 4 títulos de URL con «renta», USD 800 por 285 m², casa con 23.879 m² totales | Una etiqueta errónea distorsiona el error porcentual | Revisar importe, operación, unidades y metraje contra capturas. Reservar casos irresolubles. |
| Trazabilidad y filtros | PASA | Fuente/URL/día completos, destino por fila y embudo de ampliación conciliado | Permite reconstruir decisiones internas | Completar enlaces de capturas y procedencia por campo en el siguiente corte. |
| Identidad exacta y grupos actuales | PASA | 0 IDs, URLs o vectores X repetidos; 0 `split_group` cruzados | Reduce contaminación conocida entre particiones | Mantener historial de fusiones y hash de asignación. |
| Identidad difusa | ALERTA | Cribas de 1 par espacial y 13 textuales, seis textuales entre portales | Reponderación accidental de la misma vivienda | Revisar aristas y unidad independiente, reservar casos abiertos antes de partir. |
| Privacidad y repositorio | ALERTA | 0 contactos identificados en el maestro; 12 fragmentos HTML de prueba; sin remoto comprobable | Falta demostrar el alcance de la entrega y la visibilidad privada | Revisar nombres y slugs, entregar solo datos saneados y verificar `PRIVATE` antes de publicar. |
| Capacidad predictiva | ALERTA | 96,03 % de terreno ausente; 636 precios corroborados al norte; MdAPE diagnóstico 21,37 % histórico | Meta del 5 % sin evidencia; sesgo por portal | Recabar terreno de casas, construcción, microzona, estado y parqueos, con cobertura por portal y tipo. |
| Protocolo de modelado | ALERTA | Matrices preimputadas, partición histórica sin cuantiles y marcas dependientes de precio | Riesgo de fuga en CV y evaluación difícil de defender | Nuevo corte congelado por grupo y cuantiles, transformaciones dentro de Pipeline; test sellado. |

**Dictamen — NO LISTO (REQUIERE RECOLECTAR O ENRIQUECER DATOS).** La limitación decisiva es la evidencia de recolección propia de la mayoría de los precios, seguida por contradicciones en operación, precio y superficie. El corte estricto puede arrancar con **636 etiquetas corroboradas**. No existe un mínimo arbitrario de filas que sustituya esas verificaciones. Una vez saneado, incluso un corte más pequeño puede servir para comparar modelos honestamente.

# Fase 3 · Prompt maestro para la siguiente sesión

````markdown
Actúa como ingeniero de datos y auditor de ML del proyecto «Precio de oferta de viviendas en el Norte de Quito», curso 202610. Ejecuta la remediación en este repositorio y entrega un corte reproducible. No entrenes modelos ni evalúes el test en esta etapa. Responde en español, con conteos antes/después, decisiones, rutas y bloqueos. Omite filas crudas, PII y código repetido.

1. Reproduce el punto de partida. Lee data/training/2026-11-25-ampliado/{viviendas_limpias.csv,manifest.json,price_history.csv,data_dictionary.csv}, auditoria/{filas_origen.csv,pares.csv,embudo.csv}, docs/provenance_plusvalia.md, docs/source_audit.md y config/{la_y.geojson,urban_parishes.geojson,sectors.yaml}. Ejecuta scripts/auditar_corte_ml.py. Trabaja en un corte nuevo. El histórico tiene 1.689 filas; al norte estricto solo 636 tienen un precio concordante en SQLite o verificacion_geo.jsonl. Conserva el inventario y los SHA-256 originales.

2. Reconstruye la procedencia por vivienda y campo. Une por property_id, canonical_url e identidad del portal. Verifica source, tipo, operación, precio total, price_usd, price_currency y capture_date contra la ficha real; conserva capture_at, snapshot_id o la referencia JSONL y la corrida. Comprueba el responsable y el procedimiento original de los 1.022 precios históricos de Plusvalía. Un hash, la fecha del CSV y un dominio auténtico no acreditan quién hizo el scraping. Acepta evidencia original verificable del equipo o recaptura el anuncio con la nueva fecha y el precio realmente observado. Mantén el historial de cambios. Reserva los anuncios sin evidencia y marca como NaN los atributos sin respaldo propio. Revisa también qué parte de los campos importados de Geo queda corroborada.

3. Adquiere y enriquece por vías permitidas. Revisa condiciones actuales y robots de cada portal; registra autorización o vía admitida, ritmo, fecha UTC, paginación, estados HTTP y causas de parada. Respeta las restricciones y detén la fuente ante una barrera. Prioriza fuentes con capturas permitidas y agencias con inventario propio. Busca unidades individuales y diversifica por sector, tipo y fecha. Para cada fuente reporta URLs, fichas válidas, viviendas netas nuevas y cobertura de campos. Reserva los casos imposibles de verificar. Nunca completes cuotas con datos sintéticos, inmuebles repetidos o catálogos prehechos.

4. Aplica el universo académico antes de partir. Solo venta individual de casa/departamento, precio total de oferta en USD y Quito urbano desde la línea este–oeste de La Y. Separa geo_band=franja_sur como anexo. Excluye valles, Calderón, Centro y Sur. Coteja latitude/longitude contra polígonos y distancia. Sin pin fiable, admite solo evidencia territorial documentada y suficiente. Revisa las 47 ubicaciones genéricas y registra la decisión sin inventar parroquia. Normaliza sector frente a parish con catálogo de alias, conserva el texto original solo en auditoría saneada. Revisa individualmente las cuatro URLs con «renta», las nueve con «terreno», USD 800/285 m² y 18.358/23.879 m². Nunca multipliques por mil, muevas un separador ni descartes una mansión por intuición. Cuarentena con motivo y conteo si el precio, operación o unidad siguen ambiguos.

5. Recupera variables físicas y conserva su semántica. Distingue construction_m2, total_m2, land_m2, usable_area_m2, patio_area_m2 y terrace_area_m2. Prioriza terreno en casas, construcción en ambos tipos, bedrooms, full_bathrooms, half_bathrooms, parking_spaces, age_years, construction_year, property_condition, unit_floor y hoa_monthly_usd. Extrae rasgos explícitos de texto saneado cuando existan (gated, security_24h, elevator, terrace, balcony). Registra origen por atributo, unidad, regla y versión. Ausencia de mención = NaN; cero o False requiere evidencia. «A estrenar» conserva su propio significado y puede coexistir con una edad distinta de cero. Calcula USD/m² solo para auditoría; usa denominadores homólogos y nunca lo exportes como predictor. Mantén extremos plausibles y versiona cada corrección con evidencia.

6. Deduplica antes de cualquier split. Normaliza URL y source_listing_id si está disponible en la captura; genera candidatos por pin, texto saneado y estructura física, también sin pin y sin precio. Compara entre portales, distingue diferencias de unidad/planta y calcula sensibilidad ante cambios de umbral. Revisa las dos cribas históricas. Registra ambos extremos, evidencias, decisión, motivo y revisor. Fusiona confirmados, documenta unidades distintas y reserva ambiguos; usa componentes de riesgo para split_group. Audita pares de alta similitud y una muestra de descartes cercanos al umbral. Cero casos pendientes entre elegidos es comprobable; ninguna criba garantiza encontrar todas las republicaciones.

7. Entrega un maestro observado, diccionario, ledger, tabla y decisiones de pares, embudo por fuente y filtro, README y manifiesto con hashes. El diccionario debe incluir unidad, tipo, origen, nulos, semántica de cero, cobertura por fuente/tipo y permiso explícito de uso en X. Separa IDs, enlaces y metadatos de los predictores. Excluye texto de anunciantes, contacto, HTML crudo y capturas personales. Comprueba la visibilidad privada del remoto antes de cualquier publicación; crear el corte no autoriza subirlo. Documenta las consultas de IA en comentarios Python.

8. Tras pasar las revisiones, conserva un test sellado. Fija semilla 20261125, particiona por grupos completos y equilibra cuantiles de price_usd sin ajustar transformaciones. Respeta los grupos históricos de test que sigan siendo elegibles. Mantén fuera del nuevo test las viviendas ya usadas para desarrollar referencias; completa con grupos nuevos no explorados si hace falta. Reporta estratos, tamaños y restricciones reales; no cambies la semilla buscando mejor error. Guarda mapa property_id/split_group/split y hash. Ejecuta las pruebas siguientes antes del modelado.

Implementa las tablas de prueba desde evidencia real: d=maestro nuevo, X=tabla de atributos observados, geo_ok y unidad_venta_ok=Series booleanas verificadas por property_id y alineadas a d.index, evidencia=auditoría con una fila por property_id y bandera propia de etiqueta sustentada, pares=aristas revisadas con ambos IDs, ledger=una fila por registro de entrada, ids_esperados=universo original de filas de entrada identificado por archivo/corrida más fila/ID. Construye pii_hits con detección y revisión humana contextual; incidencias_abiertas debe incluir las contradicciones y colisiones por URL nativa aún sin resolver. Evidencia y revisiones deben poder inspeccionarse sin PII. Usa asserts ejecutables y añade pruebas específicas del extractor para los errores confirmados:

~~~python
assert len(d) > 0 and d.property_id.notna().all() and d.property_id.is_unique
assert d.canonical_url.notna().all() and d.canonical_url.is_unique
assert d[["source","capture_date","price_usd","price_currency","split_group"]].notna().all().all()
assert d.price_currency.eq("USD").all() and np.isfinite(d.price_usd).all() and d.price_usd.gt(0).all()
assert d.property_type.isin(["casa","departamento"]).all() and d.geo_band.eq("norte").all()
assert all(s.index.equals(d.index) and s.notna().all() and s.eq(True).all() for s in (geo_ok,unidad_venta_ok))
assert d.latitude.isna().equals(d.longitude.isna())
assert d[["construction_m2","total_m2"]].notna().any(axis=1).all()
for c in ["construction_m2","total_m2","land_m2"]:
    assert d[c].dropna().gt(0).all()
e = evidencia.set_index("property_id", verify_integrity=True).reindex(d.property_id)
assert e.etiqueta_propia_verificada.notna().all() and e.etiqueta_propia_verificada.eq(True).all()
assert set(ledger.id_entrada) == set(ids_esperados) and ledger.id_entrada.is_unique
assert ledger.decision.notna().all() and incidencias_abiertas.empty and pii_hits.empty
ids = set(d.property_id)
internos = pares[pares.left_property_id.isin(ids) & pares.right_property_id.isin(ids)]
assert internos.loc[internos.left_property_id.ne(internos.right_property_id),"decision"].isin(["distintos"]).all()
assert set(d.split) == {"train","validation","test"} and d.groupby("split_group").split.nunique().eq(1).all()
assert set(d.loc[d.split.eq("test"),"property_id"]).isdisjoint(ids_usados_en_desarrollo)
assert set(X.columns) <= predictores_fisicos_geograficos_aprobados and "price_usd" not in X
assert X.index.equals(d.index) and X.columns.is_unique and len(X.columns) > 0
~~~

Define ids_usados_en_desarrollo a partir de los manifiestos y predictores_fisicos_geograficos_aprobados por lista positiva documentada; prohíbe en X precio_por_m2, price_source, price_date, price_changed, quality_flags, URLs, IDs, split, matrix_row, fuentes y campos *_source. Concilia también el embudo y verifica el respaldo de TODOS los valores no nulos usados como atributos. Prueba los controles mediante copias temporales con un duplicado sembrado, una fuga de target y un teléfono ficticio; deben fallar sin escribir esos registros en ningún dataset.

Cierra con viviendas admisibles, faltantes por fuente/tipo, pares revisados, asuntos pendientes y dictamen de paso al Colab. Cuando se aborde el modelado: un solo notebook, fit de imputación/codificación/escalado y selección filter dentro de Pipeline por pliegue, EDA y t-SNE en train, mediana y dos familias, tuning con Optuna y CV repetida por grupos 10×10 (2×5 con justificación), gráficas de optimización/aprendizaje, comparación emparejada con dependencia de folds explícita y evaluación única MAE/RMSE USD, R², MAPE y MdAPE. Incluir residuos, sesgos, interpretación, referencias IEEE, prompts y conclusiones propias. La meta del 5 % se contrasta con evidencia; nunca guía exclusiones del test.
````
