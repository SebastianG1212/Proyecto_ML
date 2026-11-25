# Metodología

## Universo y unidad

La observación objetivo es una unidad residencial ofrecida individualmente en USD en Quito urbano desde La Y hacia el norte. El inmueble puede tener varias publicaciones y cada publicación varias capturas. La unidad publicada, el grupo de anuncios y la observación final tienen claves distintas. El objeto de estudio es el **precio pedido** que se pudo observar en la ficha.

## Corte ampliado del 25 de noviembre de 2026

La franja autorizada se extiende a 1.000 m al sur del paralelo dentro de la máscara urbana. Las unidades de la franja requieren un pin observado con respaldo suficiente. Un rótulo comercial amplio sin coordenadas fiables y una parroquia discordante pasan a revisión. El CSV de recuperación registra las decisiones geográficas heredadas y el resultado del nuevo contraste.

La adquisición conserva cada captura en SQLite. El veredicto de robots es informativo bajo el perfil `ignore` y sus sitemaps alimentan la cola en las fuentes configuradas. Se solicita una ficha por vez por dominio con intervalo mínimo de 2 segundos. Los desafíos y rechazos técnicos quedan registrados en la corrida.

La ampliación parte del maestro publicado y relaciona las fichas por identidad, ubicación, superficies y distribución. Los anuncios de edificio sin discriminante suficiente quedan en reserva. El precio seleccionado usa evidencia más reciente cuando la identidad queda resuelta. Se marcan valores atípicos con mediana y MAD. Los atributos recuperados distinguen valores estructurados y texto explícito.

Las particiones publicadas se preservan. Las altas heredan la partición cuando se enlazan con un grupo existente. Los grupos nuevos se asignan con un hash determinista. Un candidato conectado con distintas particiones históricas queda en reserva. Se mantiene el orden de los predictores y el preprocesamiento de referencia. [Informe del corte](../data/training/2026-11-25-ampliado/informe.md)

## Operacionalización de La Y

Se emplea un paralelo este–oeste a la altura del centroide de la isleta central del intercambiador, en la confluencia de las avenidas América, de la Prensa y 10 de Agosto. La geometría de referencia es el polígono OSM 253227390, versión 1. Su centroide en WGS84 da **−0,167605873°** de latitud. La geometría se conserva en config/la_y.geojson. El nodo de una parada llamada «La Y» puede estar a otra latitud. La fuente municipal identifica la Plaza Benalcázar con el sector de La Y. [Geometría y atribución a colaboradores de OpenStreetMap](https://www.openstreetmap.org/way/253227390) · [Referencia municipal al intercambiador](https://pasajeros.quito.gob.ec/wp-content/uploads/2025/04/ACTA-PLAN-ESTRATEGICO-EPMTPQ-2021-2024.pdf)

La máscara urbana reúne las 32 parroquias municipalmente delimitadas con códigos desde 170101 hasta 170132. La consulta de la capa 0 solicitó dpa_parroq y dpa_despar, geometría GeoJSON, outSR=4326 y seis decimales. El archivo versionado config/urban_parishes.geojson permite reconstruir el mismo corte sin conexión. La cartografía delimita parroquias urbanas en sentido administrativo. Un pin del portal conserva la incertidumbre de su colocación. [Servicio municipal y parámetros de consulta](https://geoquito.quito.gob.ec/server/rest/services/Hosted/Parroquias_DMQ/FeatureServer/0/query)

1. Se revisan ciudad, sector y direcciones publicadas para identificar zonas excluidas y valles.
2. Si hay un pin se comprueba pertenencia a los polígonos urbanos y posición respecto del paralelo. Un valor de latitud más negativo está más al sur.
3. Una franja configurable de **100 m** alrededor de la línea y de los bordes parroquiales retiene casos para revisión. Se usa una conversión local aproximada de metros a grados. Las coordenadas fuera de la máscara se excluyen. Las discrepancias de parroquia o ciudad quedan registradas.
4. Sin pin, solo puede ingresar por evidencia textual un anuncio que ubique la vivienda en Quito y en una parroquia identificada íntegramente al norte del límite. Los alias se resuelven por palabras y se conserva el texto original. Una zona amplia o ambigua pasa a revisión.
5. El sector normalizado usa el sector reconocido, o la parroquia cuando ese es el nivel espacial disponible. La columna location_precision indica el tipo de evidencia. Según la fuente, diferentes niveles de detalle pueden coexistir en la tabla de cobertura.
6. Se redondean los pines a cinco decimales para detectar marcadores repetidos entre anuncios. Con tres o más fichas que comparten ese marcador, la pertenencia requiere respaldo textual de una parroquia íntegramente al norte. Los marcadores compartidos en zonas atravesadas por el paralelo pasan a revisión aunque su latitud puntual supere el corte.

Calderón, Carapungo y Llano Grande quedan fuera del dataset principal. El perfil opcional secondary usa su propio archivo de datos, base y reportes y el polígono parroquial 170155. En ese perfil la inclusión exige evidencia espacial en Calderón. La zona principal se mantiene al ejecutar con el valor predeterminado main.

## Extracción y materialización

Cada consulta guarda su semilla y las páginas realmente alcanzadas. Las tarjetas conservan título y precio de lista cuando están disponibles, junto con URL, índice, página, consulta y corrida. Para las búsquedas municipales se leen exclusivamente ID y pin del estado JSON público asociado a las tarjetas. Los casos claramente exteriores pueden descartarse antes de solicitar una ficha. Los cambios de formato quedan visibles como errores, y los candidatos pendientes conservan su lugar en la base.

El cliente limita la concurrencia y el ritmo agregado por portal, valida dominio y robots y usa sesiones HTTP reutilizables. Solo analiza HTML y JSON de datos. La persistencia de cada página incluye su enlace siguiente y el alta de candidatos en una transacción. Cada ficha se guarda con su huella, URL e instante de captura. Las consultas con resultados superpuestos conservan su relación con el mismo anuncio.

RAW contiene las capturas históricas saneadas. La ficha individual prevalece sobre el valor abreviado de la tarjeta. normalized conserva la última captura por URL canónica y las decisiones. final consolida anuncios elegibles. Las versiones antiguas de los productos derivados quedan por huella bajo history. Los selectores limitan la lectura a campos del inmueble. Se excluyen bloques de agentes, fotos y cláusulas reconocibles de contacto. Las reglas de eliminación de firmas profesionales también se aplican a capturas de versiones anteriores antes de reconstruir los archivos.

## Reglas de interpretación

- La categoría y la operación provienen de campos específicos de la ficha. Los títulos y descripciones aportan comprobaciones de contradicciones y unidades múltiples. Una suite catalogada como unidad residencial puede ingresar como departamento.
- Las publicaciones que ofrecen simultáneamente venta y arriendo pasan a revisión, aun si separan los importes. Se aplica el mismo criterio a las casas renteras o multifamiliares, las promociones genéricas y la venta conjunta de varias unidades. Terrenos, oficinas y alquileres inequívocos se excluyen por su primera regla aplicable.
- Los importes se interpretan según moneda, contexto y separadores. Una alícuota mensual ocupa su propio campo. Un precio «desde», por metro, de entrada, anterior o ambiguo queda fuera del precio total de venta. El sistema conserva el texto que sustentó la decisión.
- El área construida, la útil, el lote, la superficie genérica y los anexos se mantienen separados. Una superficie genérica puede estar disponible aunque la construida sea desconocida. Las cifras publicadas en conflicto activan revisión. La extracción de texto emplea expresiones ligadas a la unidad y su categoría.
- Un cero explícito se conserva. Las amenidades omitidas son nulas. La antigüedad usa el año de captura como referencia, salvo fecha explícita configurada. «En construcción» y «a estrenar» describen la condición. Para asignar una edad en años se exige un año de construcción o una antigüedad publicada.
- El orden de filtrado es identidad y vigencia observada, evidencia descriptiva, tipo, venta, precio, ubicación, unidad y consistencia. La primera regla fallida explica la salida del embudo; las reglas aprobadas permanecen en filter_decisions. Los rangos en YAML disparan revisión de plausibilidad, incluida la vivienda de lujo.
- La muestra de auditoría se sortea con semilla fija y rotación entre estratos de fuente, tipo y sector. Se incluyen rechazos para poder detectar falsos negativos. Una corrección se aplica mediante su ID de anuncio y la huella de la captura revisada. La reconstrucción conserva los originales.

## Interpretar los denominadores

Las tarjetas cuentan observaciones de catálogo, incluso visitas de actualización, mientras que las URL cuentan enlaces distintos. El embudo resta primero las repeticiones, luego el cribado previo a la ficha, las URL pendientes o con error, la consolidación de URL canónicas y los filtros. Las fichas normalizadas se cuentan una sola vez por anuncio. Los valores faltantes globales se calculan sobre representantes finales, y el desglose por fuente usa anuncios procesados de esa fuente. Se puede recalcular una tasa usando los denominadores n de cada CSV.

Los conteos de presencia por fuente pueden incluir el mismo inmueble en más de una fila de fuente. El conteo de representantes por fuente es aditivo. El informe automático no presupone la identidad física de pares pendientes.
