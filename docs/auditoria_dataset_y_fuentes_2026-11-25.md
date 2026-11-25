# Auditoría del dataset inmobiliario de Quito y sus fuentes

Auditoría del 25 de noviembre de 2026 sobre el corte integrado de esa fecha.

El dataset contiene **1.425 viviendas**, con un aumento neto de **667** frente a las 758 anteriores. Los archivos permiten comenzar experimentos de regresión, con limitaciones de cobertura, datos faltantes y posible duplicación residual. El rendimiento predictivo necesita medirse en validación.

La cantidad obtenida se explica por la concentración en pocos portales operativos, el filtro geográfico, las republicaciones y las exclusiones por calidad. También existen oportunidades pendientes de ampliar proveedores y revisar candidatos. La cola del recorrido implementado quedó procesada. Acreditar cobertura completa del mercado de Quito requiere ampliar esa evidencia.

## Evidencia revisada

Se consultaron el maestro Parquet, las matrices numéricas, el manifiesto, la auditoría por fila, los pares de duplicados, el preprocesamiento, los informes históricos, la configuración y la base SQLite. Se verificaron páginas públicas de fuentes adicionales mediante consulta web.

Los principales archivos de respaldo son los siguientes.

- [Maestro integrado](../data/training/2026-11-25/viviendas_limpias.parquet).
- [Manifiesto y conteos](../data/training/2026-11-25/manifest.json).
- [Trazabilidad por fila](../data/training/2026-11-25/auditoria/filas_origen.csv).
- [Evidencia de pares](../data/training/2026-11-25/auditoria/pares.csv).
- [Informe de integración](../data/training/2026-11-25/informe.md).
- [Informe histórico de extracción](../reports/scraping_report.md).
- [Auditoría histórica de fuentes](source_audit.md).
- [Configuración de portales](../config/sources.yaml).

Las cifras de viviendas, filas y pares de comparación tienen unidades diferentes. Un mismo anuncio puede intervenir en varios pares.

## Balance del dataset

Entraron **2.941 filas**, distribuidas en 758 de la base anterior, 479 del CSV de Geo y 1.704 del CSV de Plusvalía. Su destino fue el siguiente.

- **1.425 representantes finales**.
- **314 filas fusionadas por identidad física confirmada**.
- **131 repeticiones por URL o identidad ya integrada**.
- **187 filas reservadas por posible duplicación**.
- **884 filas excluidas por ubicación, calidad o incompatibilidad**.

Los cinco estados suman todas las filas recibidas. Las repeticiones confirmadas suman 445. La cantidad de viviendas adicionales recuperables de la reserva depende de revisar su identidad.

De las viviendas finales, 601 tienen vínculo confirmado con la base previa y 824 se incorporan sin ese vínculo. El aumento neto es 667 porque la depuración también fusionó o retiró registros anteriores.

El resultado por archivo fue el siguiente.

- **Base anterior, 758 filas**. 314 representantes, 289 miembros de fusiones, 119 en reserva y 36 exclusiones.
- **CSV de Geo, 479 filas**. 25 representantes, 25 miembros de fusiones, 131 repeticiones de identidad, 50 en reserva y 248 exclusiones.
- **CSV de Plusvalía, 1.704 filas**. 1.086 representantes, 18 en reserva y 600 exclusiones.

Un representante seleccionado de un portal puede agrupar una publicación de otro. Para interpretar la contribución se deben consultar también los miembros y la evidencia del precio.

El maestro contiene **531 casas y 894 departamentos**. Las matrices tienen **1.139 viviendas de entrenamiento, 143 de validación y 143 de prueba**, con 41 predictores y el objetivo price_usd.

## Calidad y limitaciones

### Integridad y trazabilidad

Esta auditoría verificó las huellas SHA-256 de los 13 insumos y 9 derivados incluidos en el manifiesto. Todas coinciden. Las tres matrices tienen el mismo esquema, valores numéricos finitos y ausencia de nulos. Se comprobó que los vectores de predictores idénticos no se repiten entre particiones.

Existen 914 grupos de separación para 1.425 viviendas. Los grupos mantienen juntas las publicaciones con indicios de relación para reducir contaminación entre entrenamiento y evaluación.

Cada fila conserva su origen y decisión. Para reforzar la reproducción a largo plazo conviene añadir al manifiesto las huellas del código de integración y la identificación exacta del entorno.

### Geografía

El área corresponde al Quito urbano desde la línea este–oeste de La Y, con hasta 1 km autorizado al sur. Quedaron **1.392 viviendas al norte y 33 en la franja sur**, equivalentes al **2,32 %**. La más meridional está a **978,36 m**. Los valles y Calderón están excluidos.

La evidencia de ubicación se distribuye así.

- 1.160 viviendas con pin urbano utilizable.
- 210 con respaldo parroquial y coordenadas ausentes o aproximadas.
- 55 con discordancia entre dos parroquias cercanas, ambas íntegramente al norte. Conservan ubicación genérica y coordenadas vacías.

La tolerancia de hasta 1,5 km entre parroquias vecinas, con pin situado más de 1 km al norte, fue una decisión técnica de limpieza. Sus 55 casos están identificados en geo_basis y merecen revisión si el modelo necesita precisión por barrio.

Las coordenadas faltan en 265 viviendas, **18,60 %**. Las medianas usadas para completarlas en las matrices son valores estadísticos. Para mapas e interpretación territorial deben utilizarse las coordenadas observadas del maestro.

Al incorporar la franja, la mediana del precio pasa de USD 123.000 a USD 124.900, aproximadamente **1,54 %**. Los departamentos pasan de 62,14 % a 62,74 %. El cambio agregado es pequeño y su efecto predictivo requiere comparar modelos sobre las mismas viviendas de validación.

### Campos faltantes y significado

El maestro conserva los desconocidos. Las matrices imputan con medianas calculadas exclusivamente en entrenamiento y añaden indicadores de ausencia.

- Construcción falta en 241 viviendas, **16,91 %**.
- Superficie total falta en 34, **2,39 %**.
- Dormitorios faltan en 7, **0,49 %**.
- Baños completos faltan en 319, **22,39 %**.
- Medios baños faltan en 580, **40,70 %**.
- Parqueaderos faltan en 174, **12,21 %**.
- Antigüedad falta en 419, **29,40 %**.
- Latitud y longitud faltan en las mismas 265 viviendas, **18,60 %**.

La ausencia de nulos en las matrices expresa que se aplicó preprocesamiento. La calidad depende también de los datos efectivamente observados.

La superficie total puede incluir anexos o una cifra genérica del portal. En casas también puede confundirse con el lote. La integración distingue terreno y construcción cuando hay evidencia, omite totales ambiguos y reserva contradicciones. La heterogeneidad de rótulos sigue siendo un riesgo.

Geo puede contar el baño social dentro de su cifra publicada, mientras Plusvalía dispone de columnas separadas. La integración deja desconocidos los baños completos cuando falta un desglose confiable. El nivel de faltantes refleja parte de esta precaución.

### Duplicación

Se registraron **1.403 pares**, con 320 decisiones de confirmación, 169 de reserva, 913 de similitud posible y 1 de identidades distintas. Hay 313 viviendas finales con fusiones confirmadas en este corte.

El enlace utiliza título, distribución, superficie, precio y ubicación. En grupos con varios miembros exige confirmación entre todos los pares. Los casos inciertos se reservan o comparten partición.

Persisten dos riesgos. Una vivienda republicada con textos y precios diferentes puede escapar al enlace. Dos unidades similares del mismo edificio pueden parecer una sola. La revisión humana de una muestra permitiría estimar el error de las decisiones.

El CSV de Plusvalía ofrece título parcial desde la URL y carece de descripción completa en el archivo importado, lo que limita el contraste.

### Concentración de fuentes y sesgo temporal

Las presencias directamente registradas por la integración son Geo en 334 viviendas, Geo y Plusvalía en 312, Plusvalía en 774, Virtux en 4 y AC en 1. Los miembros heredados de consolidaciones anteriores se consultan también en la base histórica.

El precio final procede de Plusvalía en **1.080 viviendas, 75,79 %**, Geo en 340, Virtux en 4 y AC en 1. La dependencia de un proveedor es alta. Las 312 coincidencias Geo–Plusvalía muestran que agregar otro portal puede aportar anuncios del mismo inventario.

En las viviendas cuyo precio procede de Geo falta construcción en 70,6 % y antigüedad en 84,1 %. En el grupo cuyo precio procede de Plusvalía esos porcentajes son 0 % y 12,3 %. El modelo puede aprender patrones asociados a la procedencia incluso al excluir el nombre del portal de los predictores.

Los precios elegidos provienen del 19, 21, 23 y 25 de noviembre de 2026 y representan oferta publicada. La evaluación actual describe ese período. Un corte posterior permitiría estudiar generalización temporal.

Las casas abarcan de USD 38.900 a USD 4.000.000 y los departamentos de USD 29.000 a USD 1.287.000. Conviene revisar los extremos con evidencia y medir error por segmento. Las cuatro casas de la franja sur quedaron en entrenamiento, de modo que ese subgrupo carece de evaluación propia en validación y prueba.

## Por qué no se recolectaron más datos

### La corrida completa tenía límites abiertos

El perfil de desarrollo configura 3 páginas y 20 fichas. Las ejecuciones completas registran pages y limit con valor null. La base contiene **333 páginas procesadas**, con 327 de Geo, 3 de Virtux y 3 de AC.

Geo tiene 1.956 fichas procesadas y 4.240 URLs descartadas durante el descubrimiento. Virtux tiene 30 fichas procesadas y AC tiene 16. La cola consultada carece de pendientes o fallidos y la tabla de pausas está vacía.

Existen cinco errores históricos de extracción, tres de ficha y dos de página. Los estados finales muestran que las rutas persistidas quedaron procesadas. La cobertura de enlaces descubiertos tiene un alcance menor que una acreditación de inventario exhaustivo de todos los portales.

### El filtro territorial redujo considerablemente el universo

El scraping histórico pasó de **7.583 observaciones de tarjetas a 6.242 URLs**, luego a **2.002 fichas candidatas** y finalmente a **758 viviendas**.

Dentro de las 2.002 fichas se descartaron secuencialmente 230 por tipo, 31 por operación, 23 por precio, **845 por ubicación**, 50 por unidad ambigua y 57 por consistencia. Quedaron 766 anuncios elegibles y la primera consolidación los redujo a 758.

Las etiquetas comerciales de Quito y Quito norte incluyen zonas más amplias que la delimitación del estudio. Ese desajuste explica una parte importante de la reducción.

### Había repetición y registros ambiguos en los adjuntos

Los dos adjuntos aportaron 2.183 filas externas. Incluían anuncios ya presentes, republicaciones, inmuebles de zonas excluidas y unidades incompatibles con el objetivo.

Entre las 884 exclusiones integradas, los motivos más numerosos son 412 por sector excluido o valle, 178 por pin repetido sin respaldo parroquial, 78 por conflicto entre sector y pin y 65 por operación, uso o unidad ambigua. Los conteos corresponden a filas.

Otras 187 filas quedaron en reserva. Revisarlas puede recuperar viviendas distintas o confirmar duplicados existentes.

### Quedó pendiente diversificar proveedores

El scraping propio se ejecutó sobre tres portales. Cinco fuentes configuradas quedaron deshabilitadas y otros candidatos carecieron de adaptador verificado.

La meta orientativa de 2.000 viviendas presenta una diferencia de **575** frente al maestro actual. La auditoría identifica vías para crecer. El aporte neto necesita medirse con pilotos y deduplicación contra la base.

## Auditoría de fuentes

**Geo Propiedades Ecuador.** Aporta 1.956 de las 2.002 fichas históricas. Tiene adaptador HTML y JSON-LD, con paginación documentada. En la integración se consultaron 57 fichas para resolver dudas y se detectaron 30 anuncios retirados entre las filas del CSV. Las exclusiones integradas por ese motivo suman 32 filas entre insumos. Persisten problemas de pines aproximados, superficies y solapamiento con otros portales. La guía llms.txt revisada anteriormente no se pudo recuperar con la herramienta web actual. [Catálogo](https://geopropiedadesecuador.com/departamentos-en-venta-en-quito) · [Auditoría histórica](source_audit.md).

**VirtuxEstate.** Se procesaron 30 fichas y el maestro conserva 4 representantes exclusivos. El catálogo mezcla ciudades y tipos, reduciendo su rendimiento para el área. La documentación describe acceso público y una revisión previa de robots. Sigue pendiente acreditar una licencia general de redistribución. [Catálogo](https://virtuxestate.com/status/en-venta/) · [Auditoría histórica](source_audit.md).

**AC Real Estate.** Se procesaron 16 fichas mediante tres páginas y queda 1 representante exclusivo. Su inventario elegible observado fue pequeño. Los campos rotulados facilitan contraste, aunque se documentó una diferencia entre precio de encabezado y tabla. [Catálogo](https://acrealestateuio.com/venta/) · [Auditoría histórica](source_audit.md).

**Plusvalía.** El aporte provino del CSV entregado por el usuario. El scraper del proyecto permanece deshabilitado. Los términos consultados hoy restringen mecanismos externos de navegación y búsqueda. La integración acredita archivo, URLs, campos y limpieza, mientras el repositorio carece del historial original de captura del CSV y de documentación suficiente sobre su método y autorización. Este es un pendiente documental importante para acreditar construcción propia y distribuir los datos. [Condiciones oficiales](https://www.plusvalia.com/terminos.bum).

**Arrienda y Vende.** La revisión histórica registró restricciones para herramientas externas. Hoy su página de términos presentó verificación de acceso. La condición histórica requiere contraste antes de incorporar un extractor. [Condiciones](https://arriendayvende.com/terminos-y-condiciones/) · [Registro local](source_audit.md).

**Doomos Ecuador.** Las condiciones actuales restringen bots y scripts automatizados sin autorización. Carece de adaptador activo. Una entrega acordada de inventario sería una vía por explorar. [Condiciones, sección 4](https://www.doomos.com.ec/pagina/condiciones).

**RE/MAX Ecuador.** La portada volvió a responder 403 en la herramienta web. El acceso al catálogo y la extracción de fichas siguen pendientes de verificar. Una colaboración con oficinas o una entrega de inventario permitiría evaluar su aporte. [Portal](https://www.remax.com.ec/).

**Mercado Libre Ecuador.** La revisión histórica documentó restricciones y una posible integración oficial con token. Quedan pendientes credenciales, alcance de acceso y disponibilidad real de inventario elegible en Ecuador. Carece de adaptador operativo en el proyecto. [Documentación oficial referenciada](https://developers.mercadolibre.com.ec/es_ar/calidad-de-publicaciones/localizar-inmuebles) · [Revisión histórica](source_audit.md).

La disponibilidad de una página, las reglas de robots y las condiciones de uso tienen alcances distintos. Para cada ampliación se debe documentar la vía efectiva de acceso y uso de los datos.

## Otras fuentes posibles

**TuPropiedad.ec, prioridad alta para un piloto.** Se recuperó una categoría específica de departamentos del norte con precio, superficie, ubicación y paginación. Hay bloques generales con otras operaciones y valores de calidad desigual, por lo que el extractor debe acotar los resultados. La consulta de robots falló en la herramienta. Falta completar condiciones y acceso automatizado. El aporte independiente sigue sin medirse. [Categoría inspeccionada](https://tupropiedad.ec/mas-propiedades/departamentos-de-venta-en-el-norte-de-quito/).

**Pichincha Inmobiliario, prioridad alta para evaluación.** La página muestra filtros y ejemplos de unidades en Ponceano y El Bosque con atributos básicos. También incluye sur de Quito y referencias a Calderón, que requieren filtro espacial. La lista visible es pequeña y puede aportar diversidad. Faltan validar fichas, paginación, robots y condiciones. [Catálogo inspeccionado](https://bienesinmuebles.pichincha.com/propiedades/departamento/quito).

**iCasas Ecuador, prioridad alta para explorar un acuerdo de acceso.** Se recuperó la categoría del norte con filtros por barrio y un contador comercial de alrededor de 1.400 anuncios. Su área comercial incluye sectores fuera del estudio y el inventario puede solaparse. Los términos de LIFULL Connect restringen extracción y compilación de contenido, por lo que corresponde explorar una entrega o acceso acordado. [Catálogo](https://www.icasas.ec/venta/departamentos/quito/norte-quito) · [Términos](https://www.lifullconnect.com/aviso-legal-direct/).

**Infinity Realtor, prioridad media.** La revisión anterior encontró fichas estáticas y paginación pendiente de verificar por su comportamiento dinámico. Hoy la consulta agotó el tiempo de espera. Requiere recuperar acceso y completar un piloto. [Catálogo](https://www.infinity-realtor.com/Venta) · [Revisión histórica](source_audit.md).

**Inmobiliarias locales con inventario propio, prioridad alta para diversificar.** Se localizó, por ejemplo, Plusvalía Multinmobiliaria, cuyo dominio es plusvaliaecuador.com. Su categoría del norte incluye casas y departamentos, además de unidades de Pomasqui y propiedades con varios departamentos que exigen filtros. Se propone evaluar condiciones y catálogo o solicitar un archivo de inventario con autorización. [Catálogo localizado](https://plusvaliaecuador.com/compra/quito-norte/).

**Properati y BienesOnline, pendientes de verificar.** Properati respondió 403 y BienesOnline resultó inaccesible desde la herramienta. Su inventario, acceso operativo y rendimiento elegible siguen pendientes. [Properati Ecuador](https://www.properati.com.ec/) · [BienesOnline Ecuador](https://ecuador.bienesonline.com/).

**Información municipal, útil para enriquecimiento.** La cartografía ya respalda el límite urbano. Otros datos territoriales y estudios pueden ayudar a caracterizar cobertura y contexto si se conserva compatibilidad de fecha y unidad espacial. Para añadir filas al dataset de anuncios se necesita evidencia individual de viviendas y precios de oferta. [Estudio municipal sobre plataformas digitales](https://investigaciones.quito.gob.ec/wp-content/uploads/2026/05/Patrones-de-vivienda-en-el-DMQ_-un-estudio-a-partir-de-plataformas-digitales-1-1.pdf).

## Prioridades propuestas

1. **Revisar reserva y ubicación.** Empezar por las 187 filas reservadas, los 178 rechazos por pin repetido y los 78 conflictos de sector. Pueden corresponder a los mismos inmuebles, por lo que deben resolverse con evidencia antes de contarlos como nuevas viviendas.

2. **Documentar el origen de Plusvalía.** Incorporar responsable, método, fecha, filtros, recorrido, respaldo de acceso y transformaciones previas. La fuente aporta cerca de tres cuartas partes de los precios finales.

3. **Evaluar TuPropiedad y Pichincha Inmobiliario.** Tras completar la revisión de acceso, medir en un piloto viviendas elegibles, aporte neto, precisión geográfica y disponibilidad de construcción y antigüedad.

4. **Explorar acuerdos con inmobiliarias e iCasas.** Pedir identificadores de unidad, fecha de captura, superficies rotuladas y condiciones de uso junto al inventario.

5. **Actualizar fuentes activas y obtener un corte posterior.** Su valor es incorporar viviendas nuevas y evaluar cambios temporales. Las capturas deben enlazarse con las anteriores para controlar republicaciones entre particiones.

6. **Citar los informes por etapa.** El informe histórico describe 758 viviendas. El corte integrado tiene 1.425. Sus fechas y etapas deben acompañar las cifras utilizadas en el proyecto.

Para decidir dónde continuar, conviene medir viviendas realmente nuevas después de todos los filtros, cobertura por sector, porcentaje de atributos observados y solapamiento con el maestro. Esas métricas permiten evaluar el aporte real de cada proveedor.

