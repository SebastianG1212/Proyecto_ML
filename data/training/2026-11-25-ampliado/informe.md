# Ampliación de viviendas en venta en Quito · 2026-11-25-ampliado

El maestro pasa de **1.425** a **1.689 viviendas**. El aporte neto es **264**. La diferencia frente a 2.000 es **311**. Tipos conservados. 624 casas y 1065 departamentos.

## Fuentes y rendimiento

Cada cifra de ficha corresponde a una captura. Las candidatas auditadas también incluyen fichas antiguas reexaminadas. Las viviendas nuevas se atribuyen a la ficha representativa. El reparto por precio se calcula por separado.

- **Geo Propiedades Ecuador**. 1003 observaciones de catálogo, 699 URLs, 386 capturas de la ampliación, 969 identidades elegibles, 122 viviendas nuevas (18 con captura reciente y 104 recuperadas del archivo), 657 enlaces con el maestro anterior y 1793 URLs pendientes en cola.

- **VirtuxEstate**. 40 observaciones de catálogo, 27 URLs, 33 capturas de la ampliación, 5 identidades elegibles, 1 viviendas nuevas (1 con captura reciente y 0 recuperadas del archivo), 3 enlaces con el maestro anterior y 0 URLs pendientes en cola.

- **Arrienda y Vende**. 172 observaciones de catálogo, 142 URLs, 76 capturas de la ampliación, 10 identidades elegibles, 10 viviendas nuevas (10 con captura reciente y 0 recuperadas del archivo), 0 enlaces con el maestro anterior y 78 URLs pendientes en cola.

- **AC Real Estate**. 19 observaciones de catálogo, 16 URLs, 16 capturas de la ampliación, 1 identidades elegibles, 0 viviendas nuevas (0 con captura reciente y 0 recuperadas del archivo), 1 enlaces con el maestro anterior y 0 URLs pendientes en cola.

- **Doomos Ecuador**. 185 observaciones de catálogo, 185 URLs, 81 capturas de la ampliación, 40 identidades elegibles, 13 viviendas nuevas (13 con captura reciente y 0 recuperadas del archivo), 2 enlaces con el maestro anterior y 104 URLs pendientes en cola.

- **Plusvalía**. 1002 observaciones de catálogo, 499 URLs, 492 capturas de la ampliación, 138 identidades elegibles, 59 viviendas nuevas (59 con captura reciente y 0 recuperadas del archivo), 55 enlaces con el maestro anterior y 178 URLs pendientes en cola.

- **TuPropiedad.ec**. 132 observaciones de catálogo, 72 URLs, 72 capturas de la ampliación, 24 identidades elegibles, 24 viviendas nuevas (24 con captura reciente y 0 recuperadas del archivo), 0 enlaces con el maestro anterior y 0 URLs pendientes en cola.

- **Pichincha Inmobiliario**. 32 observaciones de catálogo, 32 URLs, 31 capturas de la ampliación, 3 identidades elegibles, 3 viviendas nuevas (3 con captura reciente y 0 recuperadas del archivo), 0 enlaces con el maestro anterior y 1 URLs pendientes en cola.

- **iCasas Ecuador**. 400 observaciones de catálogo, 335 URLs, 199 capturas de la ampliación, 32 identidades elegibles, 32 viviendas nuevas (32 con captura reciente y 0 recuperadas del archivo), 0 enlaces con el maestro anterior y 134 URLs pendientes en cola.

### Acceso detenido

- Mercado Libre Inmuebles Ecuador. Estado blocked. La ficha redirige a una barrera de acceso.

- Properati Ecuador. Estado blocked. HTTP 403 en https://www.properati.com.ec/robots.txt.

- BienesOnline Ecuador. Estado stopped. Nuevo dominio indicado por redirección pública del anterior.

- Mitula Ecuador. Estado blocked. HTTP 401 en https://casas.mitula.ec/robots.txt.

- Trovit Ecuador. Estado blocked. HTTP 401 en https://casas.trovit.com.ec/robots.txt.

### Cuota del precio publicado

- plusvalia · 1136 viviendas (67.26 %), antes 75.79 %.
- geo · 463 viviendas (27.41 %), antes 23.86 %.
- icasas · 32 viviendas (1.89 %), antes 0.00 %.
- tupropiedad · 24 viviendas (1.42 %), antes 0.00 %.
- doomos · 15 viviendas (0.89 %), antes 0.00 %.
- arriendayvende · 10 viviendas (0.59 %), antes 0.00 %.
- virtux · 5 viviendas (0.30 %), antes 0.28 %.
- pichincha · 3 viviendas (0.18 %), antes 0.00 %.
- ac · 1 viviendas (0.06 %), antes 0.07 %.

La procedencia del CSV histórico de Plusvalía sigue pendiente. Las capturas nuevas del adaptador quedan identificadas por URL, corrida y evidencia. Las fuentes y sus límites se documentan en reports/sources.csv, reports/source_yield.csv y docs/source_audit.md.

## Embudo y calidad

Se revisaron 2959 registros candidatos, con el siguiente resultado.

- duplicada · 2
- enlace base · 718
- excluida · 1737
- nueva · 264
- reserva · 238

Las primeras reglas que impidieron inclusión se desglosan en auditoria/embudo.csv y la evidencia individual en excluded_records.csv.

La revisión dirigida conserva 498 filas de auditoría, incluidas las 55 de discordancia parroquial. duplicado confirmado (13), evidencia geografica actualizada (8), excluida del corte (417), ubicacion historica sin reclasificar (47), vivienda distinta recuperada (13).

Se mantiene la cartografía de las 32 parroquias urbanas y la franja de hasta 1 km al sur de La Y. La ubicación genérica heredada queda indicada en el maestro. Los casos nuevos de parroquias discordantes se reservaron.

### Faltantes observados

- total_m2 · 34 (2.39 %) → 59 (3.49 %).
- construction_m2 · 241 (16.91 %) → 391 (23.15 %).
- bedrooms · 7 (0.49 %) → 10 (0.59 %).
- full_bathrooms · 319 (22.39 %) → 440 (26.05 %).
- half_bathrooms · 580 (40.70 %) → 679 (40.20 %).
- parking_spaces · 174 (12.21 %) → 239 (14.15 %).
- age_years · 419 (29.40 %) → 599 (35.46 %).
- latitude · 265 (18.60 %) → 306 (18.12 %).
- longitude · 265 (18.60 %) → 306 (18.12 %).

Se marcan extremos con mediana y MAD por tipo y parroquia, con respaldo por tipo si el estrato es pequeño. El precio medio por superficie solo se usa para auditoría. Las observaciones antiguas y nuevas del precio quedan en price_history.csv.

## Archivos para entrenamiento y reproducción

Entrenamiento contiene 1343 filas, validación 172 y prueba 174. Las 41 columnas predictoras mantienen su orden y el objetivo es price_usd. El preprocesamiento conserva las reglas publicadas del corte anterior. Los atributos añadidos y su procedencia están en el maestro y en data_dictionary.csv.

Las viviendas previas conservan ID y partición. Las nuevas heredan el grupo relacionado cuando corresponde y los grupos nuevos se asignan por hash. Si existe evidencia que conecta distintas particiones históricas, los candidatos relacionados se reservan.

~~~powershell
.\.venv\Scripts\python -m quito_scraper all
.\.venv\Scripts\python -m quito_scraper.training
~~~

Los dos comandos reconstruyen este corte con la instantánea de SQLite indicada en el manifiesto y las referencias versionadas del corte anterior.
