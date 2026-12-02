# Oferta de vivienda al norte de La Y, Quito

## 1. Objetivo

Construir una muestra de anuncios individuales con precio total de venta en USD para una fase posterior de regresión.

## 2. Delimitación geográfica

Quito urbano al norte de la línea este–oeste por La Y. Se cruza el pin con la cartografía parroquial municipal. Los valles y Calderón quedan fuera del universo principal. Una franja de incertidumbre retiene casos para revisión.

## 3. Fuentes consultadas

- Geo Propiedades Ecuador. HTML público y fichas con JSON-LD. Fichas procesadas: 1956.
- VirtuxEstate. Catálogo público de ventas. Fichas procesadas: 30.
- Arrienda y Vende. Requiere permiso para herramientas externas. Fichas procesadas: 0.
- AC Real Estate. Catálogo de venta HTML con paginación y pares etiqueta-valor. Fichas procesadas: 16.
- Doomos Ecuador. Bots no autorizados prohibidos y API excluida en robots. Fichas procesadas: 0.
- RE/MAX Ecuador. Inicio devolvió 403 en auditoría web. Sin adaptador verificado. Fichas procesadas: 0.
- Plusvalía. Búsquedas con herramientas externas restringidas. Fichas procesadas: 0.
- Mercado Libre Inmuebles Ecuador. Portal con restricciones de robots y API documentada con token. Fichas procesadas: 0.

## 4. Metodología de scraping

Descubrimiento en catálogos públicos, paginación observada y extracción HTML de fichas con registro de hora local y UTC. Cada tarjeta y su consulta quedan en discovery_evidence.csv.

## 5. Arquitectura

Cliente HTTP con ritmo limitado → cola y capturas SQLite → normalización → reglas → comparación por pares → CSV y Parquet.

## 6. Estrategia de extracción

En Geo se recorren las dos búsquedas municipales y los sectores enlazados. Un pin claramente exterior permite descartar la tarjeta amplia. Las tarjetas sin pin pasan a extracción. Virtux y AC se recorren por sus catálogos paginados de venta.

## 7. Variables recopiladas

Precio, superficies con significado diferenciado, dormitorios, baños, parqueos, antigüedad, amenidades, ubicación y procedencia. Consultar data_dictionary.csv.

## 8. Normalización

Se distinguen importes totales, cuotas y precios ambiguos. Las áreas sin categoría constructiva conservan el significado genérico del portal. Los nulos identifican datos desconocidos.

## 9. Filtros y exclusiones

- tarjetas_observadas: 7583 restantes, 0 salidas.
- urls_unicas: 6242 restantes, 1341 salidas.
- urls_candidatas: 2002 restantes, 4240 salidas.
- urls_procesadas: 2002 restantes, 0 salidas.
- anuncios_normalizados: 2002 restantes, 0 salidas.
- identidad: 2002 restantes, 0 salidas.
- evidencia: 2002 restantes, 0 salidas.
- tipo: 1772 restantes, 230 salidas.
- venta: 1741 restantes, 31 salidas.
- precio: 1718 restantes, 23 salidas.
- ubicacion: 873 restantes, 845 salidas.
- unidad: 823 restantes, 50 salidas.
- consistencia: 766 restantes, 57 salidas.
- inmuebles_finales: 758 restantes, 8 salidas.

## 10. Deduplicación

De 766 anuncios elegibles quedaron 758 representantes. Hay 8 grupos confirmados de tamaño mayor a uno y 548 pares pendientes. El detalle por par incluye procedencia y evidencia. Los pares pendientes pueden inflar el total.

## 11. Resultados reales de extracción

Primera y última captura en hora de Quito: 2026-11-19T13:57:40.790491-05:00 a 2026-11-21T11:46:11.379564-05:00. 2055 capturas históricas, 2002 anuncios procesados y 758 inmuebles operativos. 838 anuncios requieren revisión. Las filas screened son decisiones previas a ficha. Los errores, reintentos, cambios de precio y tiempos figuran en SQLite y en los anexos.

## 12. Cobertura

284 casas y 474 departamentos en 17 sectores o parroquias con observaciones. Sectores con mayor cobertura: Ponceano (102), El Condado (101), Carcelén (90), San Isidro del Inca (87), Quito Tenis (74), Monteserrín (60). Sectores configurados sin representantes en este corte: Belisario Quevedo, La Carolina. Cobertura por fuente: Geo Propiedades Ecuador (1956 fichas, 753 representantes), VirtuxEstate (30 fichas, 4 representantes), AC Real Estate (16 fichas, 1 representantes). Los representantes por fuente suman el total. Un inmueble puede tener presencia en varios portales.

## 13. Datos faltantes

Porcentaje de nulos entre representantes: price_usd 0.0%, construction_m2 73.2%, total_m2 0.4%, bedrooms 0.9%, age_years 85.1%. missing_values.csv desglosa por variable, fuente y sector.

## 14. Limitaciones y sesgos

Los precios corresponden a ofertas publicadas. La selección de portales y los pines aproximados afectan la cobertura. Se intentó una segunda lectura de 80 de las 80 fichas muestreadas. En los campos numéricos comparables hubo 241 coincidencias y 2 diferencias. Además hubo 60 valores sin contraste, 81 campos ausentes en ambas lecturas, 16 valores presentes únicamente en la segunda lectura y 0 fichas con error de lectura. El archivo field_audit.csv identifica la evidencia y la hora de cada contraste realizado. Las revisiones de fichas importadas suman 0. Estas cifras no estiman precisión poblacional.

## 15. Reproducibilidad

Reinstalar las dependencias del README y ejecutar build con la base suministrada reproduce los derivados. Una nueva visita puede observar cambios. Los HTML recortados de tests se procesan en directorios temporales.

## 16. Suficiencia para ML

La muestra queda por debajo de la meta orientativa de 2.000 viviendas. Con 758 representantes el uso inmediato es descriptivo y exploratorio. La superficie construida falta en el 73.2 % y quedan 548 pares de posible duplicación. Antes de evaluar una regresión por barrio, conviene resolver los pares dudosos y separar entrenamiento y evaluación por inmueble y fecha.
