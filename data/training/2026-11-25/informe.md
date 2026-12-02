# Viviendas en venta en el norte de Quito

Este corte integra 2941 filas de tres archivos y conserva 1425 viviendas individuales. La variable objetivo es `price_usd`, el precio total anunciado en dólares.

## Archivos de trabajo

- **train.csv** sirve para ajustar el modelo.
- **validation.csv** sirve para comparar configuraciones y elegir el modelo.
- **test.csv** se reserva para medir el desempeño final una vez elegido el modelo.
- **viviendas_limpias.parquet** y **viviendas_limpias.csv** contienen las mismas viviendas con los valores observados. Cada `property_id` tiene una partición y una posición `matrix_row` que empieza en 1 y cuenta las filas de datos después del encabezado.
- **preprocesamiento.json** guarda el orden de los predictores, las medianas y las categorías aprendidas en entrenamiento.
- **auditoria/filas_origen.csv** permite seguir la fila de cada archivo hasta su inmueble o su motivo de salida. **auditoria/pares.csv** registra la evidencia de las coincidencias. **manifest.json** contiene los conteos y las huellas SHA-256.

Las particiones contienen 1139 filas de entrenamiento, 143 de validación y 143 de prueba. La asignación busca una proporción 80/10/10 por tipo de vivienda y franja geográfica, con semilla fija 20261125. Se mantienen juntos los grupos con indicios de republicación. Cada matriz contiene 41 predictores numéricos y el precio como última columna.

~~~python
import pandas as pd

train = pd.read_csv("train.csv")
y_train = train.pop("price_usd")
X_train = train
valid = pd.read_csv("validation.csv")
y_valid = valid.pop("price_usd")
X_valid = valid
~~~

## Cobertura y calidad

De 758 filas en la base previa, 601 viviendas finales tienen un vínculo confirmado con esa base. Los adjuntos aportan 824 viviendas adicionales. El aumento neto es de 667. El conjunto contiene 531 casas y 894 departamentos.

Se conservan 1392 viviendas desde La Y hacia el norte y 33 en la franja sur (2.32 %). La línea es este–oeste a la latitud de La Y, dentro del polígono urbano. El margen autorizado es 1.000 m. La vivienda más al sur está a 978 m. Los valles y Calderón están excluidos. Para evaluar solo el área original, filtra las filas con `en_franja_sur == 0` en la partición de interés. Los pines indican la posición publicada por el anunciante.

La mediana del precio anunciado es USD 123.000 al norte y USD 124.900 en el conjunto integrado. El porcentaje de departamentos pasa de 62.14 % a 62.74 %. Estas cifras miden el cambio en la composición de la muestra. El efecto en la precisión depende del modelo y se puede medir sobre las mismas viviendas del norte en validación. La prueba pertenece al mismo período de anuncios.

Para ubicar una vivienda sin pin confiable se exige evidencia en una parroquia urbana íntegramente al norte. Cuando dos parroquias vecinas, también íntegramente septentrionales, discrepan por hasta 1,5 km y el pin queda más de 1 km al norte, solo se conserva la ubicación genérica «Norte urbano (sector sin confirmar)». Una posición compartida por tres o más anuncios de un portal se trata como aproximada. En esos casos el maestro deja vacías las coordenadas. La franja sur exige un pin urbano individual.

Las URLs o identificadores idénticos enlazan registros de entrada. Para fusionar republicaciones se contrastaron título, descripción disponible, precio, metrajes, dormitorios, la distribución de baños y la ubicación. Cada fusión con más de dos miembros exige confirmación entre todos los pares. En un grupo confirmado se usa la ficha más completa para los atributos y el precio de la captura más reciente disponible entre los miembros. La columna `price_source` identifica ese portal. Las fuentes indican precios de oferta.

Las coincidencias probables dejan uno o más candidatos en reserva para evitar dar doble peso a la vivienda. Una similitud más débil obliga a mantener el par en la misma partición. La equivalencia física de anuncios con descripciones distintas conserva un margen de incertidumbre.

### Balance de las filas de entrada

- norte_quito_ventas_2026-11-25.csv — 479
- plusvalia_norte_ml.csv — 1704
- unique_properties.parquet — 758

- duplicado confirmado — 314
- excluida — 884
- misma identidad — 131
- representante — 1425
- reserva duplicado probable — 187

Los bloques de riesgo conservan sus pares en la auditoría. La reserva conserva el rastro de la fila y queda fuera de las tres matrices.

El CSV de Plusvalía aporta campos estructurados y un título parcial en la URL. La comparación de pares usa ese texto junto con los atributos de la unidad. Los anuncios sin un identificador común pueden seguir describiendo la misma vivienda.

En la revisión dirigida se consultaron 57 fichas de Geo. En 30 de las filas del CSV la ficha indicaba que el anuncio estaba retirado. La fecha de captura del precio está en `price_date`. El estado del enlace en la consulta o en el CSV de origen se conserva en la auditoría.

### Lectura de los campos

- `total_m2` es la superficie global publicada y `construction_m2` la superficie identificada como construida. `land_m2` indica terreno expresamente declarado. Si una casa en pisos tiene una superficie total inferior a la construida en más de 5 %, se omite el total ambiguo. En departamentos, esa contradicción pasa a revisión.
- `bedrooms`, `full_bathrooms`, `half_bathrooms` y `parking_spaces` son conteos. Plusvalía separa baños completos y sociales. Geo puede contarlos juntos. Una cifra de Geo sin desglose queda vacía en baños completos, salvo que la descripción, una fracción publicada o una ficha confirmada permitan distinguirlos. Un campo vacío se mantiene desconocido.
- `age_years` es la antigüedad publicada o calculada. La latitud y la longitud usan WGS84. `distance_south_m` representa la distancia meridional respecto a la latitud de La Y, positiva al sur y negativa al norte. `geo_basis` conserva la evidencia territorial.
- El maestro conserva metrajes anexos, año de construcción, plantas, estado, alícuota mensual y amenidades cuando hay evidencia. `sources` enumera los portales con registros directamente integrados en el grupo. `member_count` cuenta las identidades que se integraron en este corte. Los miembros de grupos ya consolidados en la base previa se consultan por su identificador en la base de origen.

El preprocesamiento ajusta las medianas de variables numéricas por tipo de inmueble en entrenamiento y usa la mediana global de ese mismo conjunto como respaldo. Los indicadores `__faltante` conservan la ausencia original. Las categorías de tipo y sector se codifican con columnas binarias y una categoría para valores nuevos. Los predictores usan atributos físicos y de ubicación. Los identificadores, textos, precios por metro cuadrado y datos de auditoría quedan fuera de las matrices.

### Verificación y reproducción

Se validó la correspondencia entre CSV y Parquet, el rastreo de todas las filas, el límite geográfico, la presencia de un único representante por propiedad, la separación por grupos y la reconstrucción de cada matriz con el preprocesamiento guardado. Todas las matrices contienen valores numéricos finitos.

Desde la raíz del proyecto, ejecuta `python -m quito_scraper.training` con el entorno del proyecto. El comando reconstruye los archivos con las copias de los adjuntos, las fichas verificadas y las decisiones documentadas en `data/imports/2026-11-25/`.
