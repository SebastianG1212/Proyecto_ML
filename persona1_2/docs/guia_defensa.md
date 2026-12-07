# Guía corta de defensa: Persona 1 y Persona 2

Cifras de validación cruzada 10×10 sobre las 1.032 viviendas de entrenamiento (dataset `v20261207b`). La prueba no se usó.

**¿Cómo obtuvimos los datos?**
Con el scraper propio del grupo (`quito_scraper/`), sobre 8 portales y con capturas fechadas el 21, 25 y 30 de noviembre de 2026 guardadas en SQLite. El corte del 30 nov conserva solo los precios que concuerdan con una ficha capturada por nosotros (1.168 viviendas). Limitación que debemos reconocer: esas corridas tenían `robots_policy=ignore`, y Plusvalía, iCasas y Doomos restringen la extracción en sus términos. Para cualquier extracción nueva se revisan robots y términos; Geo, por ejemplo, la permite.

**¿Qué es "Norte de Quito" para nosotros?**
Las viviendas al norte del paralelo de La Y en 12 parroquias urbanas (de Carcelén a Iñaquito/Jipijapa), 19 sectores. Se excluyen la franja sur, Calderón, los valles, el Centro y el Sur. Solo casas y departamentos en venta con precio total en USD.

**¿Cómo resolvimos los duplicados?**
1) Identidad exacta por URL e id del portal: 0. 2) Pares con URL distinta y mismo tipo, precio, dormitorios y superficie: 14. 2 ya tenían dictamen previo de "distintos" y se respetó. 3 eran duplicados probables (mismo sector, sin conflictos, pines a menos de 0,5 km): se eliminó la copia con menos campos. 9 eran ambiguos: se conservaron, pero van siempre al mismo fold (`cv_group`). 1 ambiguo cruzaba entrenamiento y prueba: se retiró la copia de entrenamiento. Resultado: **1.164 viviendas únicas**. Después incorporamos una extracción nueva de Geo (7 dic, respetando robots, ~3 s entre solicitudes, sin bloqueos): de 600 fichas quedaron 54 viviendas nuevas tras el validador territorial, el historial y la deduplicación por características contra toda la base (3 coincidían con viviendas de prueba y se descartaron). Total: **1.218 viviendas** (1.032 de entrenamiento, 186 de prueba intacta).

**¿Cómo evitamos la fuga?**
La prueba (186) está separada y no se usó para nada. Todo lo que se aprende de los datos (imputación, escalado, one-hot, filtro SelectKBest, Ridge) está dentro de un `Pipeline` que se ajusta en cada fold solo con su parte de entrenamiento. El precio, el USD/m², la URL, los ids, la fuente y la partición están fuera de X, y un `assert` lo verifica. Las viviendas posiblemente duplicadas comparten fold. El precio de los vecinos que probamos usa leave-one-out.

**¿Qué mide el MAPE?**
El promedio del error porcentual absoluto por vivienda. Un MAPE de 20,35 % significa que, en promedio, nos equivocamos en un 20 % del precio anunciado. No es lo mismo que la cobertura: solo el 17 % de las viviendas queda dentro de ±5 % y el 59 % dentro de ±20 %. sklearn devuelve 0,2035, y nosotros lo multiplicamos por 100 explícitamente. Reportamos además MAE (USD 39.871, el error típico en dólares), RMSE (USD 90.397, que penaliza más las viviendas caras mal estimadas) y R² (0,73, la proporción de la varianza del precio explicada).

**¿Qué mejoró el modelo?**
Frente a la mediana (46,1 %), el Ridge baja el MAPE en 25,8 puntos porcentuales. Frente al modelo anterior del equipo, que reproducimos con su propio código en los mismos 100 folds (28,1 %), lo baja en 7,8 pp y mejora en los 100 folds. Lo que más aportó fue usar el **logaritmo de las superficies** junto con el logaritmo del precio: el modelo anterior era lineal en m² con objetivo en log, lo que hacía explotar las predicciones de las casas grandes al deshacer el logaritmo. También aportó **no limitar el filtro a 16 variables** (la CV prefirió conservarlas todas) y, en menor medida (~0,3 pp), los indicadores extraídos del texto del anuncio.

**¿Por qué no llegamos al 5 % ni al 10 %?**
Probamos codificación de sector, precio por m² de los vecinos, modelos por tipo, Yeo-Johnson, alcances reducidos, data augmentation, más datos (54 viviendas nuevas: 20,40 % → 20,35 %), Random Forest, LightGBM y stacking. Después agregamos el texto completo del anuncio como TF-IDF (sin cifras) y probamos el precio por m² como objetivo. El mejor resultado con todas las viviendas es **18,75 % (stacking de Ridge + TF-IDF, Random Forest y LightGBM con texto)** y el mejor alcance reducido (departamentos con área construida en 6 sectores) es 16,1 %. La curva de aprendizaje converge: el error de entrenamiento sube de 15,6 % a 18,5 % y el de validación baja a 20,3 %; no faltan filas, falta información. La evidencia clave es que viviendas del mismo sector, tipo y dormitorios, con superficie a menos de 5 %, difieren en su precio anunciado en un **23 % de mediana**. Las variables que publican los portales no distinguen acabados, estado, piso, vista ni terreno.

**¿Cuál es la principal limitación?**
Predecimos el precio de **oferta**, no el de cierre. Los datos son de una ventana de 10 días, dominada por Plusvalía (60 %) y Geo (29 %), con muchos faltantes según el portal (el área construida falta en el 74 % de los anuncios de Geo). Además, la prueba de 186 viviendas ya se consultó una vez, así que una segunda evaluación hay que presentarla como tal.

**¿Por qué t-SNE no prueba nada?**
Porque solo conserva vecindades locales en 2D. Las distancias entre grupos y la forma dependen de la perplexity y de la semilla. Los grupos que vemos (casas y departamentos, portales) no implican que el precio sea predecible; eso solo lo mide la CV.

**¿Por qué Ridge y por qué alpha ≈ 31,6?**
Tenemos ~100 columnas correlacionadas y ~880 viviendas por ajuste: la penalización L2 estabiliza los coeficientes y el modelo sigue siendo interpretable. alpha se eligió por el MAPE medio de validación sobre los 100 folds. Con alpha menor aparece más sobreajuste (mayor brecha entre entrenamiento y validación) y con alpha mayor, subajuste.

**¿Hay underfitting u overfitting?**
Comparamos el MAPE de entrenamiento con el de validación en los mismos 80 folds (`p2_diagnostico_ajuste_resumen.csv`). Ridge: 18,5 % frente a 20,3 % → brecha pequeña con error alto, es **sesgo alto (underfitting)**. Para atacarlo subimos la flexibilidad: Random Forest (8,2 % frente a 19,8 %) y LightGBM (9,0 % frente a 19,3 %) bajan mucho el error de entrenamiento, pero casi nada el de validación → **varianza alta (overfitting)**: memorizan el ruido. Regularizar (hojas mínimas, L2, submuestreo, promediar en un stacking) cierra la brecha a 7,6 pp con 19,0 % de validación. Con el texto completo como TF-IDF el stacking baja a 18,75 % (9,8 % en entrenamiento). El error se concentra en los extremos de precio (sobreestima las baratas en +18 % y subestima las caras en −12 %). Ronda 3: auditamos unidades (no hay pies² ni precios en miles; el precio coincide con el texto en 120 de 123 anuncios), agregamos reglas de coherencia (18,73 %) y probamos datos artificiales SMOTER solo dentro del fold de entrenamiento, con máximo 1 de cada 3 filas sintéticas y validación solo sobre viviendas reales: no mejoró (18,78 %). Conclusión: el límite (~19 %) no es del modelo, sino del ruido del precio de oferta que nuestras variables no explican (23 % entre comparables).
