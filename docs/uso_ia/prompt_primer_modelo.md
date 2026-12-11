# Prompt B · Predicción del precio de oferta de viviendas en el norte de Quito

## 1. Rol, objetivo y entregables

Actúa como responsable del análisis del proyecto ML 202610. Trabaja con los archivos reales del repositorio. Construye un notebook de Google Colab que estime en USD el precio **de oferta** de una casa o departamento en venta al norte de La Y, en Quito. Explica el alcance de esta estimación frente a un avalúo y frente al precio de cierre. Entrega un informe que los integrantes puedan ejecutar y defender.

**Orden obligatorio.** Valida el corte en F0. Escribe y sella el plan en F1. Empieza a implementar y comparar modelos al pasar G2. Mantén las 186 viviendas de test bajo custodia hasta F3. Resuelve los detalles no especificados con la opción conservadora que puedas justificar en el plan. Si dispones del enunciado oficial, identifica su versión, contrasta sus exigencias con la matriz de §6 y dale precedencia sobre el resumen académico. Este encargo y el contrato sellado son los documentos de trabajo disponibles aquí.

**Meta.** Intenta obtener simultáneamente MAPE < 5 % y MdAPE < 5 % en validación cruzada de train. Es una aspiración. Como referencia histórica, una CV simple de cinco folds sobre las 982 viviendas de train, sin ingeniería adicional, dio aproximadamente 46 % de MAPE y 39 % de MdAPE con la mediana. Con Random Forest e HistGradientBoosting sobre `log1p` se observaron alrededor de 22 % y 17 %, con aproximadamente 16 %, 29 % y 57 % de las predicciones dentro de ±5 %, ±10 % y ±20 %. **Recalcula estas referencias en C09** y documenta diferencias de configuración. Llena resultados, figuras y conclusiones únicamente con valores de la ejecución. Acepta el resultado que indiquen G_STOP y R25, incluida una brecha grande.

Usa rutas relativas a la raíz del repositorio. Define `D = data/training/2026-11-30-remediado/` y `A = resultados/modelo_2026-11-30/`. En Colab, resuelve ambas a partir de una raíz configurable. Conserva los insumos sellados. Entrega lo siguiente.

| Ruta | Contenido comprobable |
|---|---|
| `notebooks/modelo_precios_quito.ipynb` | Informe ejecutado de C00 a C23 con figuras, conclusiones, referencias y guía de defensa. |
| `scripts/validar_F0_modelo.py` | Un único validador importable que recibe el maestro ya cargado y devuelve resultados agregados. |
| `A/fase0_resultados.json` y `A/plan_F1.json` | Validaciones T1, supuestos, discrepancias y plan fechado antes de cualquier resultado de CV. |
| `A/bitacora_experimentos.parquet`, `A/folds_train.parquet` y `A/oof_train.parquet` | Configuraciones, tiempos, asignaciones y predicciones por repetición, fold y posición interna. |
| `A/rondas.csv`, `A/comparacion_pareada.csv`, `A/metricas_test.json` y `A/figuras/` | Evolución, inferencia emparejada, métricas con IC y figuras del informe. |
| `A/cache/`, `A/modelo_final.joblib`, `A/predicciones_test.parquet` y `A/test_usado.flag` | Caché persistente, objeto congelado y evaluación única verificable. Guarda los resultados individuales solo en el entorno privado. |
| `README.md`, `requirements.txt` y este `prompt_colab_modelo.md` | Un enlace relativo funcional al notebook, acceso privado a datos, instrucciones reproducibles, versiones probadas y trazabilidad de IA. |

## 2. Inventario del corte y contrato de entrada

### 2.1. Archivos y huellas

En C00 comprueba el SHA-256 de los bytes originales del CSV, contra **la constante de esta tabla y** `D/manifest.json → outputs_sha256`. Verifica también el mapa contra su huella independiente y contra `split_map_sha256`. Los hashes de los demás insumos usados deben coincidir con sus entradas en el manifiesto. Un archivo convertido, reordenado o vuelto a guardar requiere recuperar la copia sellada.

| Insumo relativo a D | SHA-256 del corte |
|---|---|
| `viviendas_limpias.csv` | `7b8b197d784c5a38d408628c24d7c7b3eb0b6efdb6b73e7880a009d8ba70d87e` |
| `split_map.csv` | `537118a9d5f8ba2bd7f74af5977f007c1f034283bc951b95c5afe9e4d4466405` |
| `data_dictionary.csv` | `9059bc7af22f85c7b8571d6093438fd7eefa89030d8c8ee36f374c8446b80fa2` |
| `auditoria/pares_decisiones.csv` | `541a1742c7cc3795724c2bea735bf0f8127c86c41e7e88afacf4e9353c47b436` |
| `colab_handoff.json` | `d8571f7ae66472790e70e6fedb9148a7569a0a4a9ab210c36bb3df5ab2b3edc7` |
| `feature_schema.yaml` | `e920f82f7f07274ad88951f8a70fba97601ffc7c86b5cd02aa92486728364a51` |

Usa `auditoria/resumen_ejecutivo.json`, `auditoria/validacion.json`, `auditoria/estratos_split.csv`, `auditoria/ledger_filas.csv`, `auditoria/entradas_esperadas.csv`, `auditoria/embudo_fuentes.csv` y `auditoria/embudo_reglas.csv`. Para procedencia consulta `D/informe.md`, `auditoria/corridas.csv`, `docs/source_audit.md`, `docs/deduplication.md`, `docs/geography_sources.md` y las configuraciones del repositorio. `viviendas_limpias.parquet` es la copia tipada del mismo maestro. Usa el CSV como entrada canónica y verifica el contrato antes de abrir las fases de análisis.

### 2.2. Tabla I50 · Las 50 columnas en orden del CSV

El CSV es texto. Los tipos siguientes son los del diccionario sellado, validados al convertir los valores observados. Lee identificadores como cadenas, enteros como `Int64` anulable y booleanos como `boolean` anulable. Distingue el blanco de `False` y de cero. Los nulos son sobre 1.168 viviendas y los porcentajes se redondean a dos decimales. La tabla se divide para facilitar su lectura. En F0 reconstrúyela desde los datos y compárala con el diccionario, columna por columna. `allow_in_X` autoriza un insumo bruto, sin obligar a conservarlo tras el filtro.

**Identificación, procedencia y objetivo**

| Columna | Tipo | Rol | allow_in_X | Nulos | % nulo | Nota |
|---|---|---|:---:|---:|---:|---|
| `property_id` | `string` | excluida | False | 0 | 0,00 | Identidad de vivienda. Unión privada V2. |
| `canonical_url` | `string` | excluida | False | 0 | 0,00 | Identidad de ficha. Solo hash, unicidad o cruce interno. |
| `source` | `string` | excluida | False | 0 | 0,00 | Portal. Diagnóstico V4/V17. Excluido del modelo elegible. |
| `source_listing_id` | `string` | excluida | False | 0 | 0,00 | ID nativo. Preserva ceros iniciales. Solo trazabilidad. |
| `capture_date` | `string` | excluida | False | 0 | 0,00 | Tres fechas de captura. Agrupación V9. |
| `capture_at` | `string` | excluida | False | 0 | 0,00 | Fecha y hora de evidencia. Solo trazabilidad. |
| `snapshot_id` | `string` | excluida | False | 0 | 0,00 | Identidad de captura. Segundo cruce de V2. |
| `price_currency` | `string` | excluida | False | 0 | 0,00 | Constante USD. Control V6. |
| `price_usd` | `float64` | objetivo | False | 0 | 0,00 | Precio total de oferta en USD, positivo. R1/R25. |
| `geo_band` | `string` | excluida | False | 0 | 0,00 | Constante norte. Control territorial V6/V15. |
| `geo_basis` | `string` | excluida | False | 0 | 0,00 | Cinco niveles de acreditación geográfica. Solo auditoría V15. |
| `quality_flags` | `string` | excluida | False | 0 | 0,00 | Constante [] en el maestro. Control V6. |

**Tipo, ubicación, áreas y baños**

| Columna | Tipo | Rol | allow_in_X | Nulos | % nulo | Nota |
|---|---|---|:---:|---:|---:|---|
| `property_type` | `string` | predictor cat. | True | 0 | 0,00 | Casa o departamento. Estratificación y modelo conjunto. |
| `sector_normalized` | `string` | predictor cat. | True | 5 | 0,43 | 19 sectores observados en train. Ver V3. |
| `parish` | `string` | predictor cat. | True | 5 | 0,43 | 12 parroquias observadas en train. Ver V3/V16. |
| `construction_m2` | `float64` | predictor num. | True | 345 | 29,54 | Construcción explícita. Cobertura dependiente del portal, V3/V17/V18. |
| `land_m2` | `float64` | predictor num. | True | 1083 | 92,72 | Terreno. 362 de 439 casas sin dato. Audita los ocho departamentos, V3/V18. |
| `total_m2` | `float64` | predictor num. | True | 47 | 4,02 | Área total publicada. Su significado varía por tipo, V18. |
| `usable_area_m2` | `float64` | predictor num. | True | 1052 | 90,07 | Área útil escasa. Decide presencia, valor o descarte, V3. |
| `terrace_area_m2` | `float64` | predictor num. | True | 1129 | 96,66 | Superficie de terraza escasa, V3. |
| `patio_area_m2` | `float64` | predictor num. | True | 1143 | 97,86 | Superficie de patio escasa, V3. |
| `bedrooms` | `Int64` | predictor num. | True | 9 | 0,77 | Dormitorios. Comprueba los denominadores de las razones. |
| `full_bathrooms` | `Int64` | predictor num. | True | 394 | 33,73 | Baños completos. Fuerte dependencia del portal, V3/V17. |
| `half_bathrooms` | `Int64` | predictor num. | True | 516 | 44,18 | Medios baños. Un blanco conserva el sentido de no informado, V3. |

**Equipamiento, estado y atributos booleanos**

| Columna | Tipo | Rol | allow_in_X | Nulos | % nulo | Nota |
|---|---|---|:---:|---:|---:|---|
| `parking_spaces` | `Int64` | predictor num. | True | 191 | 16,35 | Plazas de estacionamiento. Cero exige evidencia. |
| `age_years` | `Int64` | predictor num. | True | 482 | 41,27 | Edad en años. Un cero requiere evidencia de edad o de año. |
| `property_condition` | `string` | predictor cat. | True | 1025 | 87,76 | Estado categórico. Alta ausencia, V3. |
| `unit_floor` | `Int64` | predictor num. | True | 1150 | 98,46 | Planta de la unidad. Cero explícito admite planta baja. |
| `floors` | `Int64` | predictor num. | True | 1152 | 98,63 | Pisos del inmueble. Campo muy escaso, distinto de la planta. |
| `hoa_monthly_usd` | `float64` | predictor num. | True | 665 | 56,93 | Alícuota mensual en USD. Un blanco conserva su propio significado. |
| `elevator` | `boolean` | predictor bool. | True | 1015 | 86,90 | 90 True y 63 False explícitos. V13. |
| `gated` | `boolean` | predictor bool. | True | 1167 | 99,91 | 1 True y 0 False. Verifica varianza por fold, V13. |
| `security_24h` | `boolean` | predictor bool. | True | 1125 | 96,32 | 43 True y 0 False. V13. |
| `terrace` | `boolean` | predictor bool. | True | 1098 | 94,01 | 70 True y 0 False. V13. |
| `balcony` | `boolean` | predictor bool. | True | 1101 | 94,26 | 67 True y 0 False. V13. |
| `patio` | `boolean` | predictor bool. | True | 1107 | 94,78 | 61 True y 0 False. V13. |
| `storage` | `boolean` | predictor bool. | True | 1103 | 94,43 | 64 True y 1 False explícito. V13. |
| `pool` | `boolean` | predictor bool. | True | 1151 | 98,54 | 17 True y 0 False. V13. |
| `gym` | `boolean` | predictor bool. | True | 1147 | 98,20 | 21 True y 0 False. V13. |

**Coordenadas, distancias y partición**

| Columna | Tipo | Rol | allow_in_X | Nulos | % nulo | Nota |
|---|---|---|:---:|---:|---:|---|
| `latitude` | `float64` | predictor num. | True | 351 | 30,05 | Pin individual. Máscara compartida y colinealidad, V14/V17. |
| `longitude` | `float64` | predictor num. | True | 351 | 30,05 | Pin individual. Máscara compartida, V14. |
| `dist_intercambiador_la_y_km` | `float64` | predictor num. | True | 351 | 30,05 | Distancia al intercambiador La Y. Bloque V14. |
| `dist_bicentenario_km` | `float64` | predictor num. | True | 351 | 30,05 | Distancia al Bicentenario. Bloque V14. |
| `dist_borde_norte_carolina_km` | `float64` | predictor num. | True | 351 | 30,05 | Distancia al borde norte de La Carolina. Bloque V14. |
| `dist_metro_labrador_km` | `float64` | predictor num. | True | 351 | 30,05 | Distancia a la estación El Labrador. Bloque V14. |
| `dist_metro_inaquito_km` | `float64` | predictor num. | True | 351 | 30,05 | Distancia a la estación Iñaquito. Bloque V14. |
| `dist_metro_jipijapa_km` | `float64` | predictor num. | True | 351 | 30,05 | Distancia a la estación Jipijapa. Bloque V14. |
| `dist_north_la_y_km` | `float64` | predictor num. | True | 351 | 30,05 | Distancia al paralelo de La Y. Correlación 1,00 con latitud. |
| `split_group` | `string` | partición | False | 0 | 0,00 | Grupo sellado. Comprueba disyunción de grupos en cada fold. |
| `split` | `string` | partición | False | 0 | 0,00 | Asignación sellada train/test. Sin partición fija de validación. |

### 2.3. Discrepancias y precisiones frente a la sección 3 del encargo

- **V6.** Con `pandas.Series.skew()`, la asimetría muestral de test es **4,0776 → 4,08**. El **4,04** del encargo se reproduce con el momento poblacional sin corrección de sesgo. Usa la misma convención para las tres poblaciones.
- **V4/V15.** El contrato pone `source` expresamente en `allow_in_X=False`. Ejecuta la comparación con y sin información de fuente como diagnóstico externo a X según §4.4. `geo_basis` y `geo_band` también están excluidas.
- **V7.** El 10,97 % de Q4 usa como denominador las 237 viviendas de Q4. Las 26 viviendas de ese quintil representan el 13,98 % de las 186 de test.
- **V17.** El 73 % de baños completos faltantes en iCasas es el redondeo de 72,55 %. Conserva la precisión en el notebook.

## 3. Protocolo de eficiencia

### 3.1. Lecturas y salidas

Carga el maestro una vez por ejecución. Calcula su hash sobre bytes y usa el mismo búfer para leerlo con `pandas.read_csv`. Pasa el DataFrame en memoria a F0. Aclara al lector qué campos vienen del CSV y cuáles se construyen en cada fold. F1 lee `fase0_resultados.json` para sus cifras. Libera el búfer y entrega al código de desarrollo únicamente train y metadatos autorizados. Restringe el test al custodio de F3 tras la auditoría de integridad.

Muestra a lo sumo `head(3)` de predictores aprobados y seguros. Prefiere agregados, `describe().T` por bloques, `value_counts().head(10)` y tablas de hasta 15 filas. Para dtypes, nulos, estratos, embudos y requisitos largos, conserva el detalle completo en archivos y presenta bloques cortos con su denominador. Omite `print(df)`, `to_string()` y cualquier salida con URL de ficha, `source_listing_id`, otros identificadores, texto libre de anuncios, PII, HTML o credenciales. Esto incluye excepciones, leyendas, tooltips, salidas de celdas y archivos de diagnóstico compartidos. Muestra nombres de columnas, conteos y categorías estructuradas verificadas. Documenta enlaces públicos de catálogo en el README y citas bibliográficas en el texto editorial.

Usa `verbose=0` y `sklearn.set_config(display='text')`. Silencia exclusivamente avisos conocidos con `warnings.filterwarnings`. Registra los errores de ajuste, convergencia e incompatibilidad sin volcar registros. Desactiva barras de progreso y logs por fold. Guarda `cv_results_` completos a disco y presenta el top 5. Define una sola vez `tabla_metricas`, `plot_pred_real`, `guardar_fig`, `evaluar_test_una_vez` y los scorers MAPE, MdAPE y MPE. Usa una celda de código por unidad lógica y funciones compartidas para evitar divergencias. Guarda las figuras de R4, R7, R11, R14, R15 y R25 con `savefig` a 100–120 dpi, insértalas en el informe y llama a `plt.close(fig)`.

### 3.2. Construcción y cómputo

Lee este prompt una vez. Referéncialo por ID. Genera las celdas con `nbformat` en pocas operaciones. Para corregir un fallo, aplica un parche localizado a la celda o archivo afectado. Ejecuta `jupyter nbconvert --execute` o `papermill` una vez por iteración de construcción. Lee el final del traceback, unas 30 líneas, y las verificaciones pertinentes. Durante el desarrollo configura `evaluacion_final=False`. Reserva la ejecución integral limpia con la evaluación habilitada para F3.

Antes de la corrida completa, mide el smoke test C08. Usa `n_jobs=-1` en un solo nivel de paralelismo y un hilo en trabajadores internos cuando corresponda. Conserva modelos ajustados, búsquedas completas, puntajes por fold, OOF, rondas, bitácora y embeddings t-SNE con `joblib`, parquet o CSV. Usa una carpeta persistente privada, en Drive montado o en una copia persistente del repo. La clave de caché debe incorporar SHA del corte y del plan, versión de código/librerías, semilla y hash de folds/configuración. Carga solo resultados compatibles, verifica su integridad y publica archivos mediante escritura temporal y reemplazo atómico. El sello de test tiene un ámbito independiente de las cachés de experimentación.

Usa un único calendario de folds por diseño, idéntico entre modelos y variantes. Comparte la misma especificación de preprocesador y crea un clon sin ajustar por fold. Tuning, comparación y curva de aprendizaje reutilizan ese calendario o el calendario formal prerregistrado cuando sean de tamaño distinto. Reutiliza predicciones y ajustes si coinciden todos sus insumos. Mantén acotada la búsqueda, reutiliza la Ronda 1 de F2 y resume las rondas en un máximo de seis filas. Mide tiempos reales, extrapola e informa el costo tanto con caché como en frío. Reserva cómputo para las dos técnicas obligatorias, el contraste formal, figuras y F3.

### 3.3. Conversación

Envía el resumen de F1 en una página como máximo y el de F3 en hasta 15 líneas. Usa tablas cuando haya comparaciones. No vuelques el prompt, celdas completas, datos individuales ni resultados ya mostrados. Continúa sin confirmaciones de rutina. Si una puerta bloquea la ejecución, informa el ID, el valor observado y la evidencia agregada. Escribe una sola vez la narrativa completa del informe. Conserva íntegros R1–R25 y subpuntos, V1–V19, T1, G_STOP con sus figuras, los asserts, los comentarios de IA, el README, las referencias y las explicaciones de métricas.

## 4. Fases, validaciones y puertas de decisión

### 4.1. F0 · Custodia y tabla T1

En C00 habilita la carga privada necesaria, verifica la primera huella y registra las versiones. En C02 ejecuta un único script que compruebe V1–V19. El único uso previo del corte completo, incluidas etiquetas de test, es la auditoría determinista del sello solicitada aquí, por ejemplo reconstruir los estratos o verificar la asimetría publicada. Guarda solo agregados y una máscara privada de coincidencias para la sensibilidad final. Todo análisis que pueda modificar una decisión, incluida la EDA de diseño, emplea exclusivamente train. El modelador, los scorers, los bucles, las figuras exploratorias y los cachés de tuning reciben cero filas de test.

Asigna a cada V un estado, valor esperado, valor observado, denominador, método, evidencia y acción. Algunos V contienen experimentos posteriores. En F0 valida sus prerrequisitos y registra punteros a las celdas que producirán el resultado. Un control de prerrequisitos superado nunca acredita un experimento todavía pendiente. Guarda T1, las 19 filas y los subcontroles en `A/fase0_resultados.json`. Muestra la salida compacta en dos bloques.

| T1 · Estado | Criterio | Acción verificable |
|---|---|---|
| **PASA** | Coincide el contrato o se cumple el control predefinido. | Registra el valor. En V con trabajo posterior, enlaza su evidencia pendiente por celda. |
| **ALERTA** | Hay una limitación observada, una coincidencia ambigua, escasez o señal estadística que aún requiere explicación. El sello y la separación siguen acreditados. | Cuantifica, documenta la decisión en F1 y continúa. Una correlación sospechosa exige inspección de origen antes de admitir la variable. |
| **FALLA** | Se rompe una aserción obligatoria, falta evidencia indispensable o se confirma fuga. | Detén la fase afectada. G1 bloquea todo ajuste ante FALLA en V1, V5, V10 o V15. Recupera el insumo auténtico o corrige el código y repite la validación afectada. |

**G1.** Bloquea el paso a F1 ante cualquier FALLA en V1/V5/V10/V15. Una ALERTA documentada permite continuar con la acción prevista en T1. En V10 registra en F0 la regla literal de §4.3 y su huella, y certifica que todavía no hay resultados de CV de este plan. En G2 vuelve a comprobarla contra el plan completo sellado antes del primer fit, incluso el smoke test. Trata una fuga demostrada por pares como FALLA de V5 y una identidad o asignación incompatible como FALLA de V1. Una alerta descriptiva auténtica, como un par ya dictaminado distinto, conserva su clasificación T1.

### 4.2. F0 · Controles V1–V19 y evidencia de referencia

Recalcula estos controles a partir de I50, el diccionario, los archivos de auditoría y el mapa. Informa discrepancias exactas en el JSON. Si a la copia de Colab le falta el archivo de pares, calcula los cruces en el entorno de construcción a partir del archivo real y congela los agregados, su método y la huella de origen en `fase0_resultados.json`. En el repositorio de este encargo ese archivo existe. Nunca deduzcas los cruces a partir de los totales de decisiones.

| ID | Verificación, valor de referencia y tratamiento |
|---|---|
| **V1** | Verifica 1.168 × 50, 439 casas y 729 departamentos. Los 36 insumos aprobados comprenden 23 numéricos, 4 categóricos y 9 booleanos. Hay 14 columnas fuera de X. Train tiene 982 (370/612) y test 186 (69/117), el 15,92 %, sin validation fijo. `validacion.json.resultado` debe ser `PASA`. Comprueba mapa, orden, unicidad, semilla `20261125` y asignación por grupo. El constructor apuntó al 18 %, con franja admisible 15–20 % y restricciones de elegibilidad histórica. Respeta la asignación efectiva. |
| **V2** | Verifica 1.168 `property_id`, URL canónicas, `snapshot_id` y `split_group` distintos, con tamaño máximo de grupo 1. Cruza ambos extremos de los pares con el maestro primero por ID y luego por captura, sin mostrarlos. Usa la conciliación de abajo. Comprueba también las coincidencias por atributos y congela la máscara antes de modelar. |
| **V3** | Examina nulos según I50, por tipo/fuente y su semántica. Construcción 29,54 %, total 4,02 %, ninguna fila carece de ambas. Terreno 92,72 % global y 82,46 % en casas. Ocho departamentos registran terreno, seis de arriendayvende, uno de pichincha y uno de plusvalia, cuatro en cada split. Contrasta con la evidencia agregada. Por defecto trata el terreno del departamento como NA estructural en la transformación y conserva intacto el registro original. |
| **V4** | Plusvalía 694 y Geo 343 reúnen 1.037/1.168 = 88,78 %. Cuantifica composición y soporte por portal. Prerregistra el diagnóstico emparejado con/sin fuente de C12 y los errores por fuente de C18/C21. |
| **V5** | Comprueba la lista prohibida del contrato y de R3, también después de cada transformación. Audita linaje de derivadas, nombres, tipos y contenido de X. Prueba patrones de URL, correos, teléfonos y texto libre solo en campos de texto y valida vocabularios categóricos. En train calcula correlaciones Pearson/Spearman con `price_usd` y soporte, también para derivadas. Marca para inspección, por defecto, abs(r) ≥ 0,95 con n ≥ 20. Las razones de precio y los proxies deterministas del objetivo se rechazan aunque no alcancen el umbral. Prueba que un predictor prohibido inyectado en memoria dispara el assert. |
| **V6** | Precio USD 29.000–4.000.000, máximo en Rumipamba/train. Skew muestral global/train/test 9,74/10,55/4,08 y de `log1p` en train 0,75. Construcción supera área total en 15 filas (9 departamentos, 6 casas) y terreno en 32 de 82 con ambos datos. En train hay 15 con ≥8 dormitorios. `quality_flags` es `[]`, `price_currency` es `USD` y `geo_band` es `norte` en el 100 %. Audita colas, m²/dormitorio y plausibilidad según tipo. La cuarentena ya contiene los casos extremos conocidos. |
| **V7** | Reconstruye `price_quantile` solo para comprobar el sello, mediante `pd.qcut` por `property_type` sobre las 1.168 filas, `labels=False, duplicates='drop'`, más 1. Compara las 10 filas, incluidos totales, con `resumen_ejecutivo.json/estratos` y `estratos_split.csv`. En test, casas Q1–Q5 = 18, 11, 14, 10, 16 y departamentos = 30, 21, 24, 16, 26. Las tasas Q1/Q4/Q5 dentro de sus estratos agregados son 19,75 %, 10,97 % y 18,18 %. Muestra n e IC por segmento. |
| **V8** | Verifica los soportes por tipo de V1. Estima prioritariamente un modelo conjunto con `property_type`. Las variantes por tipo usan solo CV de train, con el mismo presupuesto y atención a la varianza. |
| **V9** | Comprueba las fechas `2026-11-21`, `2026-11-25` y `2026-11-30`, con 285, 203 y 680 viviendas y medianas globales de oferta USD 139.900, 128.000 y 120.000. Las 285 primeras son de Geo y 607 de las últimas de Plusvalía. Explora fecha × portal en train con n por celda. Advierte la confusión entre composición y tiempo y la ausencia de validación temporal externa. |
| **V10** | Aplica la jerarquía de selección V10.a y declara los candidatos, incluyendo el tratamiento de variantes V10.b. Verifica que el registro preceda a todo resultado. |
| **V11** | Para los dos obligatorios imputa dentro del fold antes de `VarianceThreshold` y `SelectKBest`. Comprueba valores finitos y ancho válido en cada fold. Un HGB de NaN nativo sin selector puede figurar como extra explícito fuera de R6. |

| ID | Verificación, valor de referencia y tratamiento |
|---|---|
| **V12** | Ejecuta la puerta G1 y su segunda comprobación en G2. Una desviación de hash, X fuera de lista, fuga real o selección a posteriori impide abrir la corrida. |
| **V13** | Contrasta True/False/NA por cada uno de los nueve booleanos de I50. Siete solo tienen True o NA. `gated` tiene un único True. Solo `elevator` (90/63) y `storage` (64/1) tienen negación explícita. Preserva el triestado o compara presencia explícita. Prohíbe la imputación modal y verifica varianza por fold antes de R6. |
| **V14** | Las dos coordenadas y siete distancias comparten los mismos 351 nulos (30,05 %). Sobre pines observados, latitud y `dist_north_la_y_km` dan r y ρ = 1,00 a precisión de cálculo. Audita correlaciones y VIF en train. Registra VIF infinito ante singularidad. Define un único `pin_disponible` y evita duplicar nueve indicadores equivalentes. |
| **V15** | Deriva la lista permitida de `data_dictionary.csv.allow_in_X` con conversión booleana explícita (la cadena `"False"` requiere parseo). Verifica igualdad con `approved_features` de ambos contratos y audita el linaje desde cada predictor derivado a sus insumos permitidos. `geo_basis` tiene cinco niveles y `geo_band` uno. Cruza ambos con fuente y disponibilidad del pin en agregados. Ambos tienen permiso False. |
| **V16** | Estima la dispersión de comparables exclusivamente en train según el protocolo de abajo. Úsala para contextualizar la meta y la cobertura, sin transformar el objetivo en predictor. |
| **V17** | Entre portales, los nulos de construcción son 88,24 % en Doomos, 82,35 % en iCasas, 79,55 % en TuPropiedad, 70,85 % en Geo y 1,44 % en Plusvalía. En baños completos, Plusvalía tiene 0 %, Virtux 33,33 % y el resto 72,55–100 %. Para latitud, iCasas/Pichincha 100 %, Plusvalía 34,15 %, Doomos 29,41 % y Geo 14,58 %. Compara en CV con y sin indicadores de ausencia, incluido el pin. Cuantifica la dependencia del portal aun al excluir la columna `source`. |
| **V18** | En casas, total = terreno en 35 y total = construcción en 98. De las 64 con las tres áreas, solo dos tienen total ≈ construcción + terreno (tolerancia absoluta predefinida de 1 m²). En departamentos total = construcción en 147/461 con ambos datos. La mediana de total/construcción es 1,17 en casas y 1,13 en departamentos. Compara el relleno determinista desde total por tipo, conservando su origen. |
| **V19** | Compara I50 con las 50 columnas en orden, el dtype recuperado, rol único, nulos y permiso. Incluye constantes, objetivo, todos los metadatos, `split_group` y `split`. `price_quantile` carece de columna física en el maestro. |

**V2 · Conciliación que debe reproducirse.** La unidad de la tabla es una fila del archivo de decisiones de pares. Comprueba también la identidad distinta de los dos miembros. Una captura histórica y su sucesora pueden remitir a la misma vivienda actual.

| Decisión | Pares del archivo | Ambos IDs figuran | Dos viviendas distintas en maestro | Ambas capturas figuran | Cruzan train/test |
|---|---:|---:|---:|---:|---:|
| confirmar | 65 | 13 | 0 | 0 | 0 |
| reservar | 1.667 | 0 | 0 | 0 | 0 |
| distintos | 129 | 49 | 49 | 49 | 1 |
| Total | 1.861 | 62 | 49 | 49 | 1 |

Comprueba por separado la clave `(price_usd, property_type, bedrooms, total_m2, parish)` con `total_m2` observado y `dropna=False` en la agrupación. Hay cinco grupos de dos filas, tres con más de una fuente y uno entre particiones, un departamento de USD 74.000. Al exigir además `construction_m2`, `full_bathrooms` y `half_bathrooms` observados e iguales, no hay grupos repetidos en esa clave completa. Para casi-duplicados, bloquea por tipo, parroquia, dormitorios y baños conocidos, y cuantifica pares train/test con diferencia relativa simétrica ≤2 % en precio y ≤3 % en áreas homólogas observadas. Reporta dimensiones y cobertura comparables, tratando los faltantes como información desconocida. Distingue coincidencia de atributos de dictamen de identidad. Calcula la sensibilidad descriptiva en train con OOF y en test únicamente con predicciones congeladas en C21 y muestra n antes/después, sin reentrenar, recortar la muestra oficial ni decidir con esa sensibilidad.

**V3 · Semántica y excepciones.** En `age_years`, estacionamientos, alícuota y estado los nulos son 41,27 %, 16,35 %, 56,93 % y 87,76 %. I50 registra cinco campos con más de 90 % de ausencia entre área útil, áreas de terraza/patio y pisos. Distingue NA estructural, valor faltante y cero explícito. En 197 filas hay baños completos observados y medios baños ausentes. El supuesto conservador para `banos_totales = full_bathrooms + 0.5 × half_bathrooms` exige ambos componentes. Cualquier variante que equipare omisión con cero debe justificarse y compararse en train. Los mismos cinco registros sin `parish` y `sector_normalized` están en train y tienen `geo_basis = dos_parroquias_integramente_al_norte`. Usa una categoría desconocida sin inferir parroquia a partir del objetivo.

**V16 · Comparables.** Fija bandas contiguas de 10 m² de construcción observada, con borde izquierdo `10 × floor(construction_m2/10)`. Agrupa por tipo, parroquia, dormitorios y banda, todos conocidos. Exige n ≥ 5. Para cada vivienda usa la mediana del precio de las otras viviendas de su grupo, calcula APE y agrega por vivienda. Para cada grupo calcula MAD sin escalar dividido por la mediana del precio. Guarda resultados por grupo de forma agregada, mediana de esos coeficientes, n de grupos, filas cubiertas y porcentaje sobre 982. Con esta convención la referencia descriptiva es 11 grupos, 64/982 (6,52 %), MAPE 25,13 %, MdAPE 21,32 % y mediana de MAD/mediana 0,1613. Recalcula los valores. Comenta la cobertura, composición y variables omitidas. Este comparador estima dispersión entre ofertas observacionalmente parecidas. Su error no establece un límite matemático al de todos los modelos.

### 4.3. F1 · Plan escrito y puerta G2

Antes del primer resultado de CV, entrega en el chat una síntesis de hasta una página. Escribe la versión completa en la celda Markdown C03 y en `A/plan_F1.json`. Incluye fecha UTC, seed, huellas de datos y plan, hardware, presupuesto, recetas por variable, derivadas, selección filter, transformación del objetivo, candidatos, espacios discretos, scorer de tuning, folds comunes, contraste R12.a/b, rondas, figuras, G_STOP y la matriz de §6 con sus celdas. Justifica las decisiones con train y con los controles de integridad. Sella el plan en C04. Conserva su contenido y fecha en reconexiones. Cualquier corrección de implementación posterior deja rastro y no altera la regla tras conocer resultados.

**V10.a · Jerarquía que debes congelar.**

1. En cada ronda compara como máximo tres familias declaradas. Usa el menor RMSE medio de validación en USD. Calcula el error estándar del mejor con el método especificado de antemano (por defecto, varianza corregida de §5.3). Entre configuraciones a un error estándar del mínimo, aplica el orden de simplicidad predeclarado y después el menor RMSE. Usa por defecto lineal, bosque y boosting, y la versión conjunta más sencilla dentro de cada familia. Reporta además MAE, MAPE, MdAPE y MPE.
2. Mide el avance entre rondas sobre las **mismas viviendas y folds de train**, por MAPE y MdAPE de R25.a/c. Una ronda solo sustituye a la referencia aceptada si mejora al menos una de esas dos métricas en **≥0,5 puntos porcentuales**, el RMSE no sube más de **5 % relativo** y `abs(MPE_nuevo) ≤ abs(MPE_referencia)`. Compara con la última referencia aceptada. Registra también las rondas rechazadas.
3. Usa RMSE como scorer de refit por defecto. Si planteas tuning por MAPE en alguna ronda, fija ahora la ronda, el candidato y la forma de resolver el refit. Mantén la selección intrarronda y las salvaguardas anteriores. Elige al final el representante de la última ronda aceptada según esta regla y congélalo antes de F3.
4. **V10.b.** Una variante por tipo, mezcla o stacking usa únicamente las familias declaradas, se contabiliza como variante en la bitácora y recibe su presupuesto. La mediana de R8 es el control de referencia. El contraste R12 entre las dos familias obligatorias se mantiene con independencia del ganador. Una alternativa exploratoria con fuente nunca es elegible.

**F1.1 · Coste y sobreajuste.** Usa por defecto ≤90 min de F2.5 en el entorno de construcción del asistente y ≤45 min para el notebook completo en Colab gratuito, CPU de dos núcleos. Registra tiempo en frío y de reproducción con caché. Fija antes de cronometrar la regla de paso de 10 repeticiones × 10 folds a 2 repeticiones × 5 folds según el tiempo extrapolado, incluidos inferencia, interpretación y figuras. Justifica cualquier modificación a esos valores antes de ver resultados. Fija `gap = (MAPE_CV − MAPE_ref_entrenamiento) / MAPE_CV` y el umbral **0,60**. Para la lineal usa métricas en las porciones de ajuste de cada fold. En bosque usa OOB del entrenamiento del fold, con predicciones válidas y en USD. En boosting o en variantes sin OOB usa predicciones de CV interna sobre ese entrenamiento. Agrega con los mismos pesos y unidades que MAPE_CV. Prevé el caso MAPE_CV=0 y activa primero la revisión de plausibilidad. Registra ambos términos y la estimación del tiempo restante.

**G2.** Comprueba que §6 cubra 25/25 requisitos y todos sus subpuntos, cada uno con fase, celda y evidencia. Exige espacios finitos, preprocesamiento compartido de los comparadores obligatorios, reglas de desempate y parada, reserva para F3 y un `plan_F1.json` coherente con V10 de F0. Sella un digest verificable con marca de tiempo anterior al primer fit o caché de resultados de este experimento. Corrige la matriz o el plan antes de codificar los modelos.

### 4.4. F2 · Implementación en train

Implementa el cuaderno según la guía de celdas de §5.5. Ejecuta la EDA de train, tablas y figuras de procedencia, sectores, precios en USD en escalas original/log, áreas, relaciones por tipo, datos ausentes y anomalías. Calcula el embudo histórico separadamente. Pasa por el smoke test C08 antes de los modelos completos. Usa una submuestra reproducible de train que contenga ambos tipos, `n_iter=2` y CV de 2 repeticiones × 2 folds, preferiblemente unas 160 viviendas. Prueba transformación/inversa, selección, índices OOF, serialización y el guardián de test con dobles en un directorio temporal. Registra el tiempo y aplica mecánicamente la regla de presupuesto de F1. Empieza C09 con la mediana y la réplica orientativa de cinco folds de §1. Reutiliza una repetición de cinco folds cuando coincida el calendario. Si el diseño formal es de diez folds, mantén un calendario auxiliar de cinco solo para esa réplica. Continúa con los candidatos y la búsqueda acotada de C10.

**V4/V15 · Experimento pareado con y sin fuente.** Conserva X física y sus derivadas elegibles dentro de la lista blanca. En C12 compara el mismo predictor base sin fuente frente a ese predictor con un ajuste por portal, disponible solo en un diagnóstico de train. En cada entrenamiento exterior obtiene residuos internos OOF en USD y aprende un desplazamiento por `source`, por ejemplo la media residual contraída hacia cero con peso `n_s/(n_s+10)`. Para una fuente nueva usa ajuste cero. Aplica el ajuste usando el portal como metadato lateral en la validación exterior y compara con las mismas predicciones sin ajuste. Si utilizas desplazamientos en log, preregistra esa escala y vuelve a USD antes de puntuar. Así mides el valor incremental de conocer el portal bajo una hipótesis explícita. Publica las diferencias pareadas y su incertidumbre, incluidos sesgo y n por fuente. El ajuste de auditoría queda fuera del selector, de los candidatos desplegables, del test y de los modelos guardados como finales. No cambies `allow_in_X`.

**V17 · Experimento de indicadores.** En los mismos folds compara el modelo elegible sin banderas de ausencia frente al mismo con ellas. Desactiva también `pin_disponible`, banderas explícitas de origen/ausencia y duplicados que revelen lo mismo para el brazo sin indicadores. Conserva una codificación de valores observados compatible en ambos brazos y enumera qué señales aún pueden quedar implícitas en los valores imputados o en `no_mencionado`. Un cambio en rendimiento mide dependencia de patrones del portal y generalización entre fuentes. Si programas ambas ablaciones en C12, garantiza su ejecución como diagnóstico obligatorio incluso si G_STOP cerró la búsqueda antes de Ronda 2. Nunca las uses para reabrir una ronda cerrada.

### 4.5. F2.5 · Rondas de mejora, bitácora y G_STOP

La Ronda 0 es el control. Hay **a lo sumo cuatro rondas de modelos (1–4)**. La Ronda 1 reutiliza íntegramente F2. Las oportunidades de mejora efectiva son las Rondas 2–4. Computa en CV repetida de train y revisa G_STOP tras cada resultado de ronda. Registra fold, repetición y valores en USD antes de resumir.

| Ronda | Configuración prevista | Evidencia |
|---|---|---|
| **0** | `DummyRegressor(strategy='median')`. La mediana se ajusta en el entrenamiento de cada fold. | C09. Guarda OOF y cobertura sin coste de búsqueda adicional. |
| **1** | Ridge o ElasticNet, Random Forest y el extra declarado, con imputación/codificación estándar. Incluye versiones log para reproducir §1. | C09–C10. Reutiliza predicciones y resultados cacheados. Fija la referencia inicial con V10.a. |
| **2** | Compara `area_efectiva_m2 = construction_m2.fillna(total_m2)`, `construction_m2_is_null` y `area_efectiva_origen ∈ {construccion, total, ninguna}`. Prueba habilitar el relleno por separado para casas y departamentos. Prueba m²/dormitorio con denominador >0, baños según V3, `pin_disponible`, área × tipo, triestado de V13 y bloque espacial reducido de V14. | C12. Define combinaciones finitas en F1 y aísla el efecto del relleno por tipo y de los indicadores. Evita duplicar dentro de la misma receta una bandera idéntica creada por el imputador. |
| **3** | Compara objetivo original frente a `log1p/expm1`, L2 frente a pérdida robusta L1/Huber donde el estimador lo admita, o recorte/ponderación de colas. Evalúa corrección de Duan para modelos en log. | C13. Usa un estimador clonable que ajuste pesos o recorte `y` **solo en fit** sobre el entrenamiento del fold. Conserva y original y todas las filas en validación del fold/test. Un Pipeline ordinario no remuestrea y. |
| **4** | Refina una vecindad pequeña de parámetros ya declarados. Si F1 lo previó y cabe en presupuesto, compara el candidato común con dos ajustes por tipo o una mezcla/stacking de candidatos declarados. | C14. El metaestimador o los pesos aprendidos usan OOF de la CV interna de cada fold exterior. Una mezcla de pesos fijos debe haberse fijado en F1. Registra coste y aplica V10.a/b. |

Para Duan estima `S = mean(exp(residuo_log))` solo con el entrenamiento del fold, preferiblemente mediante predicciones internas OOF. En validación aplica `exp(pred_log) × S − 1`. La inversa simple produce el equivalente de una media geométrica en escala desplazada y coincide con una mediana condicional bajo supuestos sobre el residuo logarítmico. Mide el sesgo firmado y acepta la corrección según V10.a. Si limitas por plausibilidad una predicción negativa, congela la regla en F1 y aplícala idénticamente en CV y en la evaluación final.

**R25.d · Bitácora.** Escribe una fila por configuración realmente evaluada, incluido el baseline, el smoke etiquetado, las ablaciones, variantes rechazadas y fallos. Registra ID/hash, finalidad, ronda, familia, receta, hiperparámetros, folds/semilla, tiempo, estado, métricas de CV, brecha de ajuste y ruta a OOF. Identifica réplicas cacheadas por su clave sin volver a contarlas como ensayos nuevos. Reporta el número total de configuraciones únicas, distinguiendo selección de diagnóstico. Explica el optimismo que introduce seleccionar repetidamente sobre el mismo train.

**G_STOP · Evalúa estas cinco condiciones y registra la primera causa, ronda, tiempos y valores.**

1. Detén la búsqueda al alcanzar **simultáneamente** MAPE < 5 % y MdAPE < 5 % en CV de train con una referencia elegible. Antes de aceptar semejante valor, aplica obligatoriamente el control de plausibilidad del punto 5.
2. Declara meseta si en **dos rondas consecutivas de mejora** las reducciones en ambas métricas son <0,5 pp, **o** si el IC 95 % de la mejora pareada por fold incluye 0. Para que la segunda condición sea reproducible, fija MAPE como contraste cuando su mejora llegue a 0,5 pp, MdAPE cuando sea la única que llegue y MAPE por defecto cuando ninguna llegue. Reporta siempre ambos IC con la corrección de §5.3. Compara contra la referencia aceptada y documenta el signo de la diferencia.
3. Detén al completar la Ronda 4 o consumir el presupuesto de F1. Si la siguiente ronda ya no cabe según el tiempo medido, ciérrala como no ejecutada por presupuesto. Reserva el coste de los requisitos obligatorios fuera del bucle.
4. Detén ante brecha de sobreajuste superior al umbral F1.1 para el candidato que propondrías aceptar. Conserva la última referencia admisible y deja constancia de la familia y el modo de estimar la brecha.
5. **Pausa antes de aceptar cualquier MAPE de CV <8 %, incluso si está por debajo de 5 %.** Repite V5 y revisa V1/V2/V15, linaje, OOF, coincidencias, escalas, divisor porcentual, cachés y cualquier acceso a test. Si se confirma fuga, invalida ese resultado y aplica G1. Si la revisión pasa, documenta el resultado verificado y aplica los demás criterios. La pausa no autoriza ensayos adicionales ni excepciones al presupuesto.

Congela en C15 la versión aceptada y las dos versiones obligatorias para R12. La parada termina la búsqueda. Completa igualmente la comparación formal, la interpretación, las figuras y la evaluación única que correspondan. Marca las rondas omitidas con el motivo y sin métricas fabricadas.

**R25 · Diagnóstico de brecha frente a la meta < 5 % y recomendaciones.** Si G_STOP cierra sin cumplir la meta, usa este título en el notebook y entrega **todos** los elementos siguientes. Si se cumple, conserva la tabla de evolución, la ECDF y la auditoría de plausibilidad. Usa las unidades y agregaciones de §5.2.

| Producto | Evidencia cuantitativa y figura obligatoria |
|---|---|
| Evolución y convergencia | Desde Ronda 0 hasta la última ejecutada, presenta RMSE, MAE, R², MAPE, MdAPE, MPE y porcentajes dentro de ±5 %, ±10 % y ±20 %. Identifica referencia y rondas rechazadas. Traza MAPE/MdAPE con línea horizontal al 5 % y RMSE en USD en un panel distinto. Añade barras de incertidumbre de CV y documenta su cálculo. |
| Distribución relativa | Traza ECDF de APE OOF medio por vivienda entre repeticiones. Marca el porcentaje acumulado a 5 %, 10 %, 15 % y 20 %, y el número de viviendas. Distingue cobertura por vivienda de la tasa por predicción repetida. |
| Segmentos y calidad | Grafica error OOF con/sin construcción, con/sin pin, por quintil de precio, tipo y fuente. Incluye n, MAPE, MdAPE y MPE, más incertidumbre cuando el soporte lo permita. Para quintiles de diagnóstico usa bordes de train por tipo, separados de V7. |
| Sesgo y varianza | Curva de aprendizaje del candidato congelado con error de entrenamiento y de CV frente al tamaño muestral real. Interpreta la pendiente y la brecha, con incertidumbre. Distingue evidencia compatible con falta de n, señales ausentes o alta varianza y reconoce los casos inconclusos. |
| Comparables y acciones | Confronta la brecha con V16 y su cobertura. Prioriza acciones cuantificadas a partir de errores, faltantes y soporte reales. Considera remediar construcción en Geo, verificar terreno y pin por tipo/fuente, captar estado/edad/piso, ampliar estratos escasos como Q4 o zonas poco cubiertas y obtener precios de cierre en un estudio separado. Para cada acción cita segmento, n, brecha observada, variable/fuente a mejorar y medida para una futura validación. Los precios anunciados incorporan negociación e información no observada. |

### 4.6. F3 · Evaluación única y puerta G3

Ejecuta el notebook completo, desde un kernel limpio, usando el plan congelado. Prepara antes del test el pipeline final ajustado exclusivamente con las 982 viviendas de train, el baseline ajustado al mismo train, los bordes de los segmentos y todos los criterios de evaluación. Ejecuta R13.a según §5.4. Calcula R14 y la parte descriptiva de R25 en test únicamente a partir de los vectores guardados. La elección, las transformaciones y el entrenamiento quedan cerrados al abrir el test.

**G3.** Exige un sello final único y completo, 186 predicciones del modelo y 186 del baseline, evaluación en USD y porcentajes con IC bootstrap, concordancia de hashes, asserts anti-fuga en verde, motivo de G_STOP y diagnóstico exigible. Verifica que existan y se visualicen las figuras de EDA, t-SNE, optimización, aprendizaje, residuos, interpretación y diagnóstico. Ejecuta la checklist de §6, revisa que ninguna salida de ejecución contenga direcciones web ni texto libre de anuncios, que los comentarios de IA estén presentes y que el README y las versiones permitan reproducir la ejecución. En hasta 15 líneas informa rutas, integridad, configuraciones, modelo seleccionado, CV, métricas finales con incertidumbre, causa de parada y principales límites. Si falla una verificación después de sellar test, repara únicamente presentación o cálculo descriptivo a partir de los vectores congelados.

## 5. Especificación técnica y mapa de celdas

### 5.1. Preprocesamiento, modelos y búsqueda

Construye `X = df.loc[:, aprobadas]` por lista blanca explícita, con un subconjunto documentado para cada variante. Separa y, máscaras y metadatos de auditoría antes de exponer entradas a los pipelines. Bloquea precio, cualquier derivado del objetivo (incluidos precio/m², cuantiles o resúmenes de precio por grupo), URL, IDs, partición, grupo, fechas, procedencia, texto libre y PII. La mediana de comparables V16 y los quintiles utilizados para colorear o segmentar se mantienen fuera de X. Conserva los valores faltantes en el maestro. Imputa únicamente dentro del pipeline y nunca inventes viviendas, etiquetas ni atributos observados.

Aplica `Pipeline` y `ColumnTransformer`. Compara por defecto `SimpleImputer(strategy='median', add_indicator=True)` con una alternativa acotada, por ejemplo `KNNImputer(n_neighbors=5)` en numéricas continuas con escala adecuada aprendida por fold. Si eliges `IterativeImputer`, documenta su habilitación, semilla y coste. Fija en F1 para cada campo de I50 si se utiliza el valor imputado, NaN nativo, una marca o el descarte, incluidos los campos casi vacíos de V3. Conserva una política estable para columnas completamente vacías dentro de un fold. Distingue banderas estructurales de NA verdadero y de ceros observados. Decide qué indicadores generar para mantener una sola señal de pin y evitar copias exactas.

Para categóricas usa `SimpleImputer(strategy='constant', fill_value='desconocido')` y `OneHotEncoder(handle_unknown='ignore', min_frequency=...)`. Considera `min_frequency` 3 o 5, con 12 parroquias y 19 sectores observados en train. Para booleanos convierte explícitamente a `True/False/no_mencionado` o a mención explícita y conserva las negaciones observadas. Usa `VarianceThreshold` ajustado en el fold antes de `SelectKBest`, con umbral preregistrado para constantes o presencia casi nula. Estandariza numéricas para la familia lineal y para distancias cuando corresponda. Cualquier estimación de escala, imputación, rareza de categoría, VIF usado en selección o puntuación de un predictor supervisado se obtiene solo en la porción de ajuste. Las derivadas deterministas pueden calcularse fila a fila. Evita compartir transformadores ya ajustados entre folds.

Usa `SelectKBest(f_regression)` o `mutual_info_regression` con semilla y k como hiperparámetro. La entrada del selector debe ser finita. Maneja de forma determinista `k > p` tras one-hot y filtro dentro de cada fold, por ejemplo `k_efectivo = min(k, p_disponible)`. Registra el ancho real y decide qué hacer si queda vacío. Audita los nombres y el linaje de las columnas seleccionadas. Sitúa la transformación de y en el regresor final, por ejemplo `Pipeline(pre → varianza → filtro → TransformedTargetRegressor(regressor=..., func=log1p, inverse_func=expm1))`, para que los dos comparadores formales apliquen el mismo filtro a la misma escala de y.

Congela un espacio finito en F1. Esta base permite una réplica completa y se puede modificar **antes** de la primera CV con justificación y presupuesto.

| Familia y propósito | Parámetros o variantes | Límite inicial orientativo |
|---|---|---|
| Mediana · R8 | `DummyRegressor(strategy='median')` en USD. | Una configuración, mismos folds. |
| Ridge · R9, lineal interpretable y regularizada | `alpha ∈ {0.1, 1, 10, 100}`, objetivo USD/log según ronda. Si eliges ElasticNet en su lugar, fija `alpha ∈ {0.001,0.01,0.1,1}` y `l1_ratio ∈ {0.1,0.5,0.9}` y revisa convergencia. | Hasta 8 combinaciones compartiendo presupuesto con k. |
| Random Forest · R9, interacciones y no linealidad | `n_estimators ∈ {96,160}`, `max_depth ∈ {8,16,None}`, `min_samples_leaf ∈ {2,5,10}`, `max_features ∈ {0.6,1.0}`, `bootstrap=True`. | Hasta 6 combinaciones prerregistradas o aleatorias con semilla, además de la referencia simple. |
| HistGradientBoosting · tercer candidato si se declara | Propuesta por defecto para reproducir §1. `learning_rate ∈ {0.04,0.08}`, `max_leaf_nodes ∈ {7,15}`, `l2_regularization ∈ {1,10}` y `max_iter ∈ {80,120}`. Verifica las pérdidas admitidas por la versión instalada. | Hasta 4 combinaciones. Si únicamente reproduces el antecedente, etiquétalo como control histórico y exclúyelo de la competición desde F1. |
| Receta de variables común | `k ∈ {8,16,'all'}`, agrupación infrecuente, indicadores y recetas por ronda de §4.5. | Muestrea combinaciones conjuntas. Evita el producto cartesiano de todas las decisiones. |

Usa `RandomizedSearchCV` o `GridSearchCV` acotado, `scoring` múltiple y refit según V10.a. Fija los defaults de las versiones de referencia, incluidas semillas, y etiqueta las diferencias con la ejecución histórica cuando falten sus hiperparámetros. En R3 emplea `absolute_error` para el criterio de bosque o la pérdida de HGB si la versión lo admite. Huber requiere un estimador compatible declarado en F1 dentro de la familia lineal o un envoltorio de pesos robustos. No atribuyas a un estimador una pérdida que su API no implemente. Para las técnicas obligatorias, conserva imputación y filter aunque el extra pueda usar NaN nativo. Si el extra requiere matriz densa, acota memoria y contrasta el esquema de entrada.

### 5.2. Métricas, predicciones fuera de fold y trazabilidad

Comprueba y > 0, predicciones finitas y alineación de índices. Calcula cada error sobre y original en USD, tras invertir cualquier transformación. Conserva resultados a precisión completa. Redondea solo al presentar.

| Métrica | Definición e interpretación |
|---|---|
| MAE, RMSE | `mean(abs(ŷ−y))` y `sqrt(mean((ŷ−y)²))` en USD. El segundo da mayor peso a errores extremos. |
| R² | `1 − Σ(y−ŷ)² / Σ(y−ȳ)²`. Contrasta la pérdida cuadrática con predecir la media del conjunto evaluado. Puede ser negativo. |
| **R25.a** · APE, MAPE, MdAPE | `APEᵢ = abs(ŷᵢ−yᵢ)/yᵢ`, `MAPE = 100 × media(APE)` y `MdAPE = 100 × mediana(APE)`. La función de scikit-learn para MAPE devuelve fracción. Multiplica por 100 una sola vez. |
| Cobertura ±x % | `100 × media(APE ≤ x/100)`. Reporta x = 5, 10, 20 y añade 15 en la ECDF. |
| MPE firmado | `100 × media((ŷ−y)/y)`. Positivo indica sobreestimación media relativa. El MAPE pondera más los errores en viviendas baratas y puede favorecer predicciones bajas. Con factores multiplicativos recíprocos, predecir 2y produce 100 % de APE y predecir y/2, 50 %. Los desvíos absolutos iguales respecto del mismo y contribuyen igual. |

**R25.b y R25.c.** Para cada repetición guarda exactamente una predicción OOF en USD por vivienda de train y por modelo. Comprueba una cobertura de 982/982 y disyunción de `split_group` en todos los folds. Calcula APE en cada repetición **antes** de combinar. Sea `aᵢ` la media de esos APE para la vivienda i. Para G_STOP y avance entre rondas usa `100 × mean(aᵢ)` y `100 × median(aᵢ)`. Para ECDF y segmentos usa esos mismos `aᵢ`. Reporta además las tasas de acierto por predicción repetida y etiqueta explícitamente qué unidad muestreal usa cada tabla. Calcula MPE de los errores firmados, promediando por vivienda. En R12 y el RMSE medio de selección conserva las métricas **por fold** sobre sus datos de validación. El promedio de RMSE por fold y el RMSE sobre todas las predicciones pueden diferir. Una predicción promedio entre repeticiones sirve para un gráfico si se etiqueta, pero calcular el APE después de promediar las predicciones alteraría el criterio de parada. Puedes fijar en F1 una meta intermedia a partir de V16, manteniendo el umbral dual formal.

Para V6 informa RMSE OOF de train con y sin la vivienda de USD 4.000.000, a partir de las mismas predicciones. El máximo está en train. Conserva íntegra la evaluación oficial de test y explica cómo las diferentes colas afectan su comparación con el RMSE de CV. Acompaña con MAE, MAPE y MdAPE. En V2 reporta las sensibilidades de coincidencias solo como descriptivas, con denominadores efectivos.

### 5.3. CV, contrastes y figuras de train

Fija `SEED=20261125` en Python, NumPy, modelos, búsquedas, t-SNE, bootstrap y cualquier muestreo. Materializa por posición los folds exteriores y verifica que no se comparta ningún grupo. Con 982 grupos unitarios en train, `RepeatedKFold(n_splits=5,n_repeats=2,random_state=SEED)` implementa la opción 2×5. La opción preferida para inferencia y, si cabe, para tuning es `n_splits=10,n_repeats=10`. El grupo unitario permite usar RepeatedKFold sin romper la unidad de vivienda. Un mapa diferente debe causar FALLA en V1. No generes otra partición fija. Usa el tiempo medido en C08 para ejecutar la rama presupuestada de F1 y deja la decisión y la extrapolación por escrito.

**R12.a/b · Contraste principal en C16.** Congela las versiones post-F2.5 de lineal y bosque y sus hiperparámetros antes del contraste. Construye dos pipelines con **idéntica receta de predictores, imputación, escala, filtro, k y semilla de selección** en cada fold. Comprueba igualdad efectiva de nombres seleccionados por fold. Si las recetas ganadoras de familia difieren, usa la receta común de la ronda aceptada conforme a una regla fijada en F1 y los parámetros de cada familia ya evaluados para ella. Reserva desde F1 esas parejas de configuraciones. Si el ganador operativo es HGB o un ensamble, este contraste entre las dos obligatorias sigue vigente. Repite como sensibilidad con sus versiones de Ronda 1 conservando los mismos folds y una receta común de esa ronda.

Para cada uno de J = repeticiones × k folds calcula `dᵢ = RMSE_lineal,i − RMSE_bosque,i` en USD. Un valor positivo favorece al bosque. Implementa explícitamente Nadeau–Bengio usando varianza muestral de las diferencias.

```text
s² = var(d, ddof=1)                 J = repeticiones × k
q = n_validación_fold / n_ajuste_fold ≈ 1/(k−1)
SE_corregido = sqrt((1/J + q) × s²)
t = media(d) / SE_corregido          gl = J−1
p_bilateral = 2 × t_dist.sf(abs(t), gl)
IC95 = media(d) ± t_dist.ppf(0.975, gl) × SE_corregido
```

Usa `q = 1/(k−1)` para el diseño k-fold y muestra la comprobación con los tamaños reales cuando difieran en una fila. Aquí la validación del fold pertenece íntegramente a train. Informa diferencia media en USD con IC, efecto relativo frente al comparador y, si hay varianza, efecto estandarizado emparejado `d_z = media(d)/sd(d)`. Reporta mediana de diferencias y Wilcoxon de rangos con signo como sensibilidad, indicando ceros/empates. Si todas las diferencias son nulas o la varianza se anula, describe el caso degenerado y evita divisiones por cero o p-valores ficticios. Explica simetría/aproximación, dependencia entre folds, tamaño efectivo, incertidumbre tras tuning y limitación causal. RMSE es el contraste primario. MAE y MAPE son secundarios. Fija α bilateral en 0,05 y declara las familias de hipótesis de antemano. Aplica Holm cuando se contrasten varias métricas o un tercer modelo, publica p crudo y ajustado y distingue el análisis post-F2.5 de la sensibilidad de Ronda 1. Para IC de mejoras por ronda aplica las diferencias emparejadas al mismo fold y la misma corrección.

**R7.** En C11 ajusta sobre X_train un preprocesador exploratorio imputado y sin selección supervisada. Reduce inicialmente con PCA a 30–50 componentes factibles, acotados por n y por el ancho disponible. Si hay menos de 30, usa el máximo válido y regístralo. Con matriz dispersa, densifica solo si cabe o justifica SVD truncada. Ejecuta t-SNE 2D con perplexity 15, 30 y 50, semilla fija, parámetros explícitos y caché. Colorea por quintiles de precio derivados de train y declara su convención. Explica sensibilidad a la perplexity, pérdida de distancias globales y límites para inferir grupos o capacidad predictiva. El embedding se limita a train.

**R11.** Traza el error de CV frente a hiperparámetros desde `cv_results_` con incertidumbre y marca la alternativa elegida. Para la curva de aprendizaje usa los mismos índices de CV, tamaños crecientes por ejemplo 20/40/60/80/100 % de entrenamiento de cada fold, unidades en viviendas y métrica identificada. Muestra error de ajuste y de validación. Conserva los mismos puntos en las interpretaciones de R25.

**R15.** Sobre particiones de validación de train con los modelos ya fijados, calcula `permutation_importance` con al menos 30 permutaciones por variable original, semilla fija y caída de puntuación en unidades identificables. Permuta la columna bruta antes del pipeline para desplazar juntos los niveles one-hot y deja recalcular sus derivadas. Para bloques correlacionados muestra también una permutación conjunta y reconoce el reparto de importancia. Añade PDP de una o dos variables con soporte suficiente y documenta el rango evaluado. SHAP es opcional y solo si cabe en el entorno. Explica los límites causales y el efecto de variables correlacionadas. Guarda y reutiliza este análisis antes de abrir el test.

### 5.4. Evaluador final, privacidad y repositorio

**R13.a.** Implementa `evaluar_test_una_vez()` como la única función que materializa el holdout para predicción. Exige que el plan, los modelos finales y el corte coincidan con sus huellas. En un directorio **persistente y único para el corte/proyecto**, independiente del hash de las rondas, crea `A/test_usado.flag` mediante creación exclusiva (`open(...,'x')` o `O_CREAT|O_EXCL`) **antes de acceder al holdout para predecir**. Una segunda invocación directa debe lanzar error, incluso tras reiniciar el kernel. Registra estado reservado/completo y huellas del plan, datos, modelo y resultados. Si el proceso se interrumpe, conserva sello y artefactos durables, comprueba qué resultados se pueden recuperar e informa un bloqueo si falta alguno. La recuperación nunca autoriza invocar predict otra vez sobre test ni borrar el sello.

Dentro de esa función haz exactamente un `modelo_final.predict(X_test)` y un `baseline.predict(X_test)`. Guarda inmediatamente ambos vectores alineados con `y_test` y un ordinal anónimo, más los segmentos autorizados por el plan (tipo, fuente, disponibilidad de construcción/pin, rango y coincidencia V2), sin IDs nativos ni URL. Comprueba longitud, alineación y finitud antes de marcar estado completo. En ejecuciones con sello completo valida los hashes y reproduce el informe leyendo exclusivamente los resultados congelados. No invoques de nuevo la función ni reanudes el entrenamiento de ese experimento. Separa esta ruta de reproducción del primer recorrido limpio. Prueba el rechazo de la doble llamada con un fixture artificial diminuto en un directorio temporal, nunca con los datos del proyecto.

Para modelo y baseline publica MAE, RMSE, R², MAPE, MdAPE, MPE y coberturas a ±5 %, ±10 % y ±20 %. Calcula IC 95 % bootstrap, por ejemplo 5.000 remuestras con semilla sobre viviendas o grupos, conservando juntos observado y ambas predicciones. Si estratificas por tipo, declara que el IC condiciona la mezcla observada. Usa las mismas remuestras para comparar modelo y baseline. Si un segmento es diminuto, informa n y marca un IC inestimable o impreciso en vez de darle una exactitud aparente. Reutiliza los vectores para observado vs. predicho con diagonal, residuos `y−ŷ` vs. predicho, histograma, QQ y errores por rango de precio, tipo, fuente, construcción y, cuando corresponda, pin. Reutiliza bordes de quintil aprendidos en train con extremos abiertos. Explica signo de residuos y de MPE. El ajuste final conserva únicamente train, incluso después de emitir las métricas.

**R17/R20.** Une fuentes anteriores y actuales de `resumen_ejecutivo.json` con `fuentes` por su clave, incluyendo AC con 1→0. Informa maestro previo 1.689 y actual 1.168. Para cada fuente muestra antes → después, URL descubiertas como conteo, fichas leídas, retiradas 404/410, errores/bloqueos, descartes por regla y netas nuevas verificadas. Distingue altas nuevas de diferencia neta de tamaño. Reproduce además `auditoria/embudo_reglas.csv` con `source, regla, antes, retiradas, despues` y comprueba `antes − retiradas = despues` en cada paso, incluyendo filtros y deduplicación. Concilia los **17.589** `id_entrada` únicos de `ledger_filas.csv` con `entradas_esperadas.csv` y el desglose por origen de `resumen_ejecutivo.json/ledger`. Distingue entradas de auditoría de viviendas únicas, ya que varias entradas acreditan una misma vivienda. En el informe incluye la tabla de embudo por fuente, el desglose por regla, cobertura por sector/tipo, proporciones faltantes y una valoración del tamaño/representatividad. Presenta los detalles largos en bloques de hasta 15 filas con enlace al archivo agregado completo.

**R18/R19/R19.a.** Actualiza el README con instrucciones desde un Colab limpio para tres modos de carga privada. Para subida manual usa `google.colab.files.upload()` con los insumos necesarios o un paquete de directorios que conserve hashes. Para Drive usa `drive.mount` y rutas configurables. Para un clon privado usa un token de solo lectura de `google.colab.userdata.get(...)` (Colab Secrets), autenticación efímera sin eco y sin dejar el token en URL, comando impreso, historial, `.git/config`, notebook o salidas. Comprueba que los artefactos persistentes, en particular el sello, sobrevivan a las reconexiones en los tres modos. Documenta cómo restaurarlos al usar subida manual. Fija versiones de Python y librerías en el README y de paquetes en `requirements.txt` después de probar compatibilidad, conservando las dependencias de extracción existentes. Comprueba las firmas disponibles de `root_mean_squared_error` (alternativa `sqrt(mean_squared_error)`), `OneHotEncoder`, `min_frequency`, `sparse_output`, `TSNE` y `SimpleImputer`. Instala solo dependencias justificadas. Entrega el enlace relativo al notebook y explica cómo abrirlo desde Colab con acceso autorizado. Registra el runtime realmente probado. Si únicamente puedes ejecutar un kernel compatible fuera de Colab, etiqueta ese entorno y deja la comprobación específica de Colab pendiente de evidencia.

Documenta las instrucciones reales de extracción y análisis, las fuentes y sus URL **de catálogo**, criterios de venta/tipo/ubicación, deduplicación, cobertura y las tres fechas, así como condiciones consultadas y límites de frecuencia realmente aplicados. Distingue las condiciones documentadas de los ajustes observados en cada corrida. Las fuentes con restricciones merecen una descripción fiel del acceso histórico. Usa los archivos de configuración y los informes sellados. El flujo de modelado usa el corte cerrado y no requiere extraer de nuevo. Mantén dentro del repo privado el dataset procesado, el diccionario y la procedencia. Prepara una lista explícita de archivos para publicar, excluye HTML originales, capturas, datos crudos de contacto, PII, tokens y cachés sensibles. El repositorio local carece de remoto configurado. Da en el README instrucciones para que el propietario cree el repositorio **privado** y verifique el acceso. No configures remotos ni hagas push.

### 5.5. Celdas numeradas del informe

Usa estos IDs en el contenido y en `cell.metadata`. La primera celda física es C00 de código y la última es C23 de Markdown. Añade narrativa dentro del informe por tema, por ejemplo mediante celdas Markdown auxiliares vinculadas a estos IDs.

| Celda | Unidad de trabajo |
|---|---|
| C00 | Comentarios de IA R22 con el nombre del Prompt B y sus instrucciones referenciadas por ID, además de prompts suplementarios pertinentes saneados. Resolver carga privada, hash del CSV, semilla y versiones. |
| C01 | Motivación, población, objetivo y alcance de la estimación de oferta. |
| C02 | Ejecutar F0 una vez. Escribir T1/V1–V19 y abrir G1. |
| C03 | Plan completo aprobado en F1, matriz y cronología. |
| C04 | Verificar y sellar `plan_F1.json`. Ejecutar G2. |
| C05 | Procedencia, embudos, ledger, cobertura por sector/fuente y decisiones de limpieza. |
| C06 | EDA de train con distribuciones, relaciones, nulos y colas. |
| C07 | Fábricas de pipelines, linaje de variables, métricas, gráficos y utilidades de caché. |
| C08 | Folds comunes, smoke test, tiempo extrapolado y elección mecánica del diseño. |
| C09 | Mediana y antecedentes de cinco folds recalculados en train. |
| C10 | Ronda 1 y tuning de candidatos base. |
| C11 | t-SNE en train, sensibilidad a perplexity y limitaciones. |

| Celda | Unidad de trabajo |
|---|---|
| C12 | Ronda 2 si procede. Ablaciones fuente/indicadores y semántica de las áreas conforme a su finalidad. |
| C13 | Ronda 3, colas, pérdida robusta y corrección de retransformación si procede. |
| C14 | Ronda 4, refinamiento o variante interna si procede. |
| C15 | Consolidar bitácora, decisión de G_STOP y especificaciones congeladas. |
| C16 | Contraste formal post-F2.5 y sensibilidad de Ronda 1. |
| C17 | Gráfica de optimización y curva de aprendizaje. |
| C18 | Diagnóstico porcentual OOF, ECDF, evolución, segmentos, comparables y recomendaciones. |
| C19 | Interpretación sobre train, ajuste final exclusivamente en train, baseline y congelación antes de test. |
| C20 | Evaluación única o reproducción desde sello final conforme a R13.a. |
| C21 | Métricas finales, IC bootstrap, predicho/real, residuos, segmentos y sensibilidad V2. |
| C22 | Discusión, limitaciones, conclusiones, checklist, referencias IEEE y comprobación de G3. |
| C23 | Markdown final **Guía de defensa**, de hasta una página, para todos los integrantes. Incluye decisiones, cifras del resultado, posibles preguntas y evidencia para responderlas. |

## 6. Criterios binarios de aceptación y trazabilidad

Esta matriz cumple dos funciones. En F1 vincula requisitos con fases y celdas. En F3 sustituye cada casilla por **1** si se verifica con evidencia ejecutada o **0** si falta, e incorpora el nombre exacto del archivo, figura o salida. Un 0 obligatorio deja G3 sin aprobar. Un extra opcional omitido según el plan no invalida las dos técnicas obligatorias. Conserva los subcontroles indicados dentro de su fila y marca sus resultados individualmente.

| Requisito | Fase | Celda | Verificación | 0/1 |
|---|---|---|---|:---:|
| R1 | F1/F3 | C01, C22 | Define precio total de oferta en USD, viviendas en venta al norte de Quito y alcance frente a avalúo/cierre. | ☐ |
| R2 | F0/F3 | C00, C02, C19–C21 | Mapa y seed verificados, 982/186, folds solo en train, ajuste final solo en train y custodia única. | ☐ |
| R3 | F0/F2 | C02, C07–C10, C19 | X por lista blanca, prueba negativa de fuga, ninguna derivada prohibida y transformaciones fit por fold. | ☐ |
| R4 | F0/F2 | C02, C05–C06 | EDA de procedencia, cobertura, distribución, áreas y relaciones, nulos, inconsistencias, duplicados y atípicos. Cada decisión tiene razón y n afectado. | ☐ |
| R5 | F2 | C07, C10, C12 | Pipelines reproducibles con imputación, codificación y escala conforme al tipo y al estimador. | ☐ |
| R6 | F2/F2.5 | C07, C10, C12, C16 | Selección filter ajustada dentro del fold para ambos obligatorios, con k en búsqueda y rasgos auditables. | ☐ |
| R7 | F2 | C11 | Embeddings t-SNE 2D en train, tres perplexities, colores por rango de precio y discusión de limitaciones. | ☐ |
| R8 | F2/F3 | C09, C20–C21 | Baseline mediana en cada ajuste de CV y mediana del train completo en su única predicción de test. | ☐ |
| R9 | F1/F2 | C03, C09–C10 | Justifica y ejecuta lineal regularizada y Random Forest. Identifica de antemano el papel de HGB y variantes. | ☐ |
| R10 | F1/F2 | C03–C04, C08–C10 | Búsqueda acotada con CV repetida solo en train. Folds comunes, tiempos medidos y decisión 10×10 o 2×5. | ☐ |
| R11 | F2.5 | C17–C18 | Gráfica de optimización y curva de aprendizaje con incertidumbre, ejes y unidades. | ☐ |
| R12, R12.a, R12.b | F1/F2.5 | C03, C15–C16 | (a) t corregido, fórmula, gl, IC y efecto. (b) versiones finales de las dos técnicas con misma X y folds, sensibilidad Ronda 1, Wilcoxon, RMSE primario, MAE/MAPE secundarios y Holm según familia. | ☐ |
| R13, R13.a | F1/F3 | C04, C15, C19–C21 | Selección antes de test, MAE/RMSE en USD y R² explicados, porcentajes, baseline e IC. (a) una función, sello persistente, rechazo de doble llamada y vectores congelados. | ☐ |

| Requisito | Fase | Celda | Verificación | 0/1 |
|---|---|---|---|:---:|
| R14 | F2.5/F3 | C18, C21 | Predicho vs. real, residuos vs. predicho, histograma y QQ. Error por precio, tipo, fuente y construcción con sus n. | ☐ |
| R15 | F2.5 | C19 | Permutation importance con ≥30 repeticiones, grupos de variables, PDP y límites causales. | ☐ |
| R16 | F3 | C05, C18, C22 | Discute sesgos de portales, fechas, muestra, información omitida, oferta vs. cierre y validez fuera de la zona. | ☐ |
| R17 | F0/F2/F3 | C02, C05–C06, C22 | Embudo por fuente y regla, conciliación de 17.589 entradas, n final, faltantes, cobertura por sector/tipo y juicio sobre suficiencia. | ☐ |
| R18 | F3 | C00–C23, README | Notebook como informe, ejecución integral en kernel limpio y enlace funcional desde el README. | ☐ |
| R19, R19.a | F0/F3 | C00, C22, README | Entrega para GitHub privado, estructura, instrucciones, requirements probados y privacidad. (a) subida manual, Drive y token en Colab Secrets documentados, sin filtrar credenciales ni datos de anuncios. | ☐ |
| R20 | F0/F2/F3 | C02, C05, C22, README | Dataset y diccionario sellados, fuentes/catálogos, búsqueda, tres fechas, deduplicación, condiciones y límites de acceso documentados. | ☐ |
| R21 | F3 | C22 | Bibliografía IEEE verificable y vinculada a los métodos realmente ejecutados. | ☐ |
| R22 | F0/F3 | C00, C22 | Bloque inicial de comentarios de código con referencia al Prompt B, IDs e instrucciones pertinentes de IA, sin PII. | ☐ |
| R23 | F0/F3 | C00, C04, C08, C22 | Hash en primera celda física, semilla, versiones ejecutadas, folds, configuración y artefactos reproducibles. | ☐ |
| R24 | F3 | C23 | Última celda Markdown «Guía de defensa», máximo una página, para todos los integrantes. | ☐ |
| R25, R25.a, R25.b, R25.c, R25.d | F1/F2.5/F3 | C03–C04, C09–C18, C20–C22 | (a) Fórmulas, unidades, MPE y coberturas. (b) Meta dual en CV de train. (c) OOF por repetición, ECDF y segmentos. (d) Bitácora, número de configuraciones y optimismo de selección. G_STOP registrado y diagnóstico con gráficos y acciones cuando procede. | ☐ |

## 7. Referencias IEEE para el ejecutor

Cita en el notebook únicamente los trabajos aplicados y renuméralos por orden de primera mención. Contrasta edición, volumen y páginas con la ficha editorial o el original antes de añadir otros. Usa DOI o ficha oficial en el texto bibliográfico. Los enlaces siguientes acreditan las referencias de este prompt.

[1] F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011. [JMLR](https://jmlr.org/papers/v12/pedregosa11a.html)

[2] C. Nadeau y Y. Bengio, “Inference for the Generalization Error,” *Machine Learning*, vol. 52, pp. 239–281, 2003. [Springer](https://link.springer.com/article/10.1023/A:1024068626366)

[3] L. van der Maaten y G. Hinton, “Visualizing Data using t-SNE,” *J. Mach. Learn. Res.*, vol. 9, pp. 2579–2605, 2008. [JMLR](https://www.jmlr.org/papers/v9/vandermaaten08a.html)

[4] L. Breiman, “Random Forests,” *Machine Learning*, vol. 45, n.º 1, pp. 5–32, 2001. [Artículo](https://doi.org/10.1023/A:1010933404324)

[5] A. E. Hoerl y R. W. Kennard, “Ridge Regression: Biased Estimation for Nonorthogonal Problems,” *Technometrics*, vol. 12, n.º 1, pp. 55–67, 1970. [Artículo](https://doi.org/10.1080/00401706.1970.10488634)

[6] S. M. Lundberg y S.-I. Lee, “A Unified Approach to Interpreting Model Predictions,” en *Advances in Neural Information Processing Systems 30*, 2017. Usa esta referencia si ejecutas SHAP. [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)

[7] R. R. Bouckaert y E. Frank, “Evaluating the Replicability of Significance Tests for Comparing Learning Algorithms,” en *PAKDD 2004*, LNCS, vol. 3056, pp. 3–12, 2004. [Springer](https://doi.org/10.1007/978-3-540-24775-3_3)

[8] R. J. Hyndman y A. B. Koehler, “Another Look at Measures of Forecast Accuracy,” *Int. J. Forecasting*, vol. 22, n.º 4, pp. 679–688, 2006. [Original del autor](https://robjhyndman.com/publications/another-look-at-measures-of-forecast-accuracy/)

[9] N. Duan, “Smearing Estimate: A Nonparametric Retransformation Method,” *J. Amer. Statist. Assoc.*, vol. 78, n.º 383, pp. 605–610, 1983. [Artículo](https://doi.org/10.1080/01621459.1983.10478017)

[10] S. Holm, “A Simple Sequentially Rejective Multiple Test Procedure,” *Scand. J. Statist.*, vol. 6, n.º 2, pp. 65–70, 1979. [Revista](https://www.jstor.org/stable/4615733)

[11] P. J. Huber, “Robust Estimation of a Location Parameter,” *Ann. Math. Statist.*, vol. 35, n.º 1, pp. 73–101, 1964. [Artículo](https://doi.org/10.1214/aoms/1177703732)

[12] J. H. Friedman, “Greedy Function Approximation: A Gradient Boosting Machine,” *Ann. Statist.*, vol. 29, n.º 5, pp. 1189–1232, 2001. [Artículo](https://doi.org/10.1214/aos/1013203451)

[13] D. H. Wolpert, “Stacked Generalization,” *Neural Networks*, vol. 5, n.º 2, pp. 241–259, 1992. [Artículo](https://doi.org/10.1016/S0893-6080(05)80023-1)

[14] A. Fisher, C. Rudin y F. Dominici, “All Models are Wrong, but Many are Useful: Learning a Variable's Importance by Studying an Entire Class of Prediction Models Simultaneously,” *J. Mach. Learn. Res.*, vol. 20, n.º 177, pp. 1–81, 2019. [JMLR](https://jmlr.org/papers/v20/18-760.html)

[15] B. Efron y R. J. Tibshirani, *An Introduction to the Bootstrap*. Nueva York, EE. UU., Chapman & Hall, 1993. [Bibliografía del coautor](https://cap.stanford.edu/profiles/viewCV?facultyId=4688&name=Robert_Tibshirani)

Para compatibilidad de API usa las firmas de la versión instalada y la documentación oficial correspondiente. [RepeatedKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RepeatedKFold.html) · [TransformedTargetRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.compose.TransformedTargetRegressor.html) · [TSNE](https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html)
