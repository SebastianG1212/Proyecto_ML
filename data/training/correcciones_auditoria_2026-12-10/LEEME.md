# Auditoría de la data y diagnóstico del modelo · 10/12/2026 (rama `correcciones`)

**CSV nuevo:** `data/training/viviendas_norte_quito_v20261207b_paso4_auditoria_texto.csv`
**Parte de:** `data/training/viviendas_norte_quito_v20261207b_paso3_casas_deptos_corregidos.csv` (rama persona3-correcciones-casas-deptos, 17,220 %), que no se modifica.

## Resultado (MAPE medio de los mismos 5 folds, validación sobre las 1.032 viviendas comunes)
| Variante | semilla 202610 | 202611 | 202612 |
|---|---|---|---|
| paso3 (punto de partida) | 17,220 | 17,472 | 17,394 |
| **paso4 (auditoría del texto)** | **17,067** | **17,238** | **17,247** |
| paso4 sin las 34 altas sin verificar | 17,110 | | |
| paso4 sin el edificio completo (regla de alcance, ver abajo) | 17,014 | | |
| paso4 sin altas y sin el edificio | 17,018 | | |

La mejora se repite en las tres semillas de folds (entre −0,15 y −0,23 puntos). Las 186 viviendas de prueba no se tocaron: todas las correcciones tienen split=train.

## Qué se corrigió (`correcciones_auditoria_texto.csv`, 188 celdas en 108 viviendas)
Cada valor nuevo sale de la descripción capturada del anuncio (`listing_snapshots` en `data/quito.sqlite3`). La columna `dato_en_anuncio` guarda el fragmento literal.

- **Hallazgo principal: casi toda la data "completa" está imputada.** En `v20261207b` estaban vacíos `construction_m2` (428), `age_years` (554), `hoa_monthly_usd` (740), baños completos (426), medios baños (598), parqueaderos (241), coordenadas (381) y casi todos los booleanos. El CSV "completado" los rellenó sin dejar indicador. En Geopropiedades, `construction_m2` imputado es siempre ≈ 0,87–0,90 × el área total del portal.
- **Áreas (30 viviendas, 80 celdas de `construction_m2`).** Donde el texto publica el área construida o habitable, se usó ese valor (p. ej. "DEPARTAMENTO DE 197 METROS", donde el CSV tenía 132 m²). Además, en las filas con `area_principal_origen = construida_texto`, `construction_m2` seguía imputado y distinto del área principal; se igualó (50 celdas). Terreno de 5 casas según el texto.
- **Antigüedad (14).** Valores imputados que contradicen el texto (p. ej. edad 1 en una casa que "a pesar de sus 36 años"…).
- **Alícuota (26).** Valores imputados que contradicen el texto (p. ej. 76 frente a "Se paga alícuota de $199,48").
- **Dormitorios/baños (1 casa).**

Reproducir:
```bash
python persona1_2/src/auditoria_construir_correcciones.py        # regenera el registro
python persona1_2/src/aplicar_correcciones_v2.py data/training/viviendas_norte_quito_v20261207b_paso3_casas_deptos_corregidos.csv \
  data/training/correcciones_auditoria_2026-12-10/correcciones_auditoria_texto.csv /tmp/paso4.csv   # igual al CSV nuevo
python persona1_2/src/evaluar_variantes_v2.py /tmp/paso4.csv [--semilla 202611] [--excluir ID]
```

## Pendientes (los dos primeros ya se aplicaron, ver la sección de exclusiones)
- **Edificio completo:** `f1a1bf6ed6171432cef84dd7cc0cae6a` (Geo 10544, USD 349.999) no es un departamento: "Vendo edificio de departamentos… 5 departamentos". Regla propuesta, aplicable igual a prueba: *se excluyen anuncios de edificios completos o de varias unidades*. Con esa regla: 17,014 %.
- **34 altas sin verificar** (`../correcciones_2026-12-10/altas_sin_verificar.csv`): si son artificiales, conviene quitarlas. Su efecto es mínimo (17,067 → 17,110).
- **Duplicados:** `06489da4…` (Plusvalía) y `63344415…` (Geo) son la misma vivienda (mismo pin, precio, área y dormitorios) en distintos `cv_group`. `273d80de…` (prueba) y `914f5edb…` (train) parecen la misma vivienda (USD 195.000, 167 m², 2 dorm., a 200 m). Esto vuelve un poco optimista la validación.

## Diagnóstico: ¿overfitting o underfitting? (`curva_aprendizaje.csv`)
| Filas de entrenamiento (≈) | MAPE train | MAPE validación |
|---|---|---|
| 171 | 7,6 | 19,5 |
| 298 | 7,5 | 18,8 |
| 426 | 7,5 | 18,1 |
| 597 | 8,0 | 17,8 |
| 725 | 7,9 | 17,4 |
| 853 | 8,0 | 17,2 |

- La brecha train/validación (8 % vs 17 %) indica **varianza alta (overfitting)**: el ensamble memoriza parte del ruido del precio de oferta.
- Pero **regularizar no ayuda**: con menos hojas, más `min_child_samples`, L2, menos árboles o promedio de 5 semillas de LightGBM, el MAPE queda entre 17,07 y 17,10 %. Los hiperparámetros están en una meseta.
- La validación baja ≈ 0,8 puntos cada vez que se duplica la data. Llegar a 10 % por esta vía requeriría cientos de veces más viviendas.
- **El límite es el ruido del precio de oferta.** Viviendas casi gemelas (mismo tipo, a menos de 150 m, área a ±5 %, mismos dormitorios, baños y antigüedad a ±3 años) difieren en precio un 10 % de mediana y un 14 % de media (12 pares). El modelo ya predice con 13,8 % de mediana. Aunque se borraran a mano las 5 % peores filas, el MAPE quedaría en 15,3 %.

**Conclusión:** con estos datos, un 10 % honesto no es alcanzable. El mejor número honesto de esta rama es **17,07 %** (17,01 % si se aprueba la regla del edificio completo).

## Exclusiones aprobadas y barrido anti-overfitting (segunda ronda)

### Reglas de exclusión (`excluidas.csv`, 14 viviendas de train)
Las dos reglas se aplicarían igual a la prueba. Las 186 viviendas de prueba no se modifican.
1. **Edificio completo o varias unidades:** `f1a1bf6e…` ("Vendo edificio de departamentos… 5 departamentos").
2. **Duplicados** (`regla_duplicados.py`): mismo tipo y dormitorios, precio a ±1 %, área principal a ±4 % y pines a ≤ 250 m, en distinto `cv_group`. Hay 13 casos (`duplicados_quitados.csv`). En 10 se conserva una copia en train (Plusvalía si existe). En 3 la otra copia está en prueba (`273d80de…`, `56890baa…`, `58e7ccbb…`), así que se quita la de train.

Quitar los duplicados **sube** el MAPE honesto de 17,067 a **17,164 %**, porque el modelo encontraba la respuesta en la copia. Las cifras anteriores eran un poco optimistas.

### Barrido (`barrido/`, mismos 5 folds, sin las 14 excluidas)
| Familia | Variantes probadas | Rango de MAPE |
|---|---|---|
| Restricciones de árboles | max_depth 4 y 6, num_leaves 7 y 15, min_child_samples 20 y 40, min_split_gain, path_smooth, max_bin 63 | 17,15 – 17,19 |
| Tasa de aprendizaje / nº de árboles | lr 0,01 con 2.000 y 4.500 árboles, 600 árboles | 17,16 – 17,19 |
| Submuestreo | subsample 0,5, colsample 0,4 y 0,2, extra_trees | 17,13 – 17,18 |
| L1 / L2 | reg_alpha 1 y 5, reg_lambda 20 | 17,16 – 17,19 |
| Objetivo (sobre log-precio) | L2, Huber, L2 + extra_trees, combinaciones con colsample | 17,07 – 17,12 (ninguno mejora en las 3 semillas) |
| Indicadores de imputación | volver a NaN los valores imputados (la tubería añade indicadores) | 17,14 – 17,40 (peor) |
| Selección de variables | sin booleanos, sin estado/piso, sin alícuota, sin áreas escasas, sin distancias | 17,13 – 17,21 |
| Modelos más simples (`evaluar_final_correcciones.py`) | LightGBM solo 18,45; Ridge 19,07; kNN geográfico 22,80 | peores que el ensamble |
| Mezcla ensamble + modelo simple | +LightGBM solo 10/20/30 %, +Ridge, +kNN | **80/20 con LightGBM solo: única mejora estable** |

El log-precio, el target encoding con CV interno, el stacking Ridge + LightGBM + texto y los comparables ya estaban en el modelo. Las restricciones monótonas no se probaron porque LightGBM recibe la matriz ya transformada y sin nombres de columnas.

### Resultado final (`evaluar_final_correcciones.py`)
| Semilla de folds | Ensamble | **Final 80/20** |
|---|---|---|
| 202610 | 17,164 | **17,076** |
| 202611 | 17,321 | **17,241** |
| 202612 | 17,265 | **17,218** |

**Conclusión de la segunda ronda:** la brecha train/validación no se cierra con regularización. Ninguna de las 34 variantes de árboles o variables mejora de forma estable, y la mezcla 80/20 solo aporta ≈ 0,07 puntos. El número honesto queda en **17,08 %** en los folds estándar (17,18 % de media en las 3 semillas), sin duplicados y con la data corregida. El 10 % sigue fuera de alcance por el ruido del precio de oferta.

## Tercera ronda: más texto real, variables nuevas y data artificial

**CSV final:** `data/training/viviendas_norte_quito_v20261207b_paso5_relleno_texto.csv` = paso4 + `correcciones_relleno_texto.csv`.

1. **Más valores reales del texto (14 celdas).** Se buscaron, con reglas estrictas, todos los campos que estaban imputados (área construida, antigüedad, alícuota) y cuyo valor aparece una sola vez en el texto. Se descartaron los casos ambiguos (dos casas, rangos). MAPE: 17,164 → **17,137 %**.
2. **Variables nuevas del texto** (`variables_texto_extra.py`, reglas fijas que no miran el precio): estado, acabados, vista, piso alto, número de amenidades, remodelado, parqueadero cubierto, "negociable", "urgente/remate", suite independiente, largo del texto. **No mejoran** (17,15–17,18 %), porque el TF-IDF del texto ya estaba en el modelo.
3. **Data artificial** (`sinteticos_en_fold.py`). Se crea solo dentro del entrenamiento de cada fold, interpolando entre una vivienda real y uno de sus 5 vecinos reales más parecidos del mismo tipo. Esas filas llevan un id `sintetico_*` y `es_sintetico=True`, y nunca entran a validación ni a prueba. Proporciones probadas (artificiales/reales): 10 %, 25 % y 50 % (9 %, 20 % y 33 % del entrenamiento). **No mejoran** (17,19, 17,17 y 17,41 %), así que el modelo final **no usa data artificial**: 100 % real.

### Resultado final: paso5 + mezcla 80/20, sin las 14 excluidas, MAPE solo sobre 1.018 viviendas reales
| Semilla de folds | MAPE total | Casas | Departamentos |
|---|---|---|---|
| 202610 | **17,049** | 18,18 | 16,36 |
| 202611 | 17,257 | 18,12 | 16,73 |
| 202612 | 17,162 | 18,03 | 16,62 |

Recorrido completo en los folds estándar: 17,220 (paso3) → 17,067 (texto) → 17,164 (sin duplicados, número honesto) → 17,137 (más texto) → **17,049** (mezcla 80/20).

## Cuarta ronda: anuncios nuevos reales (captura del 10/12/2026)

Desde la nube los portales están bloqueados, así que la descarga se hizo desde el equipo del equipo de trabajo. Solo páginas públicas, respetando robots.txt y con pausas de 3 s. Archivos: `data/imports/2026-12-10-nuevos/`.
- 1.201 anuncios únicos de venta de casas y departamentos. 370 ya estaban en la base. El validador territorial del proyecto dejó **148 al norte de La Y** (`nuevos_anuncios_2026-12-10.csv`) y 379 "en revisión" (`…_revisar.csv`).
- `integrar_nuevos_anuncios.py` los mapea al esquema con los valores publicados. Lo que no se publica queda vacío y lo imputa la tubería dentro de cada fold. El terreno de las casas de Plusvalía es la "superficie total", con la misma regla que el 10/12. Las coordenadas que faltan se reemplazan por el centroide del sector (`geo_basis=centroide_sector_nuevo`) y las distancias se recalculan con `config/hitos_norte.yaml`.
- Duplicados (mismo tipo y dormitorios, precio ±1 %, área ±4 %) contra train, contra **prueba** y entre las nuevas: se quitan 83 (35 con la misma URL y 48 por características, una de ellas copia de una vivienda de prueba). Quedan **59 viviendas nuevas (32 casas y 27 departamentos)**, que **solo entrenan**: nunca entran a validación ni a prueba. Detalle por fila en `registro_nuevos_anuncios.csv`.
- **CSV:** `viviendas_norte_quito_v20261207b_paso6_nuevos_anuncios.csv` (paso5 + 59 filas `split=train` con `quality_flags=["nuevo_2026-12-10"]`).

### Resultado (mezcla 80/20, sin las 14 excluidas, MAPE solo sobre las mismas 1.018 viviendas reales)
| Semilla | paso5 | **paso6 (+59 nuevas)** | Casas | Departamentos |
|---|---|---|---|---|
| 202610 | 17,049 | **16,866** | 17,94 | 16,22 |
| 202611 | 17,257 | **17,118** | 18,00 | 16,58 |
| 202612 | 17,162 | **17,050** | 17,97 | 16,48 |

Las 59 viviendas bajan el error unos 0,15 puntos en las tres semillas, lo que concuerda con la curva de aprendizaje.
Agregar además los 61 anuncios "en revisión" de sectores claramente al norte (con centroide del sector) da lo mismo en promedio (16,95 / 17,10 / 16,99), así que no se incluyeron.

Reproducir:
```bash
python persona1_2/src/integrar_nuevos_anuncios.py data/training/viviendas_norte_quito_v20261207b_paso5_relleno_texto.csv \
  data/imports/2026-12-10-nuevos/nuevos_anuncios_2026-12-10.csv /tmp/paso6.csv /tmp/registro.csv /tmp/quito_textos_nuevos.sqlite3
python persona1_2/src/evaluar_final_correcciones.py --csv /tmp/paso6.csv --db_textos /tmp/quito_textos_nuevos.sqlite3 [--semilla 202611]
```

## Quinta ronda: segunda tanda de anuncios nuevos (captura 10b)

Captura desde el mismo equipo, con las mismas reglas: Arriendayvende, Virtux, Geopropiedades (casas) e icasas (casas del norte). Plusvalía respondió con un desafío de acceso (403) y no se forzó. De 835 casas y departamentos en venta, 357 ya estaban y **203 son nuevas al norte de La Y** (`nuevos_anuncios_2026-12-10b.csv`; otras 249 quedaron en revisión en `…_10b_revisar.csv`).
- Al aplicar la misma deduplicación de `integrar_nuevos_anuncios.py` se quitan 72 duplicados por características (son la misma casa en otro portal o ya estaban en la base) y 4 duplicados internos. Quedan **123 viviendas nuevas (121 casas y 2 departamentos), que solo entrenan**. Detalle en `registro_nuevos_anuncios_b.csv`.
- Solo el 37 % de estas casas trae el área construida, porque icasas casi nunca la publica. Cuando falta, el área principal es la total publicada (`total_portal`).
- **CSV:** `viviendas_norte_quito_v20261207b_paso7_nuevos_anuncios_b.csv` (paso6 + 123 filas). En total hay 182 viviendas nuevas reales en entrenamiento.

| Semilla | paso6 | **paso7 (+123)** | Casas | Departamentos |
|---|---|---|---|---|
| 202610 | 16,866 | **16,826** | 17,76 | 16,26 |
| 202611 | 17,118 | **17,033** | 17,94 | 16,48 |
| 202612 | 17,050 | **16,964** | 17,83 | 16,43 |

El MAPE se calcula solo sobre las mismas 1.018 viviendas reales de validación. La mejora se repite en las tres semillas (−0,04 a −0,09) y se concentra en las casas.

```bash
python persona1_2/src/integrar_nuevos_anuncios.py data/training/viviendas_norte_quito_v20261207b_paso5_relleno_texto.csv data/imports/2026-12-10-nuevos/nuevos_anuncios_2026-12-10.csv /tmp/p6.csv /tmp/r6.csv /tmp/t6.sqlite3
SRC_DB=/tmp/t6.sqlite3 python persona1_2/src/integrar_nuevos_anuncios.py /tmp/p6.csv data/imports/2026-12-10-nuevos/nuevos_anuncios_2026-12-10b.csv /tmp/p7.csv /tmp/r7.csv /tmp/t7.sqlite3
python persona1_2/src/evaluar_final_correcciones.py --csv /tmp/p7.csv --db_textos /tmp/t7.sqlite3 [--semilla 202611]
```

## Sexta ronda: áreas desde el texto, casas "en revisión" y reajuste

1. **Áreas del texto en las viviendas nuevas.** Ahora `integrar_nuevos_anuncios.py` completa `construction_m2` con el área construida o habitable que publica la descripción (misma regla `area_desde_texto` de Persona 1; se descarta si supera 1,5 × el total). También completa el terreno de las casas cuando el texto da un único valor ("terreno de 300 m2"). Así se llenan 40 áreas y 9 terrenos. Con `AREA_TEXTO=0` se reproducen exactamente paso6 y paso7. Efecto aislado: 16,80 / 17,06 / 16,93, es decir neutro.
2. **Casas "en revisión" de sectores claramente al norte** (`data/imports/2026-12-10-nuevos/revisar_casas_sectores_norte.csv`). Son los anuncios cuyo motivo es solo "ubicación insuficiente" y cuyo sector declarado está entero al norte de La Y: Carcelén, Ponceano, El Condado, Cotocollao, Comité del Pueblo, Kennedy, San Isidro del Inca y Monteserrín. Se usa el centroide del sector, porque el pin no es confiable. Tras deduplicar entran 51 casas. Con los departamentos de esos sectores el MAPE de departamentos empeoraba (16,83 / 17,01 / 16,93 en total), así que se dejaron fuera. Ojo: esa elección se hizo mirando los mismos folds.
3. **Reajuste con más filas** (`barrido/configs_reajuste_paso8.json`): con más hojas, menos `min_child_samples`, más árboles con lr 0,02, colsample 0,6 o pérdida L2, todo queda entre 16,78 y 16,82 (ensamble solo). No se cambian los hiperparámetros.

**CSV:** `viviendas_norte_quito_v20261207b_paso8_area_texto_revisar_casas.csv`. Son 1.481 filas: 229 viviendas nuevas reales solo de entrenamiento (200 casas y 29 departamentos) y las mismas 186 de prueba sin tocar.

| Semilla | paso7 | **paso8** | Casas | Departamentos |
|---|---|---|---|---|
| 202610 | 16,826 | **16,772** | 17,62 | 16,26 |
| 202611 | 17,033 | **16,961** | 17,71 | 16,51 |
| 202612 | 16,964 | **16,934** | 17,66 | 16,49 |

```bash
python persona1_2/src/integrar_nuevos_anuncios.py data/training/viviendas_norte_quito_v20261207b_paso5_relleno_texto.csv data/imports/2026-12-10-nuevos/nuevos_anuncios_2026-12-10.csv /tmp/b6.csv /tmp/r.csv /tmp/b6.sqlite3
SRC_DB=/tmp/b6.sqlite3 python persona1_2/src/integrar_nuevos_anuncios.py /tmp/b6.csv data/imports/2026-12-10-nuevos/nuevos_anuncios_2026-12-10b.csv /tmp/b7.csv /tmp/r.csv /tmp/b7.sqlite3
SRC_DB=/tmp/b7.sqlite3 python persona1_2/src/integrar_nuevos_anuncios.py /tmp/b7.csv data/imports/2026-12-10-nuevos/revisar_casas_sectores_norte.csv /tmp/p8.csv /tmp/r.csv /tmp/b8.sqlite3
python persona1_2/src/evaluar_final_correcciones.py --csv /tmp/p8.csv --db_textos /tmp/b8.sqlite3 [--semilla 202611]
```

## Séptima ronda: tercera tanda (captura del 11/12)

Se capturaron más páginas de casas en icasas, doomos y tupropiedad, y Plusvalía volvió a responder sin desafío. Hay 188 viviendas nuevas al norte de La Y y 231 en revisión (`data/imports/2026-12-11-nuevos/`).
- Al integrar con `integrar_nuevos_anuncios.py` (áreas del texto incluidas) se quitan los duplicados contra train, prueba y las tandas anteriores. Entran **97 viviendas (36 casas y 61 departamentos)**. Con la misma regla de la sexta ronda (casas "en revisión" por ubicación insuficiente, en sectores enteramente al norte, con centroide) entran 7 casas más.
- **CSV:** `viviendas_norte_quito_v20261207b_paso9_tanda3.csv`. Son 1.585 filas: **333 viviendas nuevas reales solo de entrenamiento (243 casas y 90 departamentos)**, y las 186 de prueba sin tocar.

| Semilla | paso8 | **paso9** | Casas | Departamentos |
|---|---|---|---|---|
| 202610 | 16,772 | **16,632** | 17,49 | 16,11 |
| 202611 | 16,961 | **16,839** | 17,73 | 16,30 |
| 202612 | 16,934 | **16,755** | 17,61 | 16,23 |

(Solo la tanda 3, sin las 7 casas en revisión: 16,658 / 16,872 / 16,810.)

```bash
# después de reproducir paso8 (ver sexta ronda; deja /tmp/p8.csv y /tmp/b8.sqlite3)
SRC_DB=/tmp/b8.sqlite3 python persona1_2/src/integrar_nuevos_anuncios.py /tmp/p8.csv data/imports/2026-12-11-nuevos/nuevos_anuncios_2026-12-11.csv /tmp/q9.csv /tmp/r.csv /tmp/q9.sqlite3
SRC_DB=/tmp/q9.sqlite3 python persona1_2/src/integrar_nuevos_anuncios.py /tmp/q9.csv data/imports/2026-12-11-nuevos/revisar_casas_sectores_norte.csv /tmp/p9.csv /tmp/r.csv /tmp/q10.sqlite3
python persona1_2/src/evaluar_final_correcciones.py --csv /tmp/p9.csv --db_textos /tmp/q10.sqlite3 [--semilla 202611]
```
