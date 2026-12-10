# Correcciones del 10/12/2026: casas y departamentos

**CSV nuevo:** `data/training/viviendas_norte_quito_v20261207b_paso3_casas_deptos_corregidos.csv`
**Parte de:** `data/training/viviendas_norte_quito_v20261207b_paso2_faltantes_restaurados.csv` (rama persona3, 69e146e), que no se modifica.

## Resultado (mismos 5 folds de `evaluar_campos_escasos.py`)
| Variante | semilla 202610 | 202611 | 202612 | Casas > 250k (202610) |
|---|---|---|---|---|
| Base persona3 | 17,330 | 17,603 | 17,569 | 23,77 |
| Solo departamentos | 17,269 | 17,577 | 17,545 | 23,72 |
| Solo casas | 17,295 | 17,511 | 17,448 | 23,21 |
| **Combinada** | **17,220** | **17,472** | **17,394** | **23,11** |

La validación se hace solo sobre las 1.032 viviendas comunes, las 34 altas solo entrenan y las 186 viviendas de prueba no cambian (ninguna corrección tiene split=test).

## Reproducir
```bash
B=data/training/viviendas_norte_quito_v20261207b_paso2_faltantes_restaurados.csv
D=data/training/correcciones_2026-12-10
python persona1_2/src/aplicar_correcciones.py $B $D/registro_correcciones_casas.csv /tmp/paso_casas.csv
python persona1_2/src/aplicar_correcciones.py /tmp/paso_casas.csv $D/correcciones_deptos_110k.csv /tmp/combinada.csv   # igual al CSV nuevo
python persona1_2/src/evaluar_variantes.py Combinada=/tmp/combinada.csv [--semilla 202611]
```

## Casas (`registro_correcciones_casas.csv`, 530 celdas, 317 casas)
Todos los valores salen de lo capturado del anuncio (`data/imports/2026-11-25/plusvalia_norte_ml.csv` o `listing_snapshots` en `data/quito.sqlite3`). La columna `dato_anuncio` muestra el valor publicado.
- **Terreno.** En las casas, Plusvalía publica el terreno como "superficie total". En 302 casas, `land_m2` tenía un valor imputado que no aparece en la ficha y se reemplazó por el terreno publicado. Donde `total_m2` estaba imputado se puso el total de la ficha. Se omitió una ficha con 18.432 m², que parece un error de tipeo.
- **Construcción.** En 5 casas, `construction_m2` tenía el área total. Se puso el área construida publicada.
- **Ubicación.** En 22 casas > 250k, la coordenada imputada estaba a más de 300 m del pin de la ficha. Se usó el pin de la ficha y se recalcularon las 7 distancias con `config/hitos_norte.yaml`. Ojo: varios de esos pines los comparten varios anuncios.

## Departamentos (`correcciones_deptos_110k.csv`, 15 celdas, 11 departamentos ≤ USD 110k)
Se revisaron en línea y en las capturas los 25 con mayor error (`deptos_hasta_110k_25_revisados.csv`). Se corrigieron baños (6), área útil (3), parqueaderos (2), dormitorios (2), antigüedad (1) y construcción (1) según la ficha.

## Pendiente: `altas_sin_verificar.csv`
Hay 34 casas que solo entrenan (agregadas después del 07/12) y no aparecen en ninguna base de scraping del repositorio. Sus URL y valores siguen una plantilla. Si son datos artificiales, hay que declararlo en el informe. Sin ellas, el MAPE base pasa de 17,33 % a 17,35 %.
