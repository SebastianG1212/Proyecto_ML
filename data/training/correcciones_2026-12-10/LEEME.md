# Correcciones del 10/12/2026: casas y departamentos

- **CSV corregido:** `data/training/viviendas_norte_quito_v20261207b_paso3_casas_deptos_corregidos.csv`
- **CSV de partida (no se modifica):** `data/training/viviendas_norte_quito_v20261207b_paso2_faltantes_restaurados.csv`

## Resultado (MAPE en los mismos 5 folds)

| Variante | Semilla 202610 | 202611 | 202612 | Casas > 250k |
|---|---|---|---|---|
| Base | 17,330 | 17,603 | 17,569 | 23,77 |
| Solo departamentos | 17,269 | 17,577 | 17,545 | 23,72 |
| Solo casas | 17,295 | 17,511 | 17,448 | 23,21 |
| **Ambas** | **17,220** | **17,472** | **17,394** | **23,11** |

Se valida solo con las 1.032 viviendas comunes. Ninguna corrección toca la prueba.

## Reproducir

```bash
B=data/training/viviendas_norte_quito_v20261207b_paso2_faltantes_restaurados.csv
D=data/training/correcciones_2026-12-10
python modelado/src/aplicar_correcciones.py $B $D/registro_correcciones_casas.csv /tmp/paso_casas.csv
python modelado/src/aplicar_correcciones.py /tmp/paso_casas.csv $D/correcciones_deptos_110k.csv /tmp/combinada.csv
python modelado/src/evaluar_variantes.py Combinada=/tmp/combinada.csv
```

## Qué se corrigió

Todos los valores salen de la ficha capturada del anuncio. La columna `dato_anuncio` muestra el valor publicado.

- **Casas** (`registro_correcciones_casas.csv`, 530 celdas en 317 casas):
  - Terreno: en 302 casas se cambió un valor imputado por el terreno publicado.
  - Construcción: en 5 casas se cambió el área total por el área construida.
  - Ubicación: en 22 casas caras se usó el pin de la ficha y se recalcularon las distancias. Varios de esos pines se repiten entre anuncios.
- **Departamentos** (`correcciones_deptos_110k.csv`, 15 celdas en 11 departamentos de hasta USD 110k): se revisaron los 25 con mayor error y se corrigieron baños, áreas, parqueaderos, dormitorios y antigüedad según la ficha.

## Pendiente

`altas_sin_verificar.csv`: 34 casas que solo entrenan y no aparecen en ninguna captura del raspador. Sus valores siguen una plantilla. Si son artificiales, hay que declararlo en el informe. Quitarlas casi no cambia el error (17,33 % frente a 17,35 %).
