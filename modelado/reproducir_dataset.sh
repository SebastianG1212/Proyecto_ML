#!/usr/bin/env bash
# Reconstruye el dataset final (paso 9) a partir del paso 5 y de las tres tandas de anuncios nuevos,
# y deja la copia de textos que usan los modelos en modelado/resultados/privado/ (no se versiona).
# Uso, desde la raíz del repositorio:  bash modelado/reproducir_dataset.sh
set -euo pipefail
PY=${PYTHON:-python}
T=$(mktemp -d)
P=modelado/resultados/privado
mkdir -p "$P"
I=data/imports

$PY modelado/src/integrar_nuevos_anuncios.py data/training/viviendas_norte_quito_v20261207b_paso5_relleno_texto.csv \
    $I/2026-12-10-nuevos/nuevos_anuncios_2026-12-10.csv "$T/p6.csv" "$T/r.csv" "$T/t6.sqlite3"
SRC_DB="$T/t6.sqlite3" $PY modelado/src/integrar_nuevos_anuncios.py "$T/p6.csv" \
    $I/2026-12-10-nuevos/nuevos_anuncios_2026-12-10b.csv "$T/p7.csv" "$T/r.csv" "$T/t7.sqlite3"
SRC_DB="$T/t7.sqlite3" $PY modelado/src/integrar_nuevos_anuncios.py "$T/p7.csv" \
    $I/2026-12-10-nuevos/revisar_casas_sectores_norte.csv "$T/p8.csv" "$T/r.csv" "$T/t8.sqlite3"
SRC_DB="$T/t8.sqlite3" $PY modelado/src/integrar_nuevos_anuncios.py "$T/p8.csv" \
    $I/2026-12-11-nuevos/nuevos_anuncios_2026-12-11.csv "$T/q9.csv" "$T/r.csv" "$T/t9.sqlite3"
SRC_DB="$T/t9.sqlite3" $PY modelado/src/integrar_nuevos_anuncios.py "$T/q9.csv" \
    $I/2026-12-11-nuevos/revisar_casas_sectores_norte.csv "$T/p9.csv" "$T/r.csv" "$P/textos_paso9.sqlite3"

if cmp -s <(sort "$T/p9.csv") <(sort data/training/viviendas_norte_quito_v20261207b_paso9_tanda3.csv); then
  echo "OK: el CSV reconstruido es idéntico a data/training/viviendas_norte_quito_v20261207b_paso9_tanda3.csv"
else
  echo "AVISO: el CSV reconstruido difiere del versionado; revisa versiones de paquetes" >&2
fi
rm -rf "$T"
