"""Diccionario de datos del dataset final (paso 9), con faltantes y ceros contados por separado.
Uso (desde la raíz): python modelado/src/diccionario_final.py"""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Genera el diccionario de datos del dataset final con unidades, definiciones, uso y conteo de faltantes y ceros por separado"
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from protocolo import ROOT, PREDICTORES

base = pd.read_csv(ROOT / 'modelado/resultados/diccionario_datos_v20261207.csv')
d = pd.read_csv(ROOT / 'data/training/viviendas_norte_quito_v20261207b_paso9_tanda3.csv')
filas = []
for _, r in base.iterrows():
    c = r.columna
    s = d[c]
    num = pd.api.types.is_numeric_dtype(s)
    filas.append({'columna': c, 'unidad': r.unidad if pd.notna(r.unidad) else '', 'definicion': r.definicion,
                  'tipo': r.tipo, 'uso': 'predictor' if c in PREDICTORES else r.uso,
                  'faltantes': int(s.isna().sum()), 'pct_faltante': round(100 * s.isna().mean(), 1),
                  'ceros': int((s == 0).sum()) if num else '',
                  'ejemplo': '' if c in ('canonical_url', 'snapshot_id', 'property_id', 'source_listing_id')
                             else str(s.dropna().iloc[0]) if s.notna().any() else ''})
out = pd.DataFrame(filas)
out.to_csv(ROOT / 'docs/diccionario_datos.csv', index=False)
print(out[['columna', 'unidad', 'uso', 'pct_faltante', 'ceros']].to_string())
