"""Evalúa variantes del CSV base con los mismos 5 folds (GroupKFold, SEED) que evaluar_campos_escasos.py.
Uso (desde la raíz): python modelado/src/evaluar_variantes.py nombre=ruta.csv [...] [--semilla N] [--sin-altas]
Siempre incluye la base. Valida solo sobre las 1.032 viviendas comunes; las altas solo entrenan."""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Evalúa varias versiones del CSV con los mismos 5 folds agrupados y valida solo sobre las viviendas comunes, para que las cifras sean comparables"
import sys, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from comparar_areas_revisadas import cargar_entrenamiento
from evaluar_calibracion_mape import predecir
from protocolo import ROOT, SEED, metricas

BASE = ROOT / 'data/training/viviendas_norte_quito_v20261207b_paso2_faltantes_restaurados.csv'

def armar(ruta, comunes, sin_altas=False):
    d = pd.read_csv(ruta).set_index('property_id')
    tr = d.loc[d.split.eq('train')]
    altas = tr.loc[~tr.index.isin(comunes.index)]
    if sin_altas: altas = altas.iloc[:0]
    return pd.concat([tr.loc[comunes.index], altas])

def fold(datos, tr, va):
    with threadpool_limits(limits=1):
        return va, predecir(datos, tr, va)

def evaluar(datos, folds, n):
    pred = np.empty(n)
    extras = np.arange(n, len(datos))
    with ProcessPoolExecutor(max_workers=4) as pool:
        for va, p in pool.map(fold, [datos]*5, [np.r_[tr, extras] for tr, va in folds], [va for tr, va in folds]):
            pred[va] = p
    return pred

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('variantes', nargs='*'); ap.add_argument('--sin-altas', action='store_true')
    ap.add_argument('--out', default='oof_variantes.csv'); ap.add_argument('--semilla', type=int, default=SEED)
    o = ap.parse_args()
    comunes = cargar_entrenamiento('completado_paso1_corregido')
    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=o.semilla).split(comunes, groups=comunes.cv_group))
    n = len(comunes)
    corridas = [('Base', BASE, False)] + [(v.split('=')[0], Path(v.split('=')[1]), False) for v in o.variantes]
    if o.sin_altas: corridas.append(('Base sin altas', BASE, True))
    oof = pd.DataFrame(index=comunes.index)
    filas = []
    for nombre, ruta, sa in corridas:
        datos = armar(ruta, comunes, sa)
        y = datos.price_usd.iloc[:n].to_numpy()
        p = evaluar(datos, folds, n)
        oof[nombre] = p
        seg = (datos.property_type.iloc[:n].eq('casa') & (datos.price_usd.iloc[:n] > 250000)).to_numpy()
        mf = [metricas(y[va], p[va])['MAPE'] for _, va in folds]
        filas.append({'variante': nombre, **{f'f{i+1}': round(m, 3) for i, m in enumerate(mf)},
                      'MAPE_5folds': round(np.mean(mf), 3), 'n_casas250': seg.sum(),
                      'MAPE_casas250': round(metricas(y[seg], p[seg])['MAPE'], 2)})
        print(filas[-1], flush=True)
    oof['price_usd'] = armar(BASE, comunes).price_usd.iloc[:n]
    oof['fold'] = 0
    for i, (_, va) in enumerate(folds, 1): oof.iloc[va, oof.columns.get_loc('fold')] = i
    oof.to_csv(o.out)
    print(pd.DataFrame(filas).to_string(index=False))

if __name__ == '__main__':
    main()
