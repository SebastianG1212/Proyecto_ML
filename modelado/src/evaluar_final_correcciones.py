"""Modelo final de la rama `correcciones`: ensamble actual (predecir) mezclado 80/20 en escala log con un LightGBM simple
(misma configuración, sin texto ni comparables). Excluye las viviendas de excluidas_ids.txt de entrenamiento y validación.
Uso (desde la raíz): python modelado/src/evaluar_final_correcciones.py [--csv ...] [--semilla N] [--peso 0.2] [--out oof.csv]"""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Calcula el MAPE del modelo final (ensamble mezclado 80/20 con un LightGBM simple) en los 5 folds estándar, excluyendo las viviendas de excluidas_ids.txt y reportando casas y departamentos"
import sys, argparse, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from comparar_areas_revisadas import cargar_entrenamiento
from evaluar_calibracion_mape import predecir
from evaluar_variantes import armar
from persona2_diagnostico_ajuste import lgbm
from protocolo import ROOT, SEED, metricas, X_y
DIR = ROOT / 'data/training/correcciones_auditoria_2026-12-10'

def job(a):
    datos, X, y, tr, va = a
    with threadpool_limits(1):
        ens = predecir(datos, tr, va)
        solo = lgbm(23, 10, 0.03, 1500, 0.0, obj='l1').fit(X.iloc[tr], y[tr]).predict(X.iloc[va])
    return va, ens, solo

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=str(ROOT / 'data/training/viviendas_norte_quito_v20261207b_paso4_auditoria_texto.csv'))
    ap.add_argument('--excluir', default=str(DIR / 'excluidas_ids.txt'))
    ap.add_argument('--semilla', type=int, default=SEED); ap.add_argument('--peso', type=float, default=0.2)
    ap.add_argument('--out', default='')
    ap.add_argument('--db_textos', default='', help='copia de quito.sqlite3 con los textos de anuncios nuevos (integrar_nuevos_anuncios.py)')
    o = ap.parse_args()
    if o.db_textos:
        import persona3_texto
        persona3_texto.CAPTURAS_HIST = Path(o.db_textos).resolve()
    ids = [l.strip() for l in open(o.excluir) if l.strip()] if o.excluir else []
    comunes = cargar_entrenamiento('completado_paso1_corregido'); n = len(comunes)
    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=o.semilla).split(comunes, groups=comunes.cv_group))
    datos = armar(o.csv, comunes); y = datos.price_usd.to_numpy(); X, _ = X_y(datos)
    extras = np.arange(n, len(datos)); excl = np.isin(datos.index.to_numpy(), ids)
    jobs = [(datos, X, y, np.setdiff1d(np.r_[tr, extras], np.where(excl)[0]), va) for tr, va in folds]
    ens = np.zeros(n); solo = np.zeros(n)
    with ProcessPoolExecutor(4) as pool:
        for va, e, s in pool.map(job, jobs): ens[va] = e; solo[va] = s
    final = np.exp((1 - o.peso) * np.log(ens) + o.peso * np.log(solo))
    ok = ~excl[:n]; yy = y[:n]
    for nombre, p in (('ensamble', ens), ('lgbm_solo', solo), (f'final ({1-o.peso:.0%}/{o.peso:.0%})', final)):
        mf = [metricas(yy[va][ok[va]], p[va][ok[va]])['MAPE'] for _, va in folds]
        tipo = datos.property_type.to_numpy()[:n]
        seg = {t: round(metricas(yy[ok & (tipo == t)], p[ok & (tipo == t)])['MAPE'], 3) for t in ('casa', 'departamento')}
        print(f'{nombre:20s} semilla {o.semilla}  folds {np.round(mf, 3)}  MAPE {np.mean(mf):.3f}  casas {seg["casa"]}  deptos {seg["departamento"]}  (n real validado {ok.sum()})', flush=True)
    if o.out:
        pd.DataFrame({'ensamble': ens, 'lgbm_solo': solo, 'final': final, 'price_usd': yy, 'excluida': ~ok}, index=datos.index[:n]).to_csv(o.out)

if __name__ == '__main__':
    main()
