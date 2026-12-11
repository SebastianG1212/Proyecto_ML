"""Uso: python modelado/src/barrido_overfitting.py CSV configs.json [--semilla N] [--excluir data/training/correcciones_auditoria_2026-12-10/excluidas_ids.txt]
Barrido anti-overfitting con los mismos 5 folds. Config JSON: {"gbm":{...params LightGBM...}, "nan":[cols imputadas -> NaN], "blank":[cols sin información]}"""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Haz un barrido anti-sobreajuste del ensamble en los mismos 5 folds: restricciones de árboles, tasa de aprendizaje, submuestreo, L1/L2, función de pérdida, selección de variables y datos sintéticos, leyendo las configuraciones desde un JSON"
import sys, json, argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from comparar_areas_revisadas import cargar_entrenamiento
from evaluar_calibracion_mape import predecir
from evaluar_variantes import armar
from persona2_diagnostico_ajuste import lgbm
from protocolo import SEED, metricas, ROOT
from variables_texto_extra import predecir2
from sinteticos_en_fold import sinteticos
FEATS=pd.read_csv(ROOT/'data/training/correcciones_auditoria_2026-12-10/variables_texto_extra.csv',index_col=0)
ORIG=pd.read_csv(ROOT/'data/training/2026-12-07-pame/viviendas_norte_quito_v20261207b.csv').set_index('property_id')
def job(a):
    datos,tr,va,cfg=a
    if cfg.get('sint'):
        S=sinteticos(datos,tr,cfg['sint'],int(va[0]))
        S=S[datos.columns]; base=len(datos); datos=pd.concat([datos,S]); tr=np.r_[tr,np.arange(base,len(datos))]
    m=lgbm(23,10,0.03,1500,0.0,obj='l1')
    if cfg.get('gbm'): m.set_params(**{f'regressor__gbm__{k}':v for k,v in cfg['gbm'].items()})
    with threadpool_limits(1):
        if cfg.get('extra'): return va, predecir2(datos,tr,va,cfg['extra'],modelo=m)
        return va, predecir(datos,tr,va,modelo=m)
def run(csv,cfg,semilla=SEED,excluir=(),train_too=True):
    comunes=cargar_entrenamiento('completado_paso1_corregido'); n=len(comunes)
    folds=list(GroupKFold(n_splits=5,shuffle=True,random_state=semilla).split(comunes,groups=comunes.cv_group))
    datos=armar(csv,comunes).copy(); y=datos.price_usd.to_numpy()[:n]; extras=np.arange(n,len(datos))
    O=ORIG.reindex(datos.index)
    if cfg.get('extra'): datos=datos.join(FEATS[cfg['extra']])
    for c in cfg.get('nan',[]): datos.loc[O[c].isna() & O.index.isin(ORIG.index), c]=np.nan
    for c in cfg.get('blank',[]): datos[c]=np.nan
    excl=np.isin(datos.index[:n].to_numpy(),list(excluir)); exid=np.where(np.r_[excl,np.zeros(len(extras),bool)])[0]
    jobs=[(datos,np.setdiff1d(np.r_[tr,extras],exid),va,cfg) for tr,va in folds]
    pred=np.zeros(n)
    with ProcessPoolExecutor(4) as pool:
        for va,pr in pool.map(job,jobs): pred[va]=pr
    mf=[metricas(y[va][~excl[va]],pred[va][~excl[va]])['MAPE'] for _,va in folds]
    return np.mean(mf), mf, pred, y, excl
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('csv'); ap.add_argument('configs'); ap.add_argument('--semilla',type=int,default=SEED)
    ap.add_argument('--excluir',default=''); ap.add_argument('--log',default='barrido.csv')
    o=ap.parse_args()
    excl=[l.strip() for l in open(o.excluir)] if o.excluir else []
    cfgs=json.load(open(o.configs))
    for name,cfg in cfgs.items():
        m,mf,_,_,_=run(o.csv,cfg,o.semilla,excl)
        print(f'{name:28s} {m:.3f}  folds {np.round(mf,2)}',flush=True)
        with open(o.log,'a') as f: f.write(f'{name},{o.semilla},{m:.3f},"{json.dumps(cfg)}"\n')
