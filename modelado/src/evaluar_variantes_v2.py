"""Uso (desde la raíz): python modelado/src/evaluar_variantes_v2.py ruta.csv [--semilla N] [--semillas K] [--excluir id1,id2] [--params hojas,min_hijos,lr,n,lambda]
Evalúa variantes con los mismos 5 folds; opciones: --semillas N (promedio geométrico de N semillas de LightGBM), --excluir ids."""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Agrega a evaluar_variantes opciones para promediar semillas de LightGBM, excluir viviendas y cambiar hiperparámetros"
import sys, argparse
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
from protocolo import SEED, metricas
def job(a):
    datos,tr,va,semilla,params=a
    m=lgbm(*params,obj='l1'); m.set_params(regressor__gbm__random_state=semilla)
    with threadpool_limits(1): return va, semilla, predecir(datos,tr,va,modelo=m)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('csv'); ap.add_argument('--semilla',type=int,default=SEED)
    ap.add_argument('--semillas',type=int,default=1); ap.add_argument('--excluir',default='')
    ap.add_argument('--params',default='23,10,0.03,1500,0.0'); ap.add_argument('--out',default='')
    o=ap.parse_args()
    p=[float(x) for x in o.params.split(',')]; params=(int(p[0]),int(p[1]),p[2],int(p[3]),p[4])
    comunes=cargar_entrenamiento('completado_paso1_corregido'); n=len(comunes)
    folds=list(GroupKFold(n_splits=5,shuffle=True,random_state=o.semilla).split(comunes,groups=comunes.cv_group))
    datos=armar(o.csv,comunes); y=datos.price_usd.to_numpy()[:n]; extras=np.arange(n,len(datos))
    excl=np.isin(datos.index[:n].to_numpy(),[e for e in o.excluir.split(',') if e])
    exid=np.where(excl)[0]
    jobs=[(datos,np.setdiff1d(np.r_[tr,extras],exid),va,s,params) for tr,va in folds for s in range(o.semillas)]
    logp=np.zeros(n)
    with ProcessPoolExecutor(4) as pool:
        for va,s,pr in pool.map(job,jobs): logp[va]+=np.log(pr)/o.semillas
    pred=np.exp(logp)
    mf=[metricas(y[va][~excl[va]],pred[va][~excl[va]])['MAPE'] for _,va in folds]
    print(o.csv.split('/')[-1], 'semilla',o.semilla,'semillasLGBM',o.semillas,'params',params,'excl',excl.sum(),'folds',np.round(mf,3),'MAPE',round(np.mean(mf),3),flush=True)
    if o.out:
        pd.DataFrame({'pred':pred,'price_usd':y,'excl':excl},index=datos.index[:n]).to_csv(o.out)
if __name__=='__main__': main()
