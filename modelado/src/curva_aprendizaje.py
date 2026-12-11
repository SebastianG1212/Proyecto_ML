"""Curva de aprendizaje y MAPE de entrenamiento vs validación (mismos 5 folds).
Uso: python modelado/src/curva_aprendizaje.py [csv] [salida.csv]"""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Calcula la curva de aprendizaje del ensamble con fracciones del entrenamiento en los mismos 5 folds, con MAPE de entrenamiento y de validación"
import sys; from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from comparar_areas_revisadas import cargar_entrenamiento
from evaluar_calibracion_mape import predecir
from evaluar_variantes import armar
from protocolo import SEED, metricas
CSV=sys.argv[1] if len(sys.argv)>1 else str(Path(__file__).resolve().parents[2]/'data/training/viviendas_norte_quito_v20261207b_paso3_casas_deptos_corregidos.csv')
comunes=cargar_entrenamiento('completado_paso1_corregido'); n=len(comunes)
datos=armar(CSV, comunes); y=datos.price_usd.to_numpy()
folds=list(GroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(comunes,groups=comunes.cv_group))
extras=np.arange(n,len(datos))
def job(a):
    frac,k,rep=a; tr,va=folds[k]; tr=np.r_[tr,extras]
    rng=np.random.default_rng(rep*100+k)
    sub=np.sort(rng.choice(tr,int(round(frac*len(tr))),replace=False)) if frac<1 else tr
    with threadpool_limits(1):
        pv=predecir(datos,sub,va)
        ins=rng.choice(sub,min(250,len(sub)),replace=False)
        pt=predecir(datos,sub,ins)
    return frac,k,rep,metricas(y[va],pv)['MAPE'],metricas(y[ins],pt)['MAPE']
jobs=[(f,k,r) for f in [0.2,0.35,0.5,0.7,0.85,1.0] for k in range(5) for r in (range(2) if f<1 else [0])]
with ProcessPoolExecutor(4) as p: res=list(p.map(job,jobs))
df=pd.DataFrame(res,columns=['frac','fold','rep','val','train'])
df['n_train']=(df.frac*len(datos)*0.8).round()
g=df.groupby('frac')[['n_train','train','val']].mean().round(2); print(g.to_string())
df.to_csv(sys.argv[2] if len(sys.argv)>2 else 'curva_aprendizaje.csv',index=False)
