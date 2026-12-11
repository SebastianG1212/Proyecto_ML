"""Usado por barrido_overfitting.py (config {"sint": fracción}).
Data artificial SOLO dentro del entrenamiento de cada fold: interpolación entre una vivienda real y uno de sus 5 vecinos
reales más parecidos del mismo tipo (ubicación, log-área, dormitorios). Nunca entra a validación ni a prueba."""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Genera datos artificiales solo dentro del entrenamiento de cada fold, interpolando entre una vivienda real y uno de sus 5 vecinos más parecidos del mismo tipo; nunca en validación ni prueba"
import numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
INTERP=['construction_m2','total_m2','land_m2','usable_area_m2','terrace_area_m2','patio_area_m2','area_principal_m2','age_years','hoa_monthly_usd',
        'latitude','longitude','dist_intercambiador_la_y_km','dist_bicentenario_km','dist_borde_norte_carolina_km','dist_metro_labrador_km','dist_metro_inaquito_km','dist_metro_jipijapa_km','dist_north_la_y_km']
def sinteticos(datos, tr, frac, seed):
    rng=np.random.default_rng(seed); D=datos.iloc[tr]; out=[]
    k=int(round(frac*len(tr)))
    for t,g in D.groupby('property_type'):
        F=np.c_[g.latitude*111, g.longitude*111, np.log(g.area_principal_m2)/0.2, g.bedrooms/1.0]
        nn=NearestNeighbors(n_neighbors=min(6,len(g))).fit(F); _,ind=nn.kneighbors(F)
        m=int(round(k*len(g)/len(D)))
        a=rng.integers(0,len(g),m); b=ind[a,rng.integers(1,ind.shape[1],m)]; lam=rng.uniform(0,1,m)
        A=g.iloc[a].reset_index(drop=True); B=g.iloc[b].reset_index(drop=True)
        S=A.copy(); near=lam>=0.5
        S.loc[near]=B.loc[near].values  # categóricas/texto del padre más cercano
        L=lam[:,None]
        for c in INTERP:
            va,vb=A[c].to_numpy(float),B[c].to_numpy(float)
            S[c]=np.where(np.isnan(va)|np.isnan(vb), S[c], (1-lam)*va+lam*vb)
        S['price_usd']=np.exp((1-lam)*np.log(A.price_usd)+lam*np.log(B.price_usd))
        S['property_id']=[f'sintetico_{seed}_{t}_{i}' for i in range(m)]
        out.append(S)
    S=pd.concat(out,ignore_index=True).set_index('property_id'); S['es_sintetico']=True
    return S
