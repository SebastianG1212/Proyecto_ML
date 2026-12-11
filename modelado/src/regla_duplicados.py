"""Regla de duplicados entre portales.

Dos filas se consideran la misma vivienda si tienen el mismo tipo y dormitorios, precio a ±1 %,
área principal a ±4 % y pines a ≤250 m, y están en distinto cv_group.
Entre entrenamiento y prueba se quita la copia de entrenamiento. Entre dos de entrenamiento se
conserva una (la de Plusvalía si existe; si no, la de menor property_id).
Uso: python modelado/src/regla_duplicados.py CSV [salida.csv]
"""
import pandas as pd, numpy as np, sys
from sklearn.metrics.pairwise import euclidean_distances
d=pd.read_csv(sys.argv[1])
G=d[['latitude','longitude']].to_numpy()*111000; D=euclidean_distances(G)
la=np.log(d.area_principal_m2.to_numpy()); P=d.price_usd.to_numpy()
same=lambda c: d[c].to_numpy()[:,None]==d[c].to_numpy()[None]
M=same('property_type')&same('bedrooms')&(np.abs(la[:,None]-la[None])<0.04)&(np.abs(np.log(P[:,None]/P[None]))<0.01)&(D<=250)&~same('cv_group')
i,j=np.where(np.triu(M,1)); quitar=[]; filas=[]
for a,b in zip(i,j):
    A,B=d.iloc[a],d.iloc[b]
    if A.split=='test' and B.split=='test': continue
    if A.split=='test': q=B
    elif B.split=='test': q=A
    else:
        q = B if A.source=='plusvalia' and B.source!='plusvalia' else A if B.source=='plusvalia' and A.source!='plusvalia' else (B if A.property_id<B.property_id else A)
    k = B if q is A else A
    quitar.append(q.property_id)
    filas.append(dict(quitar=q.property_id,url_quitar=q.canonical_url,conservar=k.property_id,split_conservar=k.split,url_conservar=k.canonical_url,precio=q.price_usd,area=q.area_principal_m2,dist_m=int(D[a,b])))
r=pd.DataFrame(filas).drop_duplicates('quitar'); print(r[['quitar','conservar','split_conservar','precio','area','dist_m']].to_string())
if len(sys.argv)>2: r.to_csv(sys.argv[2],index=False)
