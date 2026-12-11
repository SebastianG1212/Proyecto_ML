"""Integra los anuncios nuevos (captura 2026-12-10) SOLO como filas de entrenamiento (nunca validación ni prueba).
Uso (desde la raíz):
  python modelado/src/integrar_nuevos_anuncios.py data/training/viviendas_norte_quito_v20261207b_paso5_relleno_texto.csv \
    data/imports/2026-12-10-nuevos/nuevos_anuncios_2026-12-10.csv data/training/viviendas_norte_quito_v20261207b_paso6_nuevos_anuncios.csv \
    data/training/correcciones_auditoria_2026-12-10/registro_nuevos_anuncios.csv /tmp/quito_textos_nuevos.sqlite3
La copia de quito.sqlite3 con los textos nuevos (no se versiona) se pasa a evaluar_final_correcciones.py con --db_textos."""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Integra los anuncios nuevos capturados solo como filas de entrenamiento: mapea al esquema del dataset sin imputar, deduplica contra entrenamiento, prueba y tandas previas, completa áreas desde el texto y recalcula distancias"
import sys, os, re, json, hashlib, shutil, sqlite3
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from persona1_validacion import VOCAB, _norm, CAPTURAS_HIST, area_desde_texto
TERRENO=re.compile(r'(?:terreno|lote)[^0-9]{0,20}(\d{2,4}(?:[.,]\d{1,2})?)\s*(?:m2|m²|mts2?|mt2|metros)')
CON_TEXTO = os.environ.get('AREA_TEXTO','1')=='1'
from persona1_incorporar_geo import distancias
base_p, nuevos_p, out_p, reg_p, db_p = sys.argv[1:6]
b=pd.read_csv(base_p); n=pd.read_csv(nuevos_p)
parroquia=b.groupby('sector_normalized').parish.agg(lambda s:s.mode().iloc[0])
centro=b[b.geo_basis.eq('pin_urbano')].groupby('sector_normalized')[['latitude','longitude']].median()
filas=[]
for r in n.itertuples(index=False):
    texto=_norm(f'{r.titulo} . {r.descripcion}')
    tipo=r.tipo
    land=r.area_terreno_m2
    regla_land=''
    if tipo=='casa' and pd.isna(land) and r.fuente=='plusvalia' and pd.notna(r.area_total_m2):
        land=r.area_total_m2; regla_land='terreno = superficie total de Plusvalía (misma regla que las casas del 10/12)'
    if tipo=='departamento' and pd.isna(land): land=0.0
    if pd.notna(r.latitud): lat,lon,basis=r.latitud,r.longitud,'pin_urbano'
    else: lat,lon=centro.loc[r.sector]; basis='centroide_sector_nuevo'
    constr=r.area_construida_m2
    total=r.area_total_m2
    origen_txt=''
    if CON_TEXTO and pd.isna(constr):
        c_txt=area_desde_texto(texto)
        if pd.notna(c_txt) and not (pd.notna(total) and c_txt>1.5*total): constr=c_txt; origen_txt='construida_texto'
    if CON_TEXTO and tipo=='casa' and pd.isna(land):
        m=[float(v.replace(',','.')) for v in TERRENO.findall(texto)]
        m=[v for v in m if 40<=v<=5000]
        if len(set(m))==1: land=m[0]; regla_land='terreno leído del texto'
    fila=dict(property_id=hashlib.md5(r.url.encode()).hexdigest(),canonical_url=r.url,source=r.fuente,source_listing_id=str(r.id_fuente),
        capture_date=str(r.fecha_captura)[:10],capture_at=r.fecha_captura,snapshot_id=np.nan,price_currency='USD',price_usd=float(r.precio_usd),
        geo_band='norte',geo_basis=basis,quality_flags='["nuevo_2026-12-10"]',property_type=tipo,sector_normalized=r.sector,parish=parroquia.get(r.sector,np.nan),
        construction_m2=constr,land_m2=land,total_m2=total,usable_area_m2=r.area_util_m2,terrace_area_m2=np.nan,patio_area_m2=np.nan,
        bedrooms=r.dormitorios,full_bathrooms=r.banos_completos,half_bathrooms=r.medios_banos,parking_spaces=r.parqueaderos,age_years=r.antiguedad_anios,
        property_condition=np.nan,unit_floor=np.nan,floors=np.nan,hoa_monthly_usd=r.alicuota_usd,
        **{c:np.nan for c in ['elevator','gated','security_24h','terrace','balcony','patio','storage','pool','gym']},
        latitude=lat,longitude=lon,**distancias(lat,lon),split_group=None,split='train',texto_disponible=float(len(texto)>20),
        **{c:float(bool(re.search(p,texto))) if len(texto)>20 else np.nan for c,p in VOCAB.items()},
        _regla_land=regla_land,_origen_txt=origen_txt,_titulo=r.titulo,_desc=r.descripcion)
    filas.append(fila)
x=pd.DataFrame(filas)
for col in ['construction_m2','total_m2']: x.loc[(x[col]<30)&(x.bedrooms>=2),col]=np.nan
x['area_principal_m2']=x.construction_m2.fillna(x.total_m2)
x['area_principal_origen']=np.where(x._origen_txt.eq('construida_texto'),'construida_texto',np.where(x.construction_m2.notna(),'construida','total_portal'))
x=x[x.area_principal_m2.notna() & x.bedrooms.notna()]
# --- duplicados contra la base (train y prueba) y entre nuevas: mismo tipo y dormitorios, precio ±1 %, área ±4 %
def dup_mask(a, B):
    return ((B.property_type==a.property_type)&(B.bedrooms==a.bedrooms)&((np.log(B.price_usd/a.price_usd)).abs()<0.01)&
            ((np.log(B.area_principal_m2/a.area_principal_m2)).abs()<0.04))
motivo=[]
for _,a in x.iterrows():
    m=dup_mask(a,b)
    if b.canonical_url.eq(a.canonical_url).any(): motivo.append('misma URL en la base')
    elif m.any(): motivo.append('duplicado de '+('prueba ' if b.loc[m,'split'].eq('test').any() else 'train ')+b.loc[m,'property_id'].iloc[0])
    else: motivo.append('')
x['_motivo']=motivo
keep=[]
for i,(_,a) in enumerate(x.iterrows()):
    if a._motivo: keep.append(False); continue
    prev=x.iloc[[j for j in range(i) if keep[j]]]
    if len(prev) and dup_mask(a,prev).any(): x.iloc[i,x.columns.get_loc('_motivo')]='duplicado interno'; keep.append(False)
    else: keep.append(True)
x['_incluida']=keep
x[['property_id','canonical_url','source','property_type','price_usd','area_principal_m2','sector_normalized','geo_basis','_regla_land','_motivo','_incluida']].rename(columns=lambda c:c.lstrip('_')).to_csv(reg_p,index=False)
y=x[x._incluida].copy(); y['split_group']=y.property_id; y['cv_group']=y.property_id; y['dataset_version']='v20261207b'
out=pd.concat([b,y[b.columns]],ignore_index=True)
assert out.property_id.is_unique and (out.split=='test').sum()==(b.split=='test').sum()
out.to_csv(out_p,index=False)
# --- textos para el TF-IDF del modelo: copia de quito.sqlite3 con las fichas nuevas
import os; shutil.copy(os.environ.get('SRC_DB', str(CAPTURAS_HIST)), db_p); c=sqlite3.connect(db_p)
for _,a in y.iterrows():
    lid='nuevo_'+a.property_id
    c.execute('insert or ignore into listings(listing_id,source,source_listing_id,canonical_url) values (?,?,?,?)',(lid,a.source,a.source_listing_id,a.canonical_url))
    lid=c.execute('select listing_id from listings where source=? and canonical_url=?',(a.source,a.canonical_url)).fetchone()[0]
    c.execute('insert into listing_snapshots(internal_id,listing_id,run_id,scraped_at_utc,payload) values (?,?,?,?,?)',('nuevo_'+a.property_id,lid,'2026-12-10-nuevos','9999-'+str(a.capture_at),json.dumps({'title':a._titulo,'description':a._desc})))
c.commit()
print('nuevas leídas',len(n),'| con área y dormitorios',len(x),'| incluidas',len(y),'| casas',int((y.property_type=='casa').sum()),'| deptos',int((y.property_type=='departamento').sum()))
print('área construida del texto:',int(x._origen_txt.eq('construida_texto').sum()),'| terreno del texto:',int(x._regla_land.eq('terreno leído del texto').sum()))
