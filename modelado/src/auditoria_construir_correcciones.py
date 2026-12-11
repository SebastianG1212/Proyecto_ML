"""Uso (desde la raíz): python modelado/src/auditoria_construir_correcciones.py
Construye el registro de correcciones de la rama `correcciones` (10/12/2026).
Cada valor sale de la descripción capturada del anuncio (listing_snapshots en data/quito.sqlite3).
dato_en_anuncio guarda el fragmento literal donde aparece el valor."""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Revisa la descripción capturada de cada anuncio y arma un registro de correcciones de áreas, antigüedad, alícuota y dormitorios cuando el texto contradice el valor del CSV, guardando el fragmento literal como evidencia; solo filas de entrenamiento"
import sys, sqlite3, json, re, pandas as pd, numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
R=str(ROOT/'data/training')+'/'
def snaps():
    con=sqlite3.connect(ROOT/'data/quito.sqlite3')
    s=pd.read_sql('select l.canonical_url curl, s.scraped_at_utc, s.payload from listing_snapshots s join listings l using(listing_id)',con)
    P=pd.DataFrame([json.loads(p) for p in s.payload])
    return pd.concat([s.drop(columns='payload'),P.add_prefix('j_')],axis=1)
b=pd.read_csv(R+'viviendas_norte_quito_v20261207b_paso3_casas_deptos_corregidos.csv').set_index('property_id')
orig=pd.read_csv(R+'2026-12-07-pame/viviendas_norte_quito_v20261207b.csv').set_index('property_id').reindex(b.index)
s=snaps().sort_values('scraped_at_utc').drop_duplicates('curl',keep='last').set_index('curl')
def full(pid): return [i for i in b.index if i.startswith(pid)][0]
def texto(i):
    u=b.loc[i,'canonical_url']; x=s.loc[u]
    return (str(x.j_title)+' | '+str(x.j_description)).replace('\n',' '), str(x.scraped_at_utc)[:10]
def frag(t,pat):
    m=re.search(pat,t,re.I)
    assert m, pat
    return t[max(0,m.start()-40):m.end()+40].strip()
filas=[]
def add(pid,campo,nuevo,pat,motivo):
    i=full(pid); t,fecha=texto(i)
    old=b.loc[i,campo]
    filas.append(dict(property_id=i,canonical_url=b.loc[i,'canonical_url'],campo=campo,valor_anterior=old,valor_nuevo=nuevo,
        dato_en_anuncio=frag(t,pat),motivo=motivo,fuente_evidencia=f'captura {fecha} en data/quito.sqlite3 (listing_snapshots)'))
IMPUT='valor imputado (vacío en v20261207b) que contradice el anuncio'
def area_depto(pid,val,pat):
    i=full(pid)
    add(pid,'construction_m2',val,pat,'área construida/habitable publicada en el texto; '+('construction_m2 era imputado' if pd.isna(orig.loc[i,'construction_m2']) else 'difiere del CSV'))
    add(pid,'area_principal_m2',val,pat,'área principal = construida del texto (misma regla que construida_texto)')
    if b.loc[i,'area_principal_origen']!='construida_texto':
        add(pid,'area_principal_origen','construida_texto',pat,'origen del área principal')
# ---- áreas de departamentos (texto explícito)
for pid,val,pat in [('43638906',197,r'DEPARTAMENTO DE 197 METROS'),('4e7df279',177.38,r'177,38 m'),('5e951f68',300,r'PENTHOUSE DE 300 M2'),
    ('c864f23a',127,r'127 m² de área habita'),('327a59c3',134.57,r'134,57 m² de área interi'),('6e81d9b7',73,r'73 M2'),
    ('b4335e09',96,r'96 m² de área habita'),('47fed62f',219,r'219m2 área cubierta'),('f9142f01',157,r'Departamento de 157 m2'),
    ('17634569',150,r'150 metros'),('a3a49c99',74,r'con 74 m²'),('3b3a8197',111.14,r'Área del departamento: 111.14'),
    ('a7f19c44',112,r'112 m² de área cubier'),('49ebcf30',96.6,r'96,6 m2'),('755b44ab',165,r'es de 165 metros'),
    ('1782df9e',116,r'116M2'),('56d3d253',72,r'72m de construcci'),('7fd18dc4',154,r'154 metros de área interi'),
    ('9b3b8f23',105.76,r'105,76 m² internos'),('217f4225',104,r'104 M2'),('e62ca571',125.70,r'125, 70 mts de construcci'),
    ('cac5598f',136,r'136m2 área habita'),('4e3a0707',65.45,r'65.45m2'),('4b0690e1',81.45,r'81.45 M2')]:
    area_depto(pid,val,pat)
# ---- casas
area_depto('02570495',260,r'Area de construcción 260m2'); area_depto('be676120',166,r'166 m2 habitables')
area_depto('5c31f03a',487,r'487m de construcci'); add('5c31f03a','land_m2',620,r'620m área total del terreno','terreno publicado')
add('206e0c60','land_m2',2200,r'TERRENO DE 2200 METROS','terreno publicado')
add('82446a25','land_m2',620,r'TERRENO 620 METROS','terreno publicado')
area_depto('e83fbe73',350,r'una de 150 mts.*departamento de 100 mts'); add('e83fbe73','land_m2',300,r'300 mts de terreno','terreno publicado')
area_depto('4e7be538',474,r'COSTRUCCION 474 M2'); add('4e7be538','land_m2',345,r'TERRENO 345 M2','terreno publicado')
area_depto('2b95c91a',316,r'CONSTRUC. 316 M2')
add('5316d743','usable_area_m2',73,r'73 m² de área úti','área útil publicada')
add('f60c9c24','usable_area_m2',106,r'106 m2 Área útil','área útil publicada')
# ---- regla: origen construida_texto con construction_m2 imputado -> construction = área principal
for i in b.index[(b.area_principal_origen.eq('construida_texto')) & orig.construction_m2.isna() & b.split.eq('train')]:
    if i in [f['property_id'] for f in filas]: continue
    if abs(b.loc[i,'construction_m2']-b.loc[i,'area_principal_m2'])<0.01: continue
    t,fecha=texto(i) if b.loc[i,'canonical_url'] in s.index else ('',None)
    filas.append(dict(property_id=i,canonical_url=b.loc[i,'canonical_url'],campo='construction_m2',valor_anterior=b.loc[i,'construction_m2'],
        valor_nuevo=b.loc[i,'area_principal_m2'],dato_en_anuncio='área construida leída del texto en v20261207b (area_principal_origen=construida_texto)',
        motivo='construction_m2 imputado no coincidía con el área construida del texto ya usada como área principal',fuente_evidencia='regla sobre el CSV'))
# ---- antigüedad
for pid,v,pat in [('1490218c',20,r'antigüedad de 20 años'),('1a98b590',14,r'Antigüedad de 14 años'),('43638906',12,r'TIENE 12 AÑOS'),
    ('6e8c4646',18,r'Años: 18'),('9efca93d',17,r'Antigüedad de 17 años'),('aa12fa7c',24,r'Años: 24'),('b1901e95',33,r'Años: 33'),
    ('b4ca3985',31,r'antigüedad de 31 años'),('ba032f4a',20,r'Años: 20'),('df60f104',3,r'Años: 3'),('e62ca571',8,r'8 años de construido'),
    ('1065efeb',36,r'sus 36 años'),('4524d2e0',30,r'30 AÑOS ANTIGUEDAD'),('bde22e06',49,r'Edad 49 años')]:
    i=full(pid); add(pid,'age_years',v,pat,IMPUT if pd.isna(orig.loc[i,'age_years']) else 'difiere del anuncio')
# ---- alícuota
for pid,v,pat in [('19f94b42',65,r'Condominio 65 d'),('33ad906b',800,r'Condominio aprox. Usd 800'),('368b621b',30,r'alícuota 30'),
    ('4524d2e0',50,r'USD. 50 CONDOMINIO'),('4a5616e2',65,r'Alícuota de \$65'),('4bf3a856',330,r'CONDOMINIO USD 330'),('6208092b',40,r'alícuota de apenas \$40'),
    ('63344415',54,r'Alícuota de U\$ 54'),('668f612d',350,r'alícuota de de USD\$ 350'),('711764e5',35,r'alicuota 35'),('7fd18dc4',190,r'Alícuota 190'),
    ('8055138f',80,r'Alícuota de mantenimiento: \$80'),('863f0f0a',55,r'Alícuota de U\$ 55'),('9595fa17',87,r'Alícuota: 87'),('976b350d',10,r'Alícuota accesible de \$10'),
    ('a6a986b4',120,r'Condominio usd 120'),('ba032f4a',82,r'Alícuota: 82'),('bde22e06',30,r'Alícuota de mantenimiento: \$ 30'),('c18b7d2d',246,r'alícuota: 246'),
    ('dd1b8821',67,r'Condominio mensual \$67'),('e2a7be82',64,r'Alícuota accesible de \$64'),('e62ca571',199.48,r'alícuota de \$199,48'),
    ('e9051a9e',72,r'solo USD 72'),('e982c98d',104,r'Condominio mensual: \$104'),('f0c6f320',131,r'Condominio \$ 131'),('f60c9c24',55,r'\$55 alícuota')]:
    i=full(pid); add(pid,'hoa_monthly_usd',v,pat,IMPUT if pd.isna(orig.loc[i,'hoa_monthly_usd']) else 'difiere del anuncio')
# ---- dormitorios/baños
add('2b2de686','bedrooms',5,r'Planta alta 2 dormitorios','PB 2 dormitorios + PA 2 dormitorios + suite independiente con dormitorio')
add('2b2de686','full_bathrooms',3,r'1 baño completo Suite','PB 1 completo + PA 1 completo + baño completo de la suite')
c=pd.DataFrame(filas)
assert not c.duplicated(['property_id','campo']).any(), c[c.duplicated(['property_id','campo'],keep=False)]
assert b.loc[c.property_id,'split'].eq('train').all()
c.to_csv(R+'correcciones_auditoria_2026-12-10/correcciones_auditoria_texto.csv',index=False)
print(len(c),'celdas,',c.property_id.nunique(),'viviendas'); print(c.campo.value_counts())
