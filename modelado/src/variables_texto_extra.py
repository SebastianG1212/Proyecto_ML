"""Uso: python modelado/src/variables_texto_extra.py CSV salida.csv
Variables del texto (reglas fijas, sin mirar el precio) y predecir2 con extra_num."""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Extrae del texto con reglas fijas, sin mirar el precio, estado, acabados, vista, piso alto, amenidades, remodelado, parqueadero cubierto, negociable, urgente y largo del texto"
import sys, re, json, sqlite3
from contextlib import closing
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from calidad_texto import extraer, COLS_CALIDAD
from persona1_validacion import CAPTURAS_HIST, CAPTURAS_REM, _norm
from persona3_texto import unir_campos, preparar_anuncios
from persona3_comparables import predecir_comparables_ajustados
from persona2_diagnostico_ajuste import lgbm
from modelo_persona2 import preparacion_v2
from protocolo import X_y
NUEVAS=['txt_parq_cubierto','txt_negociable','txt_urgente','txt_n_unidades','txt_log_largo','txt_suite_indep','txt_esquina_vista']
def texto_crudo(df):
    with closing(sqlite3.connect(CAPTURAS_HIST.as_uri()+"?mode=ro",uri=True)) as c:
        h={u:unir_campos(json.loads(p),("title","description")) for u,p in c.execute("SELECT l.canonical_url, s.payload FROM listing_snapshots s JOIN listings l USING (listing_id) ORDER BY s.scraped_at_utc")}
    with closing(sqlite3.connect(CAPTURAS_REM.as_uri()+"?mode=ro",uri=True)) as c:
        r={i:unir_campos(json.loads(p)["facts"],("title_tokens","description_tokens")) for i,p in c.execute("SELECT internal_id, payload FROM listing_snapshots")}
    return pd.Series([_norm(h.get(u,"")+" . "+r.get(s,"")) for u,s in zip(df.canonical_url,df.snapshot_id)],index=df.index)
def tabla(df):
    t=texto_crudo(df); e=extraer(t,df.property_condition)
    hay=t.str.len()>20
    f=e[COLS_CALIDAD+['txtnum_piso']].copy()
    def flag(p): return np.where(hay, t.str.contains(p,regex=True).astype(float), np.nan)
    f['txt_parq_cubierto']=flag(r"parqueaderos? cubiertos?|estacionamientos? cubiertos?|garaje cubierto|parqueo cubierto")
    f['txt_negociable']=flag(r"negociable|se escucha ofertas|escucho ofertas|conversable")
    f['txt_urgente']=flag(r"urgente|remate|por viaje|precio de oportunidad|rebajad|bajo de precio|ganga")
    n=t.str.extract(r"(?:edificio|conjunto|condominio) (?:de )?(\d{1,3}) (?:departamentos|casas|unidades|viviendas)")[0].astype(float)
    f['txt_n_unidades']=n.where(n<=400)
    f['txt_log_largo']=np.log1p(t.str.len())
    f['txt_suite_indep']=flag(r"suite independiente|departamento independiente|minidepartamento|rentable|para renta")
    f['txt_esquina_vista']=flag(r"vista a la ciudad|vista al volcan|vista al parque|vista panoramica")
    return f
def predecir2(datos, ajuste, consulta, extra, modelo=None):
    anuncios=pd.concat([datos.iloc[ajuste],datos.iloc[consulta]],ignore_index=True)
    X,y=X_y(anuncios)
    for c in extra: X[c]=anuncios[c].to_numpy()
    limpio,texto=preparar_anuncios(anuncios,X)
    tr=np.arange(len(ajuste)); va=np.arange(len(ajuste),len(anuncios))
    if modelo is None: modelo=lgbm(23,10,0.03,1500,0.0,obj="l1")
    modelo.regressor.set_params(prep=preparacion_v2(extra_num=list(extra)))
    _,pred=predecir_comparables_ajustados(modelo,X,limpio,y[tr],texto,tr,va)
    return pred
if __name__=='__main__':
    d=pd.read_csv(sys.argv[1]).set_index('property_id')
    f=tabla(d); f.to_csv(sys.argv[2]); print(f.describe().T[['count','mean']])
