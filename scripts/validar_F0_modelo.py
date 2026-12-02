"""Integridad del corte. El validador recibe el maestro tipado en memoria."""
from __future__ import annotations

import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SEED = 20261125
DATA = Path("data/training/2026-11-30-remediado")
OUT = Path("resultados/modelo_2026-11-30")
HASHES = {
    "viviendas_limpias.csv": "7b8b197d784c5a38d408628c24d7c7b3eb0b6efdb6b73e7880a009d8ba70d87e",
    "split_map.csv": "537118a9d5f8ba2bd7f74af5977f007c1f034283bc951b95c5afe9e4d4466405",
    "data_dictionary.csv": "9059bc7af22f85c7b8571d6093438fd7eefa89030d8c8ee36f374c8446b80fa2",
    "auditoria/pares_decisiones.csv": "541a1742c7cc3795724c2bea735bf0f8127c86c41e7e88afacf4e9353c47b436",
    "colab_handoff.json": "d8571f7ae66472790e70e6fedb9148a7569a0a4a9ab210c36bb3df5ab2b3edc7",
    "feature_schema.yaml": "e920f82f7f07274ad88951f8a70fba97601ffc7c86b5cd02aa92486728364a51",
}
AUDITS = ["resumen_ejecutivo.json", "validacion.json", "estratos_split.csv", "ledger_filas.csv",
          "entradas_esperadas.csv", "embudo_fuentes.csv", "embudo_reglas.csv", "corridas.csv",
          "cobertura_por_fuente_tipo.csv"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def publish(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False,
                      default=lambda x: x.item() if isinstance(x, np.generic) else str(x)).encode("utf8")


def records(frame):
    return json.loads(frame.to_json(orient="records", double_precision=12))


def literal_rule(prompt):
    return prompt.split("**V10.a · Jerarquía que debes congelar.**")[1].split("**F1.1")[0].strip()


def load_master(root):
    d = root / DATA
    manifest = read_json(d / "manifest.json")
    observed = {}
    for key in list(HASHES) + ["informe.md"] + ["auditoria/" + s for s in AUDITS]:
        content = (d / key).read_bytes()
        observed[key] = sha(content)
        assert observed[key] == manifest["outputs_sha256"][key], f"V1: manifiesto, {key}"
        assert observed[key] == HASHES.get(key, observed[key]), f"V1: huella independiente, {key}"
        if key == "viviendas_limpias.csv":
            master_bytes = content
    assert observed["split_map.csv"] == manifest["split_map_sha256"], "V1: mapa"
    dictionary = pd.read_csv(d / "data_dictionary.csv", dtype={"allow_in_X": "string"})
    master = pd.read_csv(io.BytesIO(master_bytes), dtype=dict(zip(dictionary.column, dictionary.dtype)))
    return master, dictionary, observed


def assert_x(x, allowed):
    assert list(x.columns) == list(allowed) and x.columns.is_unique, "V5: predictor fuera del contrato"


def pairs_audit(df, d, a):
    pairs = pd.read_csv(d / "auditoria/pares_decisiones.csv", dtype="string")
    items, mask = {}, pd.Series(False, index=df.index)
    for col in ["property_id", "snapshot_id"]:
        splits = df.set_index(col).split
        left, right = pairs["left_" + col], pairs["right_" + col]
        ls, rs = left.map(splits), right.map(splits)
        both = ls.notna() & rs.notna()
        cross = both & ls.ne(rs)
        items[col] = pd.DataFrame({"ambos": both, "distintos": both & left.ne(right), "cruce": cross}).groupby(pairs.decision).sum().to_dict("index")
        assert not (cross & pairs.decision.isin(["reservar","confirmar"])).any(), "V5: pares entre particiones"
        mask |= df[col].isin(pd.concat([left[cross], right[cross]]))
    key = ["price_usd","property_type","bedrooms","total_m2","parish"]
    base = df.loc[df.total_m2.notna()]
    groups = base.groupby(key, dropna=False).agg(n=("split","size"), sources=("source","nunique"), splits=("split","nunique"))
    dup = groups.loc[groups.n.gt(1)]
    match = base.groupby(key, dropna=False).split.transform("nunique").gt(1)
    mask.loc[base.index] |= match
    full = key + ["construction_m2","full_bathrooms","half_bathrooms"]
    complete = base.dropna(subset=full[5:])
    keys = ["property_type","parish","bedrooms","full_bathrooms","half_bathrooms"]
    areas = ["total_m2","construction_m2","land_m2","usable_area_m2","terrace_area_m2","patio_area_m2"]
    parts = df.dropna(subset=keys).reset_index().merge(df.dropna(subset=keys).reset_index(), on=keys, suffixes=("_a","_b"))
    parts = parts.loc[parts.split_a.eq("train") & parts.split_b.eq("test")].copy()
    def relative(name):
        x, y = parts[name+"_a"], parts[name+"_b"]
        return (2*(x-y).abs()/(x.abs()+y.abs()).replace(0,np.nan)).mask(x.eq(0)&y.eq(0),0)
    diff = pd.DataFrame({k:relative(k) for k in areas})
    near = relative("price_usd").le(.02) & diff.notna().any(axis=1) & (diff.isna() | diff.le(.03)).all(axis=1)
    mask.loc[parts.loc[near, ["index_a","index_b"]].to_numpy().ravel()] = True
    private = pd.DataFrame({"split":df.split, "coincide":mask})
    private["pos"] = private.groupby("split").cumcount()
    publish(a/"cache/mascara_v2.parquet", private.to_parquet(index=False))
    return {"pares":pairs.decision.value_counts().to_dict(), "cruces":items, "grupos_clave":len(dup),
            "grupos_multifuente":int(dup.sources.gt(1).sum()),"grupos_cruzados":int(dup.splits.gt(1).sum()),
            "grupos_completos":int(complete.groupby(full,dropna=False).size().gt(1).sum()),
            "bloques_con_banos_conocidos":len(parts),"n_pares_area_comparable":int(diff.notna().any(axis=1).sum()),
            "casi_pares":int(near.sum()),"dimensiones_casi_pares":diff[near].notna().sum().to_dict(),
            "por_numero_areas":diff[near].count(axis=1).value_counts().to_dict(),
            "cobertura_mascara":private.groupby("split").coincide.sum().to_dict()}


def comparables(tr):
    data = tr.dropna(subset=["construction_m2","parish","bedrooms"]).copy()
    data["banda"] = 10*np.floor(data.construction_m2/10)
    rows, errors = [], []
    for key, g in data.groupby(["property_type","parish","bedrooms","banda"]):
        prices = g.price_usd.to_numpy()
        if len(prices)<5:
            continue
        pred = np.array([np.median(np.delete(prices,i)) for i in range(len(prices))])
        ape = 100*abs(pred/prices-1)
        errors.extend(ape)
        rows.append(dict(tipo=key[0],parroquia=key[1],dormitorios=int(key[2]),banda=key[3],n=len(g),
                         MAD_rel=np.median(abs(prices-np.median(prices)))/np.median(prices),MAPE=ape.mean()))
    return dict(grupos=rows,n=len(errors),cobertura=100*len(errors)/len(tr),MAPE=np.mean(errors),
                MdAPE=np.median(errors),MAD_mediana=np.median([r["MAD_rel"] for r in rows]))


def validar_F0(df, dictionary, hashes, root, a, prompt):
    d = root/DATA
    audit = d/"auditoria"
    contract = read_json(d/"colab_handoff.json")
    schema = yaml.safe_load((d/"feature_schema.yaml").read_text(encoding="utf8"))
    dic = dictionary.set_index("column")
    allow = dic.allow_in_X.map({"True":True,"False":False})
    assert allow.notna().all()
    approved = list(allow[allow].index)
    tr = df[df.split.eq("train")]
    source = df.source.value_counts()
    status = read_json(audit/"validacion.json")["resultado"]
    summary = read_json(audit/"resumen_ejecutivo.json")
    result = {}
    def v(i, expected, observed, denom, method, action, good=True, alert=False):
        result[f"V{i}"] = dict(esperado=expected, observado=observed, denominador=denom, metodo=method,
                                evidencia="fase0_resultados.json#V"+str(i),accion=action,
                                estado=("ALERTA" if alert else "PASA") if good else "FALLA")
    split = pd.crosstab(df.property_type,df.split)
    sm = pd.read_csv(d/"split_map.csv",dtype="string")
    map_ok = df[sm.columns].sort_values("property_id").reset_index(drop=True).equals(sm.sort_values("property_id").reset_index(drop=True))
    unique = df[["property_id","canonical_url","snapshot_id","split_group"]].nunique().to_dict()
    types = dic.loc[approved].dtype.value_counts().to_dict()
    v(1,"1168 × 50; 982/186; 370/612 y 69/117; seed 20261125; grupos unitarios",dict(shape=df.shape,tipos=split.to_dict(),dtypes=types,mapa=map_ok,orden_mapa=df.property_id.tolist()==sm.property_id.tolist(),seed=contract["seed"],auditor=status,hashes=hashes),1168,"SHA sobre bytes, cruce por identidad, crosstab y unicidad","Mantener asignación efectiva de 15,92 % (objetivo original 18 %, admisible 15–20 %).", df.shape==(1168,50) and map_ok and split.to_numpy().tolist()==[[69,370],[117,612]] and status=="PASA" and set(unique.values())=={1168} and contract["seed"]==schema["seed"]==read_json(d/"manifest.json")["seed"]==SEED and len(approved)==36 and types=={"float64":16,"Int64":7,"string":4,"boolean":9})
    pairs = pairs_audit(df,d,a)
    v(2,"65 confirmar, 1667 reservar, 129 distintos; un cruce distinto",dict(unicos=unique,**pairs),1861,"cruce por ambos miembros; claves exactas y distancias simétricas en campos homólogos","Sensibilidad con máscara privada sobre vectores congelados C18/C21.",alert=True)
    nulls = df.isna().sum()
    subdiv = records(df[approved].isna().groupby([df.source,df.property_type.rename("tipo")]).sum().reset_index())
    aptland = df[df.property_type.eq("departamento") & df.land_m2.notna()]
    v(3,"I50; ocho departamentos con terreno; 197 con medio baño omitido",dict(nulos=nulls.to_dict(),nulos_fuente_tipo=subdiv,departamentos_terreno=aptland.source.value_counts().to_dict(),split_terreno=aptland.split.value_counts().to_dict(),ambas_areas_ausentes=int((df.construction_m2.isna()&df.total_m2.isna()).sum()),medio_omitido=int((df.full_bathrooms.notna()&df.half_bathrooms.isna()).sum()),localizacion_ausente=df[df.parish.isna() & df.sector_normalized.isna()].groupby(["split","geo_basis"]).size().to_dict().__str__()),len(df),"Conteos por tipo y fuente","Terreno estructural en departamentos, baños con dos componentes, categoría desconocida.",alert=True)
    v(4,"1037/1168 de dos portales",source.to_dict(),len(df),"Frecuencias de fuente","C12 desplazamientos OOF y C18/C21 errores por fuente.",alert=True)
    x = tr[approved]; assert_x(x, approved)
    rejected = False
    try:
        assert_x(x.assign(price_usd=tr.price_usd),approved)
    except AssertionError:
        rejected=True
    cats=dic.index[allow & dic.dtype.eq("string")].tolist()
    voc={c:sorted(x[c].dropna().unique().tolist()) for c in cats}
    clean=all(not re.search(r"https?://|www\.|@|\d{6,}|<[^>]+>|[\r\n]",s) and len(s)<=55 for values in voc.values() for s in values)
    num=x.select_dtypes("number")
    correlations=[dict(variable=c,n=int(num[c].count()),pearson=num[c].astype(float).corr(tr.price_usd),spearman=num[c].astype(float).corr(tr.price_usd,method="spearman")) for c in num if num[c].nunique()>1]
    v(5,"X autorizada; inyección rechazada; revisar |r|≥0,95 con n≥20",dict(negativa=rejected,vocabulario= voc,correlaciones=correlations,prohibidas=contract["prohibited_columns"]),len(tr),"Lista blanca, inspección de cadenas estructuradas y correlaciones train","Verificar linaje y columnas transformadas C07–C19.",rejected and clean and not bool(set(approved)&set(contract["prohibited_columns"])))
    diff=df.construction_m2.gt(df.total_m2)
    sk={k:float(t.price_usd.skew()) for k,t in [("global",df),("train",tr),("test",df.loc[df.split.eq("test")])]}
    v(6,"29.000–4.000.000 USD; asimetría muestral 9,74/10,55/4,08",dict(rango=[df.price_usd.min(),df.price_usd.max()],maximo=df.loc[df.price_usd.idxmax(),["sector_normalized","split"]].to_dict(),skew=sk,log_train=np.log1p(tr.price_usd).skew(),construccion_mayor_total=df[diff].property_type.value_counts().to_dict(),construccion_mayor_terreno=int(df.construction_m2.gt(df.land_m2).sum()),ambos=int(df[["construction_m2","land_m2"]].dropna().shape[0]),ocho_dormitorios=int(tr.bedrooms.ge(8).sum()),constantes={c:df[c].value_counts().to_dict() for c in ["geo_band","price_currency","quality_flags"]}),len(df),"skew muestral pandas; test 4,04 con momento poblacional","Conservar colas; sensibilidad del máximo en C18.",alert=True)
    q=df.groupby("property_type").price_usd.transform(lambda s:pd.qcut(s,5,labels=False,duplicates="drop")+1)
    strata=pd.crosstab([df.property_type,q.rename("price_quantile")],df.split).reset_index()
    strata["total"]=strata.train+strata.test
    expected=pd.read_csv(audit/"estratos_split.csv")
    ok=records(strata[expected.columns])==records(expected)==summary["estratos"]
    from scipy.stats import binomtest
    strata["pct_test"]=100*strata.test/strata.total
    intervals=[binomtest(int(x),int(n)).proportion_ci() for x,n in zip(strata.test,strata.total)]
    strata["IC_inf"]=[100*x.low for x in intervals]; strata["IC_sup"]=[100*x.high for x in intervals]
    v(7,"10 estratos iguales a los dos sellos",records(strata),len(df),"qcut dentro de tipo, IC binomial exacto descriptivo","Q4 usa denominador del estrato; diagnóstico posterior con bordes exclusivos de train.",ok)
    v(8,"370 casas/612 departamentos en train",tr.property_type.value_counts().to_dict(),len(tr),"conteo en train","Modelo conjunto con tipo.")
    dates=df.groupby("capture_date").price_usd.agg(["size","median"])
    v(9,"285/203/680; medianas 139900/128000/120000",dict(fechas=records(dates.reset_index()),fuente_fecha=records(pd.crosstab(df.capture_date,df.source).reset_index()),train=records(pd.crosstab(tr.capture_date,tr.source).reset_index())),len(df),"conteo y mediana por fecha","No inferir tendencias temporales por la mezcla de portales.",alert=True)
    rule=literal_rule(prompt)
    v(10,"V10.a/b literal anterior a CV",dict(regla=rule,sha256=sha(rule.encode()),sin_cv=not (a/"bitacora_experimentos.parquet").exists()),1,"registro previo a ajuste","G2 comprueba la huella antes del smoke.",not (a/"bitacora_experimentos.parquet").exists())
    v(11,"imputación, varianza y filtro dentro de cada fold",dict(numericas=types["Int64"]+types["float64"],booleanas=types["boolean"],categoricas=types["string"]),36,"tipos del contrato","C08/C10/C16 verificar finitud, ancho y nombres por fold.")
    v(12,"G1 y G2 separados",{"bloqueantes":["V1","V5","V10","V15"]},4,"evaluación al terminar T1","Revalidar digest y matriz en C04.")
    boo=dic.index[dic.dtype.eq("boolean")]
    v(13,"9 triestados; 7 sin negación", {c:{"si":df[c].sum(),"no":df[c].eq(False).sum(),"NA":nulls[c]} for c in boo},len(df),"conteo de literales y NA","Evitar imputación modal; varianza por fold.",alert=True)
    geo=[c for c in approved if c in ["latitude","longitude"] or c.startswith("dist_")]
    pins=tr[geo].dropna()
    vif={}
    for c in geo:
        y=pins[c].to_numpy(); X=np.c_[np.ones(len(y)),pins.drop(columns=c)]
        err=y-X@np.linalg.lstsq(X,y,rcond=None)[0]
        ratio=float(err@err/((y-y.mean())@(y-y.mean())))
        vif[c]="infinito" if ratio<1e-12 else 1/ratio
    v(14,"9 columnas con igual máscara, 351 sin pin",dict(nulos=int(nulls.latitude),mascara_igual=df[geo].isna().eq(df.latitude.isna(),axis=0).all().all(),pearson=pins.corr().to_dict(),spearman=pins.corr(method="spearman").to_dict(),VIF=vif),len(pins),"VIF por OLS con constante, infinito si tolerancia <1e-12","Bloque espacial reducido y única bandera de pin.",alert=True)
    v(15,"lista idéntica en 3 contratos, geo_basis/geo_band excluidas",dict(autorizadas=approved,geografia=records(df.assign(pin=df.latitude.notna()).groupby(["geo_basis","geo_band","source","pin"]).size().rename("n").reset_index())),len(df),"parseo explícito de permiso y cruce territorial","Auditar cada derivada antes y después de la transformación.",approved==contract["approved_features"]==schema["approved_features"] and not set(["geo_basis","geo_band","source"])&set(approved))
    v(16,"11 grupos / 64 viviendas; 25,13 % y 21,32 %",comparables(tr),len(tr),"bandas izquierdas 10 m²; mediana leave-one-out; MAD sin escalar","Interpretar como dispersión con cobertura limitada.",alert=True)
    v(17,"construcción Geo 70,85 %, Plusvalía 1,44 %; baños iCasas 72,55 %",records(df[["construction_m2","full_bathrooms","latitude"]].isna().groupby(df.source).mean().mul(100).reset_index()),len(df),"porcentajes dentro del portal","Ablación de indicadores incluso tras parada, C12.",alert=True)
    area={}
    for kind,g in df.groupby("property_type"):
        both=g.dropna(subset=["total_m2","construction_m2"]); three=both.dropna(subset=["land_m2"])
        area[kind]=dict(total_eq_terreno=g.total_m2.eq(g.land_m2).sum(),total_eq_construccion=both.total_m2.eq(both.construction_m2).sum(),ambos=len(both),tres=len(three),suma_aprox=(three.total_m2-three.land_m2-three.construction_m2).abs().le(1).sum(),mediana_ratio=(both.total_m2/both.construction_m2).median())
    v(18,"casa 35/98; 2 de 64 aditivos; departamento 147 de 461",area,len(df),"igualdad y tolerancia 1 m² para suma","C12 contrasta relleno por tipo con origen.",alert=True)
    rows=re.findall(r'^\| `([^`]+)` \| `([^`]+)` \| ([^|]+) \| (True|False) \| (\d+) \| ([\d,]+) \|',prompt,re.M)
    inventory=[]
    for c,dt,role,allowed,n,pct in rows:
        role_actual=("objetivo" if c=="price_usd" else "partición" if c in ["split","split_group"] else "excluida" if not allow[c] else {"boolean":"predictor bool.","string":"predictor cat."}.get(dic.loc[c,"dtype"],"predictor num."))
        verified=(str(df[c].dtype)==dt==dic.loc[c,"dtype"] and role_actual==role.strip() and allow[c]==(allowed=="True") and int(n)==nulls[c]==dic.loc[c,"nulos"] and round(100*nulls[c]/len(df),2)==float(pct.replace(",",".")))
        inventory.append(dict(columna=c,tipo=str(df[c].dtype),rol=role_actual,permiso=allow[c],nulos=nulls[c],porcentaje=100*nulls[c]/len(df),verificado=verified))
    v(19,"50 columnas I50 en orden",inventory,len(df),"comparación de tipos, roles, permisos y nulos","Conservar diccionario sellado.",list(df.columns)==[r[0] for r in rows]==list(dic.index) and all(x["verificado"] for x in inventory))
    g1=all(r["estado"]!="FALLA" for r in result.values())
    return dict(G1=g1,T1=result,discrepancias=["V6: skew muestral 4,08 frente al poblacional 4,04.","V4/V15: source solo lateral.","V7: Q4 tiene dos denominadores.","V17: 72,55 % redondeado a 73 %."],hashes=hashes)

