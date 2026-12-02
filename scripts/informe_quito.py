"""Interpretación de validación y evaluación descriptiva sobre vectores congelados."""
import inspect
import os
import sys
import time
import importlib.metadata as metadata
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.dummy import DummyRegressor
from scripts.analisis_quito import *

PACKAGES=["numpy","pandas","scipy","scikit-learn","pyarrow","matplotlib","joblib","nbformat","nbconvert","ipykernel","threadpoolctl","PyYAML"]
def versions():
    return dict(python=sys.version.split()[0],**{k:metadata.version(k) for k in PACKAGES})

def auditoria_derivadas(e):
    out=[]
    for area in ["base","ninguna","casa","departamento","ambos"]:
        t=HousingFeatures(e.allowed,area)
        z=t.fit_transform(e.X)
        lineage=t.lineage(z.columns)
        for col,deps in lineage.items():
            assert set(deps)<=set(e.allowed)
            s=z[col];valid=s.notna()
            row=dict(receta=area,rasgo=col,origen=" + ".join(deps),n=int(valid.sum()))
            if pd.api.types.is_numeric_dtype(s) and s[valid].nunique()>1:
                row.update(pearson=s.corr(e.y),spearman=s.corr(e.y,method="spearman"))
                if row["n"]>=20 and max(abs(row["pearson"]),abs(row["spearman"]))>=.95:
                    raise ValueError("V5: requiere revisión de linaje antes de ajustar")
            out.append(row)
    save_csv(e.a/"linaje.csv",pd.DataFrame(out))

def interpretar(e):
    id_=e.accepted; rows=[];pdp=[];rng=np.random.default_rng(SEED)
    grid=np.linspace(*e.X.total_m2.dropna().quantile([.05,.95]),15)
    for j,(tr,va) in enumerate(e.splits[:e.k]):
        model=e.estimator(id_,j);X=e.X.iloc[va];y=e.y.iloc[va]
        p=model.predict(X);score=mape(y,p)
        perm=permutation_importance(model,X,y,scoring=SCORERS["mape"],n_repeats=30,random_state=SEED+j,n_jobs=1)
        for c,vals in zip(X.columns,perm.importances):
            rows.extend(dict(variable=c,fold=j,repeticion=r,incremento_MAPE=v) for r,v in enumerate(vals))
        for r in range(30):
            modified=X.copy();ix=rng.permutation(len(X))
            for c in GEO: modified[c]=X[c].iloc[ix].to_numpy()
            rows.append(dict(variable="Bloque espacial",fold=j,repeticion=r,incremento_MAPE=mape(y,model.predict(modified))-score))
        for value in grid:
            modified=X.copy();modified["total_m2"]=value
            pdp.append(dict(m2=value,fold=j,oferta=model.predict(modified).mean(),n=len(va)))
    raw=pd.DataFrame(rows);save_table(e.a/"permutaciones.parquet",raw)
    imp=raw.groupby("variable").incremento_MAPE.agg(["mean","std"]).sort_values("mean",ascending=False)
    save_csv(e.a/"importancia.csv",imp.reset_index())
    pdp=pd.DataFrame(pdp);save_csv(e.a/"pdp.csv",pdp)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    imp.head(10).sort_values("mean")["mean"].plot.barh(ax=axs[0],color="#126068")
    axs[0].set(xlabel="Aumento de MAPE (puntos porcentuales)",ylabel="",title="Permutación en validación")
    means=pdp.groupby("m2").apply(lambda g:np.average(g.oferta,weights=g.n),include_groups=False)
    axs[1].plot(means.index,means.values,color="#126068",marker=".");axs[1].set(xlabel="Área total fijada (m²)",ylabel="Oferta predicha media (USD)",title="Dependencia parcial · P5 a P95")
    guardar_fig(e.a,"importancia",fig)
    final=OfertaRegressor(e.allowed,e.cfgs[id_]).fit(e.X,e.y)
    base=DummyRegressor(strategy="median").fit(e.X,e.y)
    save_model(e.a/"modelo_final.joblib",final);save_model(e.a/"baseline.joblib",base)
    publish(e.a/"congelacion.json",json_bytes(dict(utc=now(),n_ajuste=len(e.y),modelo=id_,plan=e.p["sha256"],
        artefactos={n:digest_file(e.a/n) for n in ["modelo_final.joblib","baseline.joblib","segmentacion.json","especificaciones.json","permutaciones.parquet","comparacion_pareada.csv","folds_train.parquet"]})))

def expected_hashes(a,plan):
    freeze=read_json(a/"congelacion.json")
    assert freeze["plan"]==plan["sha256"] and freeze["n_ajuste"]==982
    assert all(digest_file(a/f)==h for f,h in freeze["artefactos"].items())
    return dict(n=186,datos=plan["insumos"]["viviendas_limpias.csv"],mapa=plan["insumos"]["split_map.csv"],
                plan=digest_file(a/"plan_F1.json"),modelo=digest_file(a/"modelo_final.joblib"),baseline=digest_file(a/"baseline.joblib"),freeze=digest_file(a/"congelacion.json"))

def final_metrics(a,t):
    rng=np.random.default_rng(SEED);idx=rng.integers(len(t),size=(5000,len(t)))
    met={};distributions={}
    for c in ["modelo","baseline"]:
        y,p=t.observado.to_numpy(),t[c].to_numpy()
        met[c]=tabla_metricas(y,p)
        boot=[tabla_metricas(y[i],p[i]) for i in idx]
        distributions[c]=pd.DataFrame(boot)
    met["diferencia_modelo_menos_baseline"]={m:met["modelo"][m]-met["baseline"][m] for m in met["modelo"]}
    for c,tmp in list(distributions.items())+[("diferencia_modelo_menos_baseline",distributions["modelo"]-distributions["baseline"])]:
        met[c]={m:dict(valor=v,IC95=tmp[m].quantile([.025,.975]).tolist()) for m,v in met[c].items()}
    h=t.assign(ape=100*(t.modelo/t.observado-1).abs(),pe=100*(t.modelo/t.observado-1))
    seg=groups_report(h);save_csv(a/"segmentos_test.csv",seg);segment_plot(a,seg,"segmentos_test")
    plot_pred_real(a,t.observado,t.modelo,"residuos_test","Prueba sellada · 186 viviendas")
    sensitivity=[]
    for tag,g in [("oficial",t),("sin coincidencias V2",t[~t.coincide])]:
        sensitivity.append(dict(muestra=tag,n=len(g),**tabla_metricas(g.observado,g.modelo)))
    save_csv(a/"sensibilidad_test.csv",pd.DataFrame(sensitivity))
    publish(a/"metricas_test.json",json_bytes(dict(n=len(t),bootstrap=5000,unidad="viviendas con reemplazo, predicciones emparejadas; percentiles 2,5 y 97,5",**met)))

def evaluation(a,plan,opener,replay):
    expected=expected_hashes(a,plan)
    if replay:
        return validar_sello(a,expected)
    model=joblib.load(a/"modelo_final.joblib");base=joblib.load(a/"baseline.joblib")
    edges=read_json(a/"segmentacion.json")["bordes_train"]
    return evaluar_test_una_vez(a,expected,opener,model,base,edges)

def display_image(a,name):
    from IPython.display import Image,display
    display(Image(filename=str(a/"figuras"/(name+".png")),width=840))
def show(df):
    from IPython.display import display
    display(df.head(15).round(3))

def acceptance(root,a,plan):
    flags=read_json(a/"test_usado.flag");pred=validar_sello(a,expected_hashes(a,plan))
    f0=read_json(a/"fase0_resultados.json");folds=pd.read_parquet(a/"folds_train.parquet");o=pd.read_parquet(a/"oof_train.parquet")
    bit=pd.read_parquet(a/"bitacora_experimentos.parquet");s=read_json(a/"smoke.json")
    pred_count=len(pred)==186 and pred.pos.nunique()==186 and pred[["modelo","baseline","observado"]].notna().all().all()
    assert flags["estado"]=="completo" and pred_count
    from nbformat import read
    nb=read(root/"notebooks/modelo_precios_quito.ipynb",4)
    imgs=["eda","procedencia","tsne","optimizacion","aprendizaje","evolucion","ecdf","segmentos_oof","segmentos_test","importancia","residuos_oof","residuos_test"]
    assert all((a/"figuras"/(im+".png")).stat().st_size>1000 for im in imgs)
    evidence={i:v["evidencia"] for i,v in plan["matriz"].items()}
    get=lambda f:pd.read_csv(a/f)
    req=(root/"requirements.txt").read_text();readme=(root/"README.md").read_text(encoding="utf8")
    facts={
      "R1":"avalúo" in nb.cells[1].source,"R2":folds.groupby("rep").pos.nunique().eq(982).all() and pred_count,
      "R3":f0["T1"]["V5"]["observado"]["negativa"] and len(get("linaje.csv"))>36,"R4":(a/"descripcion_train.csv").exists(),
      "R5":len(get("ablaciones.csv"))==6,"R6":pd.read_parquet(a/"auditoria_rasgos.parquet").p.min()>0,
      "R7":pd.read_parquet(a/"cache/tsne.parquet").perplexity.nunique()==3,"R8":pred.baseline.nunique()==1,
      "R9":{"ridge","forest"}<=set(bit.familia),"R10":s["folds_smoke"]==4 and s["k"]*s["repeticiones"] in [10,100],
      "R11":get("aprendizaje.csv").frac.nunique()==5,"R12":len(get("comparacion_pareada.csv"))==6,
      "R12.a":"d_z" in get("comparacion_pareada.csv"),"R12.b":"p_Holm" in get("comparacion_pareada.csv"),
      "R13":read_json(a/"metricas_test.json")["bootstrap"]==5000,"R13.a":pred_count and s["fixture"],
      "R14":get("segmentos_test.csv").segmento.nunique()==5,"R15":pd.read_parquet(a/"permutaciones.parquet").groupby(["fold","variable"]).size().min()>=30,
      "R16":"negociación" in nb.cells[-2].source or any("negociación" in c.source for c in nb.cells),
      "R17":len(get("embudo_fuentes.csv"))==9 and get("embudo_fuentes.csv").actual.sum()==1168,
      "R18":"notebooks/modelo_precios_quito.ipynb" in readme and {c.metadata.get("unidad") for c in nb.cells}=={f"C{i:02d}" for i in range(24)},
      "R19":"scikit-learn==" in req and "privado" in readme,"R19.a":all(s in readme for s in ["files.upload()","drive.mount","userdata.get"]),
      "R20":len(f0["T1"]["V9"]["observado"]["fechas"])==3 and "catalog" in readme.lower().replace("á","a"),
      "R21":any("J. Mach. Learn. Res." in c.source for c in nb.cells),"R22":"Prompt B" in nb.cells[0].source,
      "R23":f0["G1"] and s["fixture"],"R24":nb.cells[-1].cell_type=="markdown" and "Guía de defensa" in nb.cells[-1].source,
      "R25":bool(read_json(a/"especificaciones.json")["G_STOP"]),"R25.a":len(read_json(a/"metricas_test.json")["modelo"])==9,
      "R25.b":"<5" in plan["parada"],"R25.c":o[o.id==read_json(a/"especificaciones.json")["ids"]["operativo"]].groupby("rep").pos.nunique().eq(982).all(),
      "R25.d":bit.id.is_unique and len(get("rondas.csv"))<=5}
    assert set(facts)==set(evidence)
    checklist=[dict(requisito=k,cumple=int(facts[k]),evidencia=v) for k,v in evidence.items()]
    save_csv(a/"checklist_G3.csv",pd.DataFrame(checklist))
    return all(row["cumple"] for row in checklist)

