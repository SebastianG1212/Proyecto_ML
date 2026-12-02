"""Tablas agregadas, diagnósticos internos y gráficos del informe."""
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.manifold import TSNE
from sklearn.pipeline import Pipeline
from scripts.modelo_quito import preprocessor, OfertaRegressor, GEO
from scripts.experimento_quito import *


def guardar_fig(a,name,fig):
    path=a/"figuras"/(name+".png")
    path.parent.mkdir(exist_ok=True,parents=True)
    fig.tight_layout()
    temp=path.with_suffix(".tmp")
    fig.savefig(temp,format="png",dpi=110,bbox_inches="tight")
    temp.replace(path);plt.close(fig)
    return path

def procedencia(root,a,tr,meta):
    d=root/DATA/"auditoria";s=read_json(d/"resumen_ejecutivo.json")
    funnel=pd.read_csv(d/"embudo_fuentes.csv")
    assert set(funnel.source)=={r["source"] for r in s["fuentes"]}
    funnel["previo"]=funnel.source.map(s["previo"]["fuentes"]).fillna(0).astype(int)
    funnel["actual"]=funnel.source.map(s["nuevo"]["fuentes"]).fillna(0).astype(int)
    assert (funnel.previo.sum(),funnel.actual.sum())==(1689,1168)
    rules=pd.read_csv(d/"embudo_reglas.csv")
    assert (rules.antes-rules.retiradas==rules.despues).all()
    ledger=pd.read_csv(d/"ledger_filas.csv",usecols=["id_entrada","origen"],dtype="string")
    expected=pd.read_csv(d/"entradas_esperadas.csv",dtype="string")
    assert len(ledger)==ledger.id_entrada.nunique()==17589 and ledger.sort_values("id_entrada").reset_index(drop=True).equals(expected.sort_values("id_entrada").reset_index(drop=True))
    assert ledger.origen.value_counts().to_dict()==s["ledger"]["origen"]
    save_csv(a/"embudo_fuentes.csv",funnel);save_csv(a/"embudo_reglas.csv",rules)
    save_csv(a/"cobertura_sector_tipo_train.csv",tr.groupby(["sector_normalized","property_type"],dropna=False).size().rename("viviendas").reset_index())
    fig,ax=plt.subplots(figsize=(8,3.4))
    funnel.set_index("source")[["previo","actual"]].plot.bar(ax=ax,color=["#a2abb6","#126068"])
    ax.set(xlabel="Portal",ylabel="Viviendas",title="Del corte anterior al corte acreditado");ax.tick_params(axis="x",rotation=25)
    guardar_fig(a,"procedencia",fig)
    return s["ledger"]

def eda(a,X,y,meta):
    frame=X.copy();frame["precio"]=y
    frame["m2_por_dormitorio"]=frame.construction_m2/frame.bedrooms.where(frame.bedrooms.gt(0))
    nums=["precio","construction_m2","total_m2","land_m2","m2_por_dormitorio","bedrooms"]
    save_csv(a/"descripcion_train.csv",frame.groupby("property_type")[nums].describe().stack(level=0,future_stack=True).reset_index())
    fig,axs=plt.subplots(2,3,figsize=(13,7))
    axs[0,0].hist(y,bins=35,color="#187582");axs[0,0].set(xlabel="Oferta (USD)",ylabel="Viviendas",title="Precios observados")
    axs[0,1].hist(np.log1p(y),bins=30,color="#187582");axs[0,1].set(xlabel="log(1 + oferta en USD)",ylabel="Viviendas",title="Escala logarítmica")
    for typ,g in frame.groupby("property_type"):
        axs[0,2].scatter(g.total_m2,g.precio,alpha=.45,s=8,label=typ)
        axs[1,0].scatter(g.construction_m2,g.total_m2,alpha=.45,s=8,label=typ)
    axs[0,2].set(xscale="log",yscale="log",xlabel="Área total (m²)",ylabel="Oferta (USD)",title="Área y precio por tipo");axs[0,2].legend()
    axs[1,0].set(xscale="log",yscale="log",xlabel="Construcción (m²)",ylabel="Área total (m²)",title="Metrajes publicados");axs[1,0].legend()
    X.isna().mean().mul(100).nlargest(8).sort_values().plot.barh(ax=axs[1,1],color="#597b63")
    axs[1,1].set(xlabel="Ausencia en train (%)",title="Campos con menor cobertura")
    meta.source.value_counts().plot.bar(ax=axs[1,2],color="#597b63");axs[1,2].set(ylabel="Viviendas",xlabel="Portal",title="Composición de train")
    guardar_fig(a,"eda",fig)

def embeddings(e):
    pre=Pipeline(preprocessor(e.allowed,config("ridge")))
    z=pre.fit_transform(e.X);dim=min(30,*z.shape)
    z=PCA(n_components=dim,svd_solver="full",random_state=SEED).fit_transform(z)
    ranks=pd.qcut(e.y,5,labels=False,duplicates="drop")+1
    fig,axs=plt.subplots(1,3,figsize=(12,3.5));frames=[]
    for ax,pp in zip(axs,[15,30,50]):
        xy=TSNE(n_components=2,perplexity=pp,init="pca",learning_rate="auto",max_iter=1000,random_state=SEED,method="barnes_hut",n_jobs=1).fit_transform(z)
        sc=ax.scatter(*xy.T,c=ranks,cmap="viridis",s=7,alpha=.75)
        ax.set(title=f"Perplexity {pp}",xlabel="t-SNE 1",ylabel="t-SNE 2")
        frames.append(pd.DataFrame(dict(pos=e.X.index,perplexity=pp,eje1=xy[:,0],eje2=xy[:,1],quintil=ranks)))
    handles,labels=sc.legend_elements();axs[-1].legend(handles,labels,title="Quintil",fontsize=7)
    guardar_fig(e.a,"tsne",fig);save_table(e.cache/"tsne.parquet",pd.concat(frames))
    return dim

def diagnosticos(e):
    selected=e.choose([i for i,c in e.cfgs.items() if c["round"]==1 and c["family"]=="ridge"])
    c=e.cfgs[selected]
    other=e.search([{**c,"round":-3,"flags":False}],"diagnostico_indicadores")[0]
    start=time.perf_counter();fo=[];sc=[]
    o=e.frames[selected]
    for j,(tr,va) in enumerate(e.splits):
        m=e.estimator(selected,j)
        internal=np.empty(len(tr))
        for it,iv in KFold(3,shuffle=True,random_state=SEED).split(tr):
            sub=clone(m).fit(e.X.iloc[tr[it]],e.y.iloc[tr[it]])
            internal[iv]=sub.predict(e.X.iloc[tr[iv]])
        residual=pd.Series(e.y.iloc[tr].to_numpy()-internal,index=tr)
        adj=residual.groupby(e.meta.source.iloc[tr]).agg(["sum","size"])
        delta=adj["sum"]/(adj["size"]+10)
        base=o[(o.rep==j//e.k)&(o.fold==j%e.k)].set_index("pos").loc[va].p.to_numpy()
        p=base+e.meta.source.iloc[va].map(delta).fillna(0).to_numpy()
        s=e.scores[selected].iloc[j].to_dict();s.update(tabla_metricas(e.y.iloc[va],p))
        s["mape_ref"]=mape(e.y.iloc[tr],m.predict(e.X.iloc[tr])+e.meta.source.iloc[tr].map(delta).to_numpy())
        s["id"]="ajuste_portal";sc.append(s)
        fo.append(pd.DataFrame(dict(pos=va,y=e.y.iloc[va],p=p,id="ajuste_portal",rep=j//e.k,fold=j%e.k)))
    e.add("ajuste_portal",{**c,"round":-4},"diagnostico_fuente",pd.DataFrame(sc),pd.concat(fo,ignore_index=True),time.perf_counter()-start,"OOF_interna",len(e.X))
    rows=[]
    for left,right,what in [(other,selected,"añadir indicadores"),(selected,"ajuste_portal","añadir ajuste por portal")]:
        for m in ["RMSE","MAPE","MPE"]:
            rows.append(dict(comparacion=what,metrica=m,**correction(e.scores[right][m].to_numpy()-e.scores[left][m].to_numpy(),e.k)))
    save_csv(e.a/"ablaciones.csv",pd.DataFrame(rows))
    source=[]
    for id_ in [selected,other,"ajuste_portal"]:
        z=by_home(e.frames[id_]).join(e.meta.source)
        for s,g in z.groupby("source"):
            source.append(dict(id=id_,source=s,n=len(g),MAPE=g.ape.mean(),MPE=g.pe.mean()))
    save_csv(e.a/"ablaciones_por_fuente.csv",pd.DataFrame(source))

def consolidate(e):
    assert e.stop and e.accepted
    r1=next(r["id"] for r in e.rounds if r["ronda"]==1)
    ids=dict(operativo=e.accepted,post=e.pair(e.accepted),sensibilidad=e.pair(r1))
    publish(e.a/"especificaciones.json",json_bytes(dict(ids=ids,configuraciones={i:e.cfgs[i] for i in set([e.accepted]+ids["post"]+ids["sensibilidad"])},G_STOP=e.stop)))
    save_csv(e.a/"rondas.csv",pd.DataFrame(e.rounds))
    save_table(e.a/"bitacora_experimentos.parquet",pd.DataFrame(e.entries))
    save_table(e.a/"oof_train.parquet",pd.concat(e.frames.values(),ignore_index=True))
    save_table(e.a/"metricas_folds.parquet",pd.concat(e.scores.values(),ignore_index=True))
    save_table(e.a/"auditoria_rasgos.parquet",pd.DataFrame(e.feature_rows))
    return ids

def contrasts(e,ids):
    out=[]
    for stage in ["post","sensibilidad"]:
        left,right=ids[stage]
        for j in range(len(e.splits)):
            assert e.estimator(left,j).selected()==e.estimator(right,j).selected(),"R12: receta no común"
        batch=[]
        for metric in ["RMSE","MAE","MAPE"]:
            a=e.scores[left][metric].to_numpy();b=e.scores[right][metric].to_numpy();v=a-b
            ci=correction(v,e.k);sd=v.std(ddof=1)
            t=v.mean()/ci["EE"] if sd else None
            batch.append(dict(fase=stage,metrica=metric,lineal=left,bosque=right,**ci,
                    razon_real_min=min(len(vv)/len(tt) for tt,vv in e.splits),razon_real_max=max(len(vv)/len(tt) for tt,vv in e.splits),
                    t=t,p=2*stats.t.sf(abs(t),len(v)-1) if sd else np.nan,d_z=v.mean()/sd if sd else np.nan,
                    efecto_pct=100*v.mean()/b.mean(),mediana=np.median(v),ceros=int((v==0).sum()),empates=int(len(v)-len(np.unique(abs(v)))),
                    p_wilcoxon=stats.wilcoxon(v).pvalue if np.any(v) else np.nan))
        batch=pd.DataFrame(batch);order=batch.p.sort_values().index
        batch.loc[order,"p_Holm"]=np.minimum(1,np.maximum.accumulate(batch.loc[order,"p"].to_numpy()*np.arange(len(batch),0,-1)))
        out.append(batch)
    save_csv(e.a/"comparacion_pareada.csv",pd.concat(out))

def curves(e):
    id_=e.accepted;c=e.cfgs[id_]; rr=c["round"];fig,ax=plt.subplots(figsize=(7,3.5))
    tag,folder,cv=next(v for v in e.searches if v[0]==f"ronda{rr}")
    ci=[]
    for j,params in enumerate(cv["params"]):
        cf=params["cfg"];identifier=cfgid(cf)
        ci.append(dict(id=identifier,config=f'{cf["family"]} · k{cf["k"]} · {cf["hp"]} · {cf["area"]} · {cf["loss"]} · {cf["scale"]} · {cf["impute"]}',RMSE=-cv["mean_test_RMSE"][j],**correction(e.scores[identifier].RMSE,e.k)))
    opt=pd.DataFrame(ci);x=np.arange(len(opt))
    ax.errorbar(x,opt.RMSE,yerr=opt.sup-opt.media,fmt="o",color="#437482");ax.scatter(opt.index[opt.id==id_],opt[opt.id==id_].RMSE,marker="*",s=200,c="#aa431b",label="Elegida")
    ax.set_xticks(x,[f"{i+1}" for i in x]);ax.set(xlabel="Configuración (orden de optimizacion.csv)",ylabel="RMSE de validación (USD)",title=f"Ronda {rr} · media e IC corregido");ax.legend()
    guardar_fig(e.a,"optimizacion",fig);save_csv(e.a/"optimizacion.csv",opt)
    lr=[]
    for j,(tr,va) in enumerate(e.splits):
        m=e.estimator(id_,j);order=np.random.default_rng(SEED+j).permutation(tr)
        for frac in [.2,.4,.6,.8,1.]:
            subset=order[:round(len(tr)*frac)]
            fitted=m if frac==1 else clone(m).fit(e.X.iloc[subset],e.y.iloc[subset])
            lr.append(dict(frac=frac,n=len(subset),rep=j//e.k,fold=j%e.k,
                ajuste=mape(e.y.iloc[subset],fitted.predict(e.X.iloc[subset])),validacion=mape(e.y.iloc[va],fitted.predict(e.X.iloc[va]))))
    lr=pd.DataFrame(lr);save_csv(e.a/"aprendizaje.csv",lr)
    fig,ax=plt.subplots(figsize=(7,3.4))
    for m in ["ajuste","validacion"]:
        points=[(g.n.mean(),correction(g[m],e.k)) for _,g in lr.groupby("frac")]
        ax.errorbar([x for x,_ in points],[c["media"] for _,c in points],yerr=[c["sup"]-c["media"] for _,c in points],marker="o",label=m)
    ax.legend();ax.set(xlabel="Viviendas de ajuste por fold (media)",ylabel="MAPE (%)",title="Curva de aprendizaje · IC corregidos del 95 %")
    guardar_fig(e.a,"aprendizaje",fig)

def groups_report(frame):
    rows=[];rng=np.random.default_rng(SEED)
    for c in ["property_type","source","construccion","pin","quintil"]:
        for v,g in frame.groupby(c):
            row=dict(segmento=c,valor=str(v),n=len(g),MAPE=g.ape.mean(),MdAPE=g.ape.median(),MPE=g.pe.mean())
            if len(g)>=10:
                ix=rng.integers(len(g),size=(2000,len(g)))
                for metric,arr,func in [("MAPE",g.ape,np.mean),("MdAPE",g.ape,np.median),("MPE",g.pe,np.mean)]:
                    lo,hi=np.quantile(func(arr.to_numpy()[ix],axis=1),[.025,.975])
                    row[metric+"_inf"],row[metric+"_sup"]=lo,hi
            rows.append(row)
    return pd.DataFrame(rows)

def segment_plot(a,groups,name):
    fig,axs=plt.subplots(2,3,figsize=(13,7));axs=axs.ravel()
    for ax,(key,g) in zip(axs,groups.groupby("segmento",sort=False)):
        x=np.arange(len(g)); ax.bar(x,g.MAPE,color="#31777b")
        good=g.MAPE_inf.notna()
        ax.vlines(x[good],g.loc[good,"MAPE_inf"],g.loc[good,"MAPE_sup"],color="#243f48")
        ax.set_xticks(x,[f"{v}\nn={n}" for v,n in zip(g.valor,g.n)],rotation=55,ha="right",fontsize=7)
        ax.set(ylabel="MAPE (%)",title=key)
    axs[-1].axis("off");guardar_fig(a,name,fig)

def diagnostico_oof(e):
    rows=[r for r in e.rounds if "id" in r];fig,axs=plt.subplots(1,2,figsize=(10,3.6))
    for ax,metrics in zip(axs,[["MAPE","MdAPE"],["RMSE"]]):
        for m in metrics:
            ci=[correction(e.scores[r["id"]][m],e.k) for r in rows]
            ax.errorbar([r["ronda"] for r in rows],[r[m] for r in rows],yerr=[c["sup"]-c["media"] for c in ci],marker="o",label=m)
        ax.set(xlabel="Ronda ejecutada",ylabel="Error (%)" if len(metrics)>1 else "RMSE (USD)",title="Evolución en validación");ax.legend()
    axs[0].axhline(5,linestyle="--",color="black");guardar_fig(e.a,"evolucion",fig)
    o=e.frames[e.accepted];ag=by_home(o)
    edges={t:np.quantile(e.y[e.meta.property_type.eq(t)],[.2,.4,.6,.8]).tolist() for t in e.meta.property_type.unique()}
    ag=ag.join(e.meta.drop(columns=["split_group","capture_date"]));ag["quintil"]=quintiles(ag.y,ag.property_type,edges)
    groups=groups_report(ag);save_csv(e.a/"segmentos_oof.csv",groups);segment_plot(e.a,groups,"segmentos_oof")
    fig,ax=plt.subplots(figsize=(7,3.5));x=np.sort(ag.ape)
    ax.step(x,100*np.arange(1,len(x)+1)/len(x),where="post",color="#126068")
    cov={}
    for v in [5,10,15,20]:
        rate=100*np.mean(x<=v);cov[v]=rate
        ax.plot(v,rate,"o");ax.annotate(f"{rate:.1f} %",(v,rate),xytext=(5,-8),textcoords="offset points")
    ax.set(xlabel="APE medio por vivienda (%)",ylabel="Viviendas acumuladas (%)",title=f"Error fuera de fold · {len(x)} viviendas");ax.set_xscale("symlog",linthresh=20)
    guardar_fig(e.a,"ecdf",fig)
    sens=[]
    for label,mask in [("oficial",np.ones(len(o),bool)),("sin máximo",o.y.ne(4e6)),("sin coincidencias V2",~o.pos.map(e.meta.coincide))]:
        sub=o.loc[mask];met=tabla_metricas(sub.y,sub.p);h=by_home(sub)
        met.update(MAPE=h.ape.mean(),MdAPE=h.ape.median(),MPE=h.pe.mean())
        sens.append(dict(muestra=label,n=sub.pos.nunique(),**met))
    save_csv(e.a/"sensibilidad_oof.csv",pd.DataFrame(sens));publish(e.a/"segmentacion.json",json_bytes(dict(bordes_train=edges,cobertura_vivienda=cov)))
    plot_pred_real(e.a,ag.y,ag.p,"residuos_oof","OOF · predicción media por vivienda")
    return edges

def plot_pred_real(a,y,p,name,title):
    y,p=np.asarray(y),np.asarray(p);err=y-p
    fig,axs=plt.subplots(2,2,figsize=(9,6.7))
    axs[0,0].scatter(y,p,s=9,alpha=.6);mi=min(y.min(),p.min());ma=max(y.max(),p.max())
    axs[0,0].plot([mi,ma],[mi,ma],"k--");axs[0,0].set(xlabel="Observado (USD)",ylabel="Predicho (USD)",title=title)
    axs[0,1].scatter(p,err,s=9,alpha=.6);axs[0,1].axhline(0,color="black",lw=1);axs[0,1].set(xlabel="Predicho (USD)",ylabel="Observado − predicho (USD)",title="Residuos")
    axs[1,0].hist(err,bins=32);axs[1,0].set(xlabel="Residuo (USD)",ylabel="Viviendas",title="Distribución del error")
    stats.probplot(err,plot=axs[1,1]);axs[1,1].set(xlabel="Cuantiles normales",ylabel="Residuo ordenado (USD)",title="Gráfico Q–Q")
    guardar_fig(a,name,fig)

