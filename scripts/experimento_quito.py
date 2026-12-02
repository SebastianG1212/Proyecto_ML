"""Búsqueda común en train, registro por fold y custodia persistente."""
from __future__ import annotations
import hashlib
import io
import json
import os
import time
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold, train_test_split
from scripts.modelo_quito import OfertaRegressor, HousingFeatures, DERIVED, GEO
from scripts.validar_F0_modelo import *


def tabla_metricas(y,p):
    y,p=np.asarray(y,float),np.asarray(p,float)
    assert y.shape==p.shape and (y>0).all() and np.isfinite(p).all()
    err=p-y
    ape=100*np.abs(err)/y
    den=((y-y.mean())**2).sum()
    return dict(RMSE=float(np.sqrt(np.mean(err**2))),MAE=float(abs(err).mean()),R2=float(1-(err**2).sum()/den) if den else None,
                MAPE=float(ape.mean()),MdAPE=float(np.median(ape)),MPE=float((100*err/y).mean()),
                **{f"dentro_{v}":float(100*np.mean(ape<=v)) for v in (5,10,20)})

def mape(y,p): return tabla_metricas(y,p)["MAPE"]
def mdape(y,p): return tabla_metricas(y,p)["MdAPE"]
def mpe(y,p): return tabla_metricas(y,p)["MPE"]
SCORERS={f.__name__:make_scorer(f,greater_is_better=False) for f in (mape,mdape,mpe)}

def digest_file(path): return sha(Path(path).read_bytes())
def save_model(path,model):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    joblib.dump(model,tmp,compress=3)
    tmp.replace(path)
def save_table(path,df): publish(path,df.to_parquet(index=False))
def save_csv(path,df): publish(path,df.to_csv(index=False).encode("utf-8-sig"))
def fingerprint(obj): return sha(json_bytes(obj))
def now(): return datetime.now(timezone.utc).isoformat()
def fold_hash(splits):
    return fingerprint([[i.tolist(),j.tolist()] for i,j in splits])
def correction(values,k):
    v=np.asarray(values,float); n=len(v); sd=float(v.std(ddof=1)); se=sd*np.sqrt(1/n+1/(k-1))
    delta=stats.t.ppf(.975,n-1)*se
    return dict(media=v.mean(),EE=se,inf=v.mean()-delta,sup=v.mean()+delta,gl=n-1,q=1/(k-1))

def calendar(X,k,r):
    return list(RepeatedKFold(n_splits=k,n_repeats=r,random_state=SEED).split(X))

def config(family,**changes):
    return dict(dict(round=0,family=family,k=16,hp=2 if family=="forest" else 10,area="base",flags=True,
                     impute="median",scale="log",loss="squared_error",duan=False),**changes)
def cfgid(c): return c["family"]+"-"+fingerprint(c)[:12]

def heldout_state(master,approved,mask):
    tr=master.loc[master.split.eq("train")].reset_index(drop=True)
    meta=tr[["property_type","source","capture_date","split_group"]].copy()
    meta["construccion"]=tr.construction_m2.notna()
    meta["pin"]=tr.latitude.notna()
    meta["coincide"]=mask.loc[mask.split.eq("train")].sort_values("pos").coincide.to_numpy()
    def open_holdout():
        frame=master.loc[master.split.eq("test")].reset_index(drop=True)
        seg=frame[["property_type","source"]].copy()
        seg["construccion"]=frame.construction_m2.notna()
        seg["pin"]=frame.latitude.notna()
        seg["coincide"]=mask.loc[mask.split.eq("test")].sort_values("pos").coincide.to_numpy()
        return frame[approved],frame.price_usd,seg
    return tr[approved],tr.price_usd,meta,open_holdout


def quintiles(y,types,edges):
    out=np.empty(len(y),int)
    for typ,values in edges.items():
        places=np.asarray(types==typ)
        out[places]=np.searchsorted(values,np.asarray(y)[places],side="left")+1
    return out

def _verificar_estado_local(a, expected):
    # En producción, la reserva está vinculada al corte y a los objetos serializados.
    if not (a/"plan_F1.json").exists():
        if set(expected)!={"n"}:
            raise RuntimeError("Falta el plan de custodia.")
        return  # fixture temporal
    p=read_json(a/"plan_F1.json")
    h=p.pop("sha256")
    assert h==fingerprint(p) and expected["datos"]==p["insumos"]["viviendas_limpias.csv"]==HASHES["viviendas_limpias.csv"]
    assert expected["mapa"]==p["insumos"]["split_map.csv"] and expected["n"]==186
    for key,name in [("plan","plan_F1.json"),("modelo","modelo_final.joblib"),("baseline","baseline.joblib"),("freeze","congelacion.json")]:
        assert expected[key]==digest_file(a/name), "Custodia: cambió un objeto congelado"


def _verificar_vectores(tabla, n):
    assert len(tabla)==n and np.array_equal(tabla.pos.to_numpy(),np.arange(n)), "Ordinal incompatible"
    assert np.isfinite(tabla[["observado","modelo","baseline"]]).all().all() and tabla.observado.gt(0).all()


def validar_sello(a,expected):
    _verificar_estado_local(a,expected)
    path=a/"test_usado.flag"
    flag=read_json(path)
    assert flag["huellas"]==expected,"Custodia: huellas incompatibles"
    result=a/"predicciones_test.parquet"
    if not result.is_file():
        raise RuntimeError("Reserva sin vectores durables; conservar el sello. Evaluación bloqueada.")
    if flag["estado"]=="completo":
        assert digest_file(result)==flag["predicciones_sha"]
        frame=pd.read_parquet(result)
        _verificar_vectores(frame,expected["n"])
        return frame
    if flag["estado"]!="reservado":
        raise RuntimeError("Estado de custodia desconocido.")
    # Interrupción después del reemplazo atómico del parquet y antes del cierre del sello.
    frame=pd.read_parquet(result)
    if frame.attrs.get("huellas_custodia")!=expected:
        raise RuntimeError("Vectores sin acreditación de esta reserva; conservar archivos. Evaluación bloqueada.")
    _verificar_vectores(frame,expected["n"])
    publish(path,json_bytes(dict(estado="completo",huellas=expected,utc=now(),predicciones_sha=digest_file(result),recuperado=True)))
    return frame


def evaluar_test_una_vez(a,expected,open_holdout,modelo_final,baseline,edges):
    _verificar_estado_local(a,expected)
    flag=a/"test_usado.flag"
    with flag.open("x",encoding="utf8") as f:
        json.dump(dict(estado="reservado",huellas=expected,utc=now()),f)
        f.flush();os.fsync(f.fileno())
    X_test,y_test,meta=open_holdout()
    assert len(X_test)==expected["n"] and X_test.index.equals(y_test.index) and X_test.index.equals(meta.index)
    p=modelo_final.predict(X_test)
    b=baseline.predict(X_test)
    table=meta.copy()
    table["pos"]=np.arange(len(table)); table["observado"]=y_test.to_numpy()
    table["modelo"]=p;table["baseline"]=b
    table["quintil"]=quintiles(y_test,meta.property_type,edges)
    assert len(table)==expected["n"] and np.isfinite(table[["observado","modelo","baseline"]]).all().all()
    _verificar_vectores(table,expected["n"])
    table.attrs["huellas_custodia"]=expected
    save_table(a/"predicciones_test.parquet",table)
    publish(flag,json_bytes(dict(estado="completo",huellas=expected,utc=now(),predicciones_sha=digest_file(a/"predicciones_test.parquet"))))
    return table

def fixture_guard():
    with tempfile.TemporaryDirectory() as tmp:
        a=Path(tmp); X=pd.DataFrame({"x":[1,2,3]});y=pd.Series([10.,20.,30.]);m=DummyRegressor(strategy="median").fit(X,y)
        calls=[]
        def open_fixture():
            calls.append(1)
            return X,y,pd.DataFrame({"property_type":["casa"]*3})
        for i in range(2):
            try:
                evaluar_test_una_vez(a,{"n":3},open_fixture,m,m,{"casa":[12,14,18,22]})
                assert i==0
            except FileExistsError:
                assert i==1
        assert len(calls)==1
        return True

class TrainExperiment:
    def __init__(self,X,y,meta,plan,a,versions):
        self.X,self.y,self.meta,self.p,self.a=X,y,meta,plan,a
        self.allowed=list(X.columns)
        self.cache=a/"cache"
        self.start=time.perf_counter()
        assert len(X)==982 and X.index.equals(y.index) and meta.split_group.nunique()==len(X)
        assert not (a/"test_usado.flag").exists(),"Sello existente: usar reproducción"
        src=[Path(__file__),Path(__file__).with_name("modelo_quito.py")]
        self.code=fingerprint([digest_file(p) for p in src]+[versions])
        self.entries=[];self.frames={};self.scores={};self.objects={};self.cfgs={};self.paths={}
        self.rounds=[];self.accepted=None;self.streak=0;self.stop=None
        self.searches=[];self.feature_rows=[]

    def search(self,configs,tag,splits=None,X=None,y=None,historical=False):
        X=self.X if X is None else X
        y=self.y if y is None else y
        splits=self.splits if splits is None else splits
        k=2 if tag=="smoke" else 5 if tag=="historico" else self.k
        key=fingerprint([self.p["insumos"],self.p["sha256"],self.code,SEED,fold_hash(splits),configs,tag,X.index.tolist()])
        folder=self.cache/key
        folder.mkdir(parents=True,exist_ok=True)
        manifest=folder/"integridad.json"
        if manifest.exists():
            h=read_json(manifest)
            assert all(digest_file(folder/f)==v for f,v in h.items())
        else:
            started=time.perf_counter()
            ids={tuple(X.index[va]):(i,tr) for i,(tr,va) in enumerate(splits)}
            evidence=[]; predictions=[]; names=[]
            def scorer(est,valid,obs):
                j,tr=ids[tuple(valid.index)]
                c=est.cfg;id_=cfgid(c)
                pred=est.predict(valid)
                met=tabla_metricas(obs,pred)
                if c["family"]=="forest":
                    raw=est.pipe_[-1].regressor_.oob_prediction_
                    ref=est.inverse(raw)
                elif c["family"]=="hgb":
                    ref=np.empty(len(tr))
                    for it,iv in KFold(3,shuffle=True,random_state=SEED).split(tr):
                        aux=clone(est).fit(X.iloc[tr[it]],y.iloc[tr[it]])
                        ref[iv]=aux.predict(X.iloc[tr[iv]])
                else:
                    ref=est.predict(X.iloc[tr])
                assert np.isfinite(ref).all()
                met.update(id=id_,rep=j//k,fold=j%k,n_val=len(obs),n_fit=len(tr),mape_ref=mape(y.iloc[tr],ref))
                evidence.append(met)
                predictions.append(pd.DataFrame(dict(id=id_,rep=j//k,fold=j%k,pos=valid.index,y=obs,p=pred)))
                selected=est.selected()
                names.append(dict(id=id_,rep=j//k,fold=j%k,nombres=selected,p=len(selected)))
                save_model(folder/f"{id_}_{j}.joblib",est)
                return {key:-float(met[key]) for key in ["RMSE","MAE","MAPE","MdAPE","MPE"]}
            search=GridSearchCV(OfertaRegressor(self.allowed,configs[0],historical),{"cfg":configs},
                 scoring=scorer,refit="RMSE",cv=splits,n_jobs=1,verbose=0,error_score="raise")
            try:
                search.fit(X,y)
            except Exception as exc:
                publish(folder/"fallo.json",json_bytes(dict(tipo=type(exc).__name__,finalidad=tag,configuraciones=configs)))
                raise
            save_model(folder/"cv_results.joblib",search.cv_results_)
            save_table(folder/"folds.parquet",pd.DataFrame(evidence))
            save_table(folder/"oof.parquet",pd.concat(predictions,ignore_index=True))
            save_table(folder/"rasgos.parquet",pd.DataFrame(names))
            publish(folder/"tiempo.json",json_bytes(dict(segundos=time.perf_counter()-started,utc=now())))
            publish(manifest,json_bytes({p.name:digest_file(p) for p in folder.iterdir() if p.is_file() and p.name!="fallo.json"}))
        scores=pd.read_parquet(folder/"folds.parquet")
        pred=pd.read_parquet(folder/"oof.parquet")
        names=pd.read_parquet(folder/"rasgos.parquet")
        cv=joblib.load(folder/"cv_results.joblib")
        self.searches.append((tag,folder,cv))
        for i,c in enumerate(configs):
            id_=cfgid(c); self.cfgs[id_]=c
            self.paths[id_]=folder
            sc=scores[scores.id.eq(id_)].copy();oof=pred[pred.id.eq(id_)].copy()
            self.add(id_,c,tag,sc,oof,read_json(folder/"tiempo.json")["segundos"]*float(cv["mean_fit_time"][i]+cv["mean_score_time"][i])/max(1e-12,float(np.sum(cv["mean_fit_time"]+cv["mean_score_time"]))),key,len(X))
            self.feature_rows.extend(records(names[names.id.eq(id_)]))
        return [cfgid(c) for c in configs]

    def add(self,id_,c,tag,sc,oof,seconds,key,n):
        assert not oof.duplicated(["rep","pos"]).any() and oof.groupby("rep").size().eq(n).all()
        self.scores[id_]=sc;self.frames[id_]=oof;self.cfgs[id_]=c
        info=self.summary(id_)
        self.entries.append(dict(id=id_,finalidad=tag,ronda=c["round"],familia=c["family"],config=json.dumps(c,sort_keys=True),seed=SEED,
                 folds=len(sc),segundos=seconds,estado="completo",cache=key,oof="oof_train.parquet",**info))

    def summary(self,id_):
        s=self.scores[id_]; o=self.frames[id_]
        ag=by_home(o)
        met=tabla_metricas(o.y,o.p)
        met.update(MAPE=ag.ape.mean(),MdAPE=ag.ape.median(),MPE=ag.pe.mean(),RMSE=s.RMSE.mean())
        ref=float(np.average(s.mape_ref,weights=s.n_fit))
        met["MAPE_ref"]=ref;met["gap"]=(met["MAPE"]-ref)/met["MAPE"] if met["MAPE"] else 0.
        return met

    def estimator(self,id_,j):
        return joblib.load(self.paths[id_]/f"{id_}_{j}.joblib")

    def smoke(self):
        assert fixture_guard()
        sample=train_test_split(self.X.index,train_size=160,stratify=self.meta.property_type,random_state=SEED)[0]
        X=self.X.iloc[sample];y=self.y.iloc[sample];splits=calendar(X,2,2)
        configs=[config("ridge",round=-1),config("forest",round=-1)]
        ids=self.search(configs,"smoke",splits,X,y)
        for id_ in ids:
            test_i=splits[0][1]
            pred=self.estimator(id_,0).predict(X.iloc[test_i])
            saved=self.frames[id_].query("rep==0 and fold==0")
            np.testing.assert_allclose(pred,saved.p)
        sec=sum(e["segundos"] for e in self.entries if e["finalidad"]=="smoke")
        estimate=lambda j:sec/8*(982/160)**1.2*j*(len(self.p["espacio"])+16)+900
        self.k,self.r=(10,10) if estimate(100)<=2700 else (5,2)
        self.splits=calendar(self.X,self.k,self.r)
        folds=[]
        for j,(tr,va) in enumerate(self.splits):
            assert not set(self.meta.split_group.iloc[tr])&set(self.meta.split_group.iloc[va])
            folds.extend(dict(rep=j//self.k,fold=j%self.k,pos=int(i)) for i in va)
        save_table(self.a/"folds_train.parquet",pd.DataFrame(folds))
        s=dict(segundos=sec,n_iter=2,n=160,folds_smoke=4,estimado_10x10=estimate(100),estimado_2x5=estimate(10),
               k=self.k,repeticiones=self.r,fixture=True,folds_sha=fold_hash(self.splits),primer_fit_posterior_al_plan=True)
        publish(self.a/"smoke.json",json_bytes(s))
        return s

    def baseline(self):
        ss=[];oo=[]
        for j,(tr,va) in enumerate(self.splits):
            m=DummyRegressor(strategy="median").fit(self.X.iloc[tr],self.y.iloc[tr]);p=m.predict(self.X.iloc[va])
            ss.append(dict(**tabla_metricas(self.y.iloc[va],p),id="mediana",rep=j//self.k,fold=j%self.k,n_val=len(va),n_fit=len(tr),mape_ref=mape(self.y.iloc[tr],m.predict(self.X.iloc[tr]))))
            oo.append(pd.DataFrame(dict(id="mediana",rep=j//self.k,fold=j%self.k,pos=va,y=self.y.iloc[va],p=p)))
        self.add("mediana",config("mediana"),"control",pd.DataFrame(ss),pd.concat(oo,ignore_index=True),time.perf_counter()-self.base_start,"directo",len(self.X))
        self.rounds.append(dict(ronda=0,id="mediana",estado="control",**self.summary("mediana")))
        historic=calendar(self.X,5,1)
        self.search([config("forest",round=-2),config("hgb",round=-2)],"historico",historic,historical=True)
        med=[]
        for tr,va in historic:
            m=DummyRegressor(strategy="median").fit(self.X.iloc[tr],self.y.iloc[tr])
            med.append(pd.DataFrame(dict(pos=va,y=self.y.iloc[va],p=m.predict(self.X.iloc[va]))))
        mm=pd.concat(med)
        hist=[dict(family="mediana",**tabla_metricas(mm.y,mm.p))]
        for c in ["forest","hgb"]:
            o=self.frames[cfgid(config(c,round=-2))]
            hist.append(dict(family=c,**tabla_metricas(o.y,o.p)))
        save_csv(self.a/"referencias_cinco_folds.csv",pd.DataFrame(hist))
        return hist

    def choose(self,ids):
        def simplicity(i):
            c=self.cfgs[i]
            return (c["family"]!="ridge",["base","ninguna","casa","departamento","ambos"].index(c["area"]),c["impute"]!="median",c["duan"],c["loss"]!="squared_error",c["k"],self.scores[i].RMSE.mean(),i)
        best=min(ids,key=lambda i:self.scores[i].RMSE.mean())
        cutoff=self.scores[best].RMSE.mean()+correction(self.scores[best].RMSE,self.k)["EE"]
        return min([i for i in ids if self.scores[i].RMSE.mean()<=cutoff],key=simplicity)

    def round(self,r):
        if self.stop:
            self.rounds.append(dict(ronda=r,estado="omitida",motivo=self.stop))
            return
        configs=[dict(c) for c in self.p["espacio"] if c["round"]==r]
        if r>1:
            previous=[e for e in self.entries if e["finalidad"]==f"ronda{r-1}"]
            predicted=sum(e["segundos"] for e in previous)*len(configs)/max(1,len(previous))
            if time.perf_counter()-self.start+predicted+900>2700:
                self.stop="presupuesto"
                self.rounds.append(dict(ronda=r,estado="omitida",motivo=self.stop))
                return
        for c in configs:
            if c["area"]=="heredada":
                c["area"]=self.cfgs[self.accepted]["area"]
        ids=self.search(configs,f"ronda{r}")
        winner=self.choose(ids);cur=self.summary(winner)
        ref=self.accepted or "mediana";before=self.summary(ref)
        dm=before["MAPE"]-cur["MAPE"];dd=before["MdAPE"]-cur["MdAPE"]
        ci={metric:correction(self.scores[ref][metric].to_numpy()-self.scores[winner][metric].to_numpy(),self.k) for metric in ["MAPE","MdAPE"]}
        key="MdAPE" if dm<.5 and dd>=.5 else "MAPE"
        guard=r==1 or (max(dm,dd)>=.5 and cur["RMSE"]<=1.05*before["RMSE"] and abs(cur["MPE"])<=abs(before["MPE"]))
        if cur["MAPE"]<8:
            raise RuntimeError("G_STOP 5: pausar y repetir auditoría de plausibilidad antes de aceptar.")
        if guard and cur["gap"]>.60:
            self.stop="brecha de sobreajuste >0,60";guard=False
        if guard:self.accepted=winner
        if self.accepted is None:self.accepted="mediana"
        if r>1:
            plateau=(dm<.5 and dd<.5) or ci[key]["inf"]<=0<=ci[key]["sup"]
            self.streak=self.streak+1 if plateau else 0
            if not self.stop and self.streak>=2:self.stop="meseta en dos rondas consecutivas"
        if r==4 and not self.stop:self.stop="límite de cuatro rondas"
        self.rounds.append(dict(ronda=r,id=winner,referencia_anterior=ref,referencia=self.accepted,estado="aceptada" if guard else "rechazada",
                 mejora_MAPE=dm,mejora_MdAPE=dd,ic_MAPE_inf=ci["MAPE"]["inf"],ic_MAPE_sup=ci["MAPE"]["sup"],
                 ic_MdAPE_inf=ci["MdAPE"]["inf"],ic_MdAPE_sup=ci["MdAPE"]["sup"],motivo=self.stop,segundos=time.perf_counter()-self.start,**cur))

    def pair(self,id_):
        w=self.cfgs[id_]
        pair=[]
        for fam in ["ridge","forest"]:
            matches=[i for i,c in self.cfgs.items() if c["family"]==fam and all(c[k]==w[k] for k in ["round","area","k","flags","impute","scale","duan"]) and (c["loss"]=="squared_error")== (w["loss"]=="squared_error")]
            pair.append(min(matches,key=lambda i:self.scores[i].RMSE.mean()))
        return pair

def by_home(o):
    rel=(o.p-o.y)/o.y*100
    return o.assign(ape=rel.abs(),pe=rel).groupby("pos").agg(ape=("ape","mean"),pe=("pe","mean"),y=("y","first"),p=("p","mean"))

