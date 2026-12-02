"""Pipeline desplegable del precio de oferta. Importar desde la raíz del repositorio."""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_regression
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scripts.validar_F0_modelo import SEED, assert_x

DROP = ["unit_floor","floors","usable_area_m2","terrace_area_m2","patio_area_m2"]
CATS = ["property_type","sector_normalized","parish","property_condition"]
BOOL = ["elevator","gated","security_24h","terrace","balcony","patio","storage","pool","gym"]
GEO = ["latitude","longitude","dist_intercambiador_la_y_km","dist_bicentenario_km","dist_borde_norte_carolina_km","dist_metro_labrador_km","dist_metro_inaquito_km","dist_metro_jipijapa_km","dist_north_la_y_km"]
DERIVED = {"area_efectiva_m2":["construction_m2","total_m2","property_type"],"area_efectiva_origen":["construction_m2","total_m2","property_type"],
           "m2_dormitorio":["construction_m2","total_m2","property_type","bedrooms"],"banos_totales":["full_bathrooms","half_bathrooms"],
           "area_por_casa":["construction_m2","total_m2","property_type"],"pin_disponible":["latitude"]}

class HousingFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, approved, area="base", flags=True, historical=False):
        self.approved, self.area, self.flags, self.historical = approved, area, flags, historical

    def fit(self,X,y=None):
        assert_x(X,self.approved)
        return self

    def transform(self,X):
        assert_x(X,self.approved)
        out=X.copy()
        for c in CATS:
            out[c]=out[c].astype(object).where(out[c].notna(),np.nan)
        for c in BOOL:
            raw=out[c].astype("boolean")
            out[c]=np.where(raw.isna(),"no_mencionado",np.where(raw.fillna(False),"si","no"))
        numeric=[c for c in self.approved if c not in CATS+BOOL]
        out[numeric]=out[numeric].astype(float)
        if self.historical:
            return out
        out=out.drop(columns=DROP)
        out.loc[out.property_type.eq("departamento"),"land_m2"]=np.nan
        if self.flags:
            out["pin_disponible"]=out.latitude.notna().astype(float)
            for c in numeric:
                if c not in DROP+GEO:
                    out[c+"_is_null"]=out[c].isna().astype(float)
        if self.area!="base":
            out=out.drop(columns=GEO[2:])
            con=out.construction_m2
            applicable=out.property_type.isin(["casa","departamento"] if self.area=="ambos" else [self.area])
            effective=con.fillna(out.total_m2.where(applicable))
            out["area_efectiva_m2"]=effective
            if self.flags:
                out["area_efectiva_origen"]=np.select([con.notna(),effective.notna()],["construccion","total"],default="ninguna")
            out["m2_dormitorio"]=effective/out.bedrooms.where(out.bedrooms.gt(0))
            out["banos_totales"]=out.full_bathrooms+.5*out.half_bathrooms
            out["area_por_casa"]=effective*out.property_type.eq("casa")
        return out

    def lineage(self,names):
        return {c:DERIVED.get(c,[c.removesuffix("_is_null")]) for c in names}


def numeric_cols(frame):
    return frame.select_dtypes(include="number").columns.tolist()

def category_cols(frame):
    return frame.select_dtypes(exclude="number").columns.tolist()


class SafeFilter(TransformerMixin,BaseEstimator):
    def __init__(self,k=16):
        self.k=k
    def fit(self,X,y):
        assert X.shape[1]>0 and np.isfinite(X).all()
        self.k_=min(self.k,X.shape[1])
        self.filter_=SelectKBest(f_regression,k=self.k_).fit(X,y)
        return self
    def transform(self,X):
        assert np.isfinite(X).all()
        return self.filter_.transform(X)
    def get_feature_names_out(self,input_features):
        return self.filter_.get_feature_names_out(input_features)


def preprocessor(approved,cfg,historical=False):
    num=Pipeline([("escala",StandardScaler()),("imputa",KNNImputer(n_neighbors=5,keep_empty_features=True)
                  if cfg["impute"]=="knn" else SimpleImputer(strategy="median",keep_empty_features=True))])
    cat=Pipeline([("imputa",SimpleImputer(strategy="constant",fill_value="desconocido",keep_empty_features=True)),
                  ("niveles",OneHotEncoder(handle_unknown="ignore",min_frequency=3,sparse_output=False))])
    return [("rasgos",HousingFeatures(approved,cfg["area"],cfg["flags"],historical)),
            ("pre",ColumnTransformer([("num",num,numeric_cols),("cat",cat,category_cols)],verbose_feature_names_out=False))]


class OfertaRegressor(RegressorMixin,BaseEstimator):
    def __init__(self,approved,cfg,historical=False):
        self.approved,self.cfg,self.historical=approved,cfg,historical

    def fit(self,X,y):
        c=self.cfg
        self.limits_=(float(np.min(y)),float(np.max(y)))
        self.smear_=1.
        if c["family"]=="ridge":
            est=HuberRegressor(epsilon=1.35,alpha=.0001,max_iter=1500) if c["loss"]=="huber" else Ridge(alpha=c["hp"])
        elif c["family"]=="forest":
            est=RandomForestRegressor(n_estimators=96 if self.historical else 64,max_depth=None if self.historical else 12,
                min_samples_leaf=c["hp"],max_features=1. if self.historical else .8,criterion=c["loss"],
                bootstrap=True,oob_score=True,random_state=SEED,n_jobs=-1)
        else:
            est=HistGradientBoostingRegressor(early_stopping=False,random_state=SEED)
        self.log_=c["scale"]=="log"
        target=TransformedTargetRegressor(regressor=est,func=np.log1p if self.log_ else None,
                                           inverse_func=np.expm1 if self.log_ else None)
        steps=preprocessor(self.approved,c,self.historical)
        if not self.historical:
            steps += [("var",VarianceThreshold()),("filtro",SafeFilter(c["k"]))]
        self.pipe_=Pipeline(steps+[("reg",target)]).fit(X,y)
        if c["duan"]:
            inner=clone(self).set_params(cfg={**c,"duan":False})
            residual=np.empty(len(y))
            for train,val in KFold(3,shuffle=True,random_state=SEED).split(X):
                inner.fit(X.iloc[train],np.asarray(y)[train])
                residual[val]=np.log1p(np.asarray(y)[val])-inner.raw_log(X.iloc[val])
            self.smear_=float(np.exp(residual).mean())
        return self

    def raw_log(self,X):
        features=self.pipe_[:-1].transform(X)
        return self.pipe_[-1].regressor_.predict(features)

    def inverse(self,raw):
        if self.log_:
            raw=np.expm1(np.clip(raw+np.log(self.smear_),-30,30))
        return np.clip(raw,*self.limits_) if not self.historical else raw

    def predict(self,X):
        return self.inverse(self.raw_log(X))

    def selected(self):
        steps=self.pipe_.named_steps
        names=steps["pre"].get_feature_names_out()
        if self.historical:
            return list(names)
        return list(steps["filtro"].get_feature_names_out(steps["var"].get_feature_names_out(names)))

