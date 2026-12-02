"""Auditoría de solo lectura del corte académico. Ejecutar con el Python del proyecto."""

import hashlib
import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd
from rapidfuzz.fuzz import token_sort_ratio
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quito_scraper.common import canonical, config, fold
from quito_scraper.growth_candidates import identity
from quito_scraper.parsers import classify, price
from quito_scraper.training_import import METRES_PER_DEGREE, Territory, original_slug

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--inventario", action="store_true", help="Omite las referencias predictivas")
parser.add_argument("--densidad-corte", type=Path, help="Describe precio por metraje observado solo en train")
args = parser.parse_args()
if args.densidad_corte:
    observed = pd.read_parquet(
        args.densidad_corte / "viviendas_limpias.parquet",
        columns=["price_usd", "construction_m2", "total_m2", "split"],
        filters=[("split", "=", "train")],
    )
    result = {}
    for label, area in (("construido", "construction_m2"), ("total", "total_m2")):
        ratio = observed["price_usd"].div(observed[area].where(observed[area].gt(0))).dropna()
        result[label] = {
            "n": len(ratio),
            "p25_mediana_p75_usd_por_m2": [round(v, 4) for v in ratio.quantile([.25, .5, .75])] if len(ratio) else [],
        }
    print(json.dumps(result))
    raise SystemExit(0)

CUT = ROOT / "data/training/2026-11-25-ampliado"
cfg = config(ROOT)
territory = Territory(cfg)
master = pd.read_csv(CUT / "viviendas_limpias.csv")
train = master.loc[master.split.eq("train")].copy()
history = pd.read_csv(CUT / "price_history.csv")
ledger = pd.read_csv(CUT / "auditoria/filas_origen.csv")
manifest = json.loads((CUT / "manifest.json").read_text("utf-8"))


def counts(series):
    return series.value_counts(dropna=False).to_string()


def crossing(frame, col):
    return int(frame.groupby(col).split.nunique().gt(1).sum())


def near_pairs(frame):
    """Criba con metraje de igual definición y tolerancias simétricas. No confirma identidad."""
    pairs = []
    for _, part in frame.dropna(subset=["latitude", "longitude", "bedrooms"]).groupby(["property_type", "bedrooms"]):
        records = list(part.sort_values("latitude").itertuples())
        for i, a in enumerate(records):
            for b in records[i + 1:]:
                dy = (b.latitude - a.latitude) * METRES_PER_DEGREE
                if dy > 50:
                    break
                dx = (b.longitude - a.longitude) * 111319
                if np.hypot(dx, dy) > 50 or abs(a.price_usd - b.price_usd) > .05 * max(a.price_usd, b.price_usd):
                    continue
                if not any(pd.notna(u) and pd.notna(v) and abs(u-v) <= .03 * max(u,v)
                           for u,v in [(a.construction_m2,b.construction_m2),(a.total_m2,b.total_m2)]):
                    continue
                if any(pd.notna(u) and pd.notna(v) and u != v for u,v in
                       [(a.unit_floor,b.unit_floor),(a.full_bathrooms,b.full_bathrooms),(a.parking_spaces,b.parking_spaces)]):
                    continue
                pairs.append((a.split, b.split, a.source != b.source, a.property_id, b.property_id))
    return pd.DataFrame(pairs, columns=["a","b","different_source","left","right"])


def grouped_reference(frame):
    """Dos referencias descriptivas fuera de pliegue. Ningún ajuste ni evaluación sobre test."""
    x = frame.assign(area=frame.construction_m2.fillna(frame.total_m2),
                     basis=np.where(frame.construction_m2.notna(), "construida", "global"))
    rng = np.random.default_rng(20261125)
    groups = rng.permutation(sorted(x.split_group.unique()))
    folds = x.split_group.map({g: i % 5 for i,g in enumerate(groups)})
    output = []
    for k in range(5):
        fit, val = x.loc[folds.ne(k)].copy(), x.loc[folds.eq(k)].copy()
        estimate = []
        for unit in val.itertuples():
            peers = fit[fit.property_type.eq(unit.property_type) & fit.basis.eq(unit.basis)]
            local = peers[peers.sector.eq(unit.sector)]
            pool = local if len(local) >= 7 else peers
            nearest = np.log(pool.area / unit.area).abs().nsmallest(7).index
            estimate.append(pool.loc[nearest, "price_usd"].median())
        output.append(pd.DataFrame({"real":val.price_usd,"mediana":fit.price_usd.median(),"comparable":estimate}))
    oof = pd.concat(output)
    assert len(oof) == len(frame) and oof.notna().all().all()
    for col in ["mediana","comparable"]:
        ape = oof[col].sub(oof.real).abs().div(oof.real)
        print(col, "n, MAPE %, MdAPE %, aciertos dentro de 5 %", len(ape), *(round(100*v,2) for v in [ape.mean(),ape.median(),ape.le(.05).mean()]))


print("FORMA", master.shape, counts(master.split), counts(master.property_type), sep="\n")
print("HUELLAS ERRÓNEAS", [p for p,h in manifest["outputs_sha256"].items() if hashlib.sha256((CUT/p).read_bytes()).hexdigest()!=h])
print("NULOS % (todas las columnas)")
for pct, fields in master.isna().mean().mul(100).round(2).groupby(lambda k: round(100*master[k].isna().mean(),2)):
    print(pct, ", ".join(fields.index))
print("SECTORES Y PARROQUIAS",counts(master.sector),counts(master.parish),sep="\n")
for col in ["sector","parish"]:
    print("VARIANTES",col,master.groupby(master[col].dropna().map(fold))[col].nunique().gt(1).sum())
pins = master.dropna(subset=["latitude","longitude"])
south = (territory.cut - pins.latitude) * METRES_PER_DEGREE
points = [Point(x,y) for x,y in zip(pins.longitude,pins.latitude)]
without = master[master.latitude.isna()]
print("GEO",counts(master.geo_band),counts(master.geo_basis),sep="\n")
print("pines, fuera polígono, >1km, etiquetas contradictorias, max sur, sin pin sin parroquia completamente norte",
      len(pins),sum(not territory.urban.covers(p) for p in points),int(south.gt(1000).sum()),
      int((south.gt(0)!=pins.geo_band.eq("franja_sur")).sum()),round(south.max(),2),
      sum(fold(s) not in territory.by_name or territory.by_name[fold(s)].bounds[1] <= territory.cut for s in without.parish.fillna("")))
print("COBERTURA",counts(master.source),counts(master.capture_date),counts(master.price_currency),sep="\n")
print("INVENTARIO ORIGEN",counts(ledger.input_file),counts(history.evidence),sep="\n")
snap = ROOT / manifest["sqlite"]
with sqlite3.connect(snap.resolve().as_uri()+"?mode=ro",uri=True) as db:
    raw = pd.read_sql_query("SELECT s.internal_id,l.canonical_url,l.source,s.scraped_at_utc,s.payload FROM listing_snapshots s JOIN listings l USING(listing_id)",db)
rows = []
for r in raw.itertuples():
    p = json.loads(r.payload)
    kind, op = classify(p.get("property_type_raw"),p.get("operation_raw"),p.get("title"),p.get("description"))
    val = price(p.get("price_raw"),p.get("price_currency"))[0]
    if not p.get("retired") and not p.get("multiple_offers"):
        rows.append((canonical(r.canonical_url),r.source,r.scraped_at_utc[:10],kind,op,val))
own = pd.DataFrame(rows,columns=["canonical_url","source","capture_date","property_type","operation","price_usd"])
fields = ["canonical_url","source","capture_date","property_type","price_usd"]
matched = master.merge(own[own.operation.eq("venta")][fields].drop_duplicates(),on=fields,how="left",indicator=True)
print("CAPTURA PROPIA COINCIDENTE URL/PORTAL/DÍA/TIPO/VENTA/PRECIO",pd.crosstab(matched.source,matched._merge).to_string())
print("RESUMEN NORTE x CAPTURA",pd.crosstab(matched.geo_band,matched._merge).to_string())
json_rows = []
for line in (ROOT/"data/imports/2026-11-25/verificacion_geo.jsonl").read_text("utf8").splitlines():
    record = json.loads(line)
    if record["estado"] == "verificado" and (p := record.get("raw")):
        kind,op = classify(p.get("property_type_raw"),p.get("operation_raw"),p.get("title"),p.get("description"))
        if op == "venta" and not p.get("multiple_offers") and not p.get("retired"):
            json_rows.append((canonical(record["url"]),"geo",record["observado_utc"][:10],kind,price(p.get("price_raw"),p.get("price_currency"))[0]))
extra = matched.loc[matched._merge.eq("left_only")].merge(pd.DataFrame(json_rows,columns=fields).drop_duplicates(),on=fields)
print("FICHAS JSONL adicionales (mismo día/enlace/tipo/precio)",len(extra),extra.geo_band.value_counts().to_dict())
print("EVIDENCIA DEL PRECIO HISTÓRICO EXACTO",master.merge(history.assign(capture_date=history.capture_at.str[:10]).rename(columns={"url":"canonical_url"}),on=["canonical_url","property_id","price_usd","capture_date"]).groupby("evidence").property_id.nunique().to_string())
print("EMBUDO",pd.read_csv(CUT/"auditoria/embudo.csv").to_string(index=False),sep="\n")
keys = [identity(s,u) for s,u in zip(master.source,master.canonical_url)]
print("DUP ID, URL, ID PORTAL; GRUPOS CRUZADOS",master.property_id.duplicated().sum(),master.canonical_url.duplicated().sum(),pd.Series(keys).duplicated().sum(),crossing(master,"split_group"))
matrices = pd.concat([pd.read_csv(CUT/f"{s}.csv").assign(split=s) for s in master.split.unique()])
vectors = matrices.drop(columns=["price_usd","split"])
print("VECTOR X columnas, repeticiones, cruces",len(vectors.columns),vectors.duplicated().sum(),crossing(matrices.assign(h=pd.util.hash_pandas_object(vectors,index=False)),"h"))
pairs = near_pairs(master)
print("PARES CRIBA",len(pairs),"entre fuentes",pairs.different_source.sum(),"entre splits",pairs.a.ne(pairs.b).sum(),"train-test",((pairs.a.eq("train")&pairs.b.eq("test"))|(pairs.b.eq("train")&pairs.a.eq("test"))).sum())
print("PARES POR PARTICIÓN",pairs.apply(lambda r:"/".join(sorted([r.a,r.b])),axis=1).value_counts().to_string())
print("PARES REGISTRADOS",counts(pd.read_csv(CUT/"auditoria/pares.csv").decision))
partition = master.set_index("property_id").split
for folder in (CUT.parent/"2026-11-25",CUT):
    edges = pd.read_csv(folder/"auditoria/pares.csv")
    left,right = edges.left_property_id.map(partition),edges.right_property_id.map(partition)
    print("CRUCES ENTRE EXTREMOS PUBLICADOS",folder.name,edges.loc[left.notna()&right.notna()&left.ne(right)].decision.value_counts().to_dict())
# Segunda criba independiente del pin y del precio. Usa títulos recuperables sin exportar texto.
titles = raw.sort_values("scraped_at_utc").drop_duplicates("canonical_url",keep="last").set_index("canonical_url").payload.map(lambda p:json.loads(p).get("title"))
heading = master.canonical_url.map(titles).fillna(master.canonical_url.map(original_slug)).map(fold)
screen = master.assign(heading=heading)
screen = screen[screen.heading.str.split().str.len().ge(5)]
matches = []
for _, part in screen.groupby(["property_type","bedrooms","parish"]):
    records=list(part.itertuples())
    for i,a in enumerate(records):
        for b in records[i+1:]:
            if not any(pd.notna(u) and pd.notna(v) and abs(u-v)<=.03*max(u,v) for u,v in [(a.construction_m2,b.construction_m2),(a.total_m2,b.total_m2)]):
                continue
            if token_sort_ratio(a.heading,b.heading)>=90:
                matches.append((a.split,b.split,a.source!=b.source))
text_pairs=pd.DataFrame(matches,columns=["a","b","different_source"])
print("CRIBA TEXTUAL",len(text_pairs),"entre fuentes",text_pairs.different_source.sum(),"entre splits",text_pairs.a.ne(text_pairs.b).sum(),
      "train-test",((text_pairs.a.eq("train")&text_pairs.b.eq("test"))|(text_pairs.b.eq("train")&text_pairs.a.eq("test"))).sum())
slugs = master.canonical_url.map(lambda u:unquote(urlsplit(u).path).replace("-"," "))
for label, patt in {"operación ambigua":r"\b(?:arriendo|alquiler|renta)\b","terreno":r"\bterrenos?\b"}.items():
    print("SEÑALES EN URL",label,int(slugs.str.contains(patt,case=False,regex=True).sum()))
print("ZONA EXCLUIDA en sector/parroquia o en slug",
      sum(territory.excluded_text(s,str(p)) for s,p in zip(master.sector,master.parish)),
      sum(territory.excluded_text("",t) for t in slugs))
contact = r"(?i)[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?:\+593|(?<!\d)09)(?:[ .()-]*\d){8,9}(?!\d)|\b(?:whatsapp|mailto:|tel:|asesor\s*:|agente\s*:)"
markup = r"(?i)<(?:html|body|script|div|form|a)(?:\s|>)"
strings = master.select_dtypes(exclude="number").astype("string")
strings["canonical_url"] = master.canonical_url.map(unquote)
for label,patt in [("CONTACTO",contact),("HTML",markup)]:
    hits = strings.apply(lambda s:s.str.contains(patt,regex=True,na=False))
    print(label,"filas y columnas",int(hits.any(axis=1).sum()),hits.sum().loc[lambda v:v.gt(0)].to_dict())
print("CEROS",master[["price_usd","construction_m2","total_m2","land_m2","bedrooms","full_bathrooms","half_bathrooms","age_years","parking_spaces","hoa_monthly_usd"]].eq(0).sum().to_dict())
print("FALTANTES entre nuevas o a estrenar",master.loc[master.property_condition.isin(["a estrenar","nueva"]),"age_years"].isna().value_counts().to_dict())
print("EDAD 0: ESTADO",counts(master.loc[master.age_years.eq(0),"property_condition"]))
print("NUMÉRICO", "doble área desconocida",int(master[["construction_m2","total_m2"]].isna().all(axis=1).sum()),
      "construida > total +5 %",int(master.construction_m2.gt(1.05*master.total_m2).sum()))
print("FLAGS",counts(master.quality_flags.map(json.loads).explode().dropna()))
print("FUERA DE UMBRALES", "precio",int((~master.price_usd.between(*cfg["validation"]["price_range"])).sum()),
      "area",int(((master[["construction_m2","total_m2","land_m2"]]>5000) | (master[["construction_m2","total_m2","land_m2"]]<10)).any(axis=1).sum()))
for label,series in {"USD":train.price_usd,"USD/m² construido":train.price_usd/train.construction_m2,"USD/m² global":train.price_usd/train.total_m2}.items():
    print("TRAIN",label,int(series.notna().sum()),series.quantile([0,.25,.5,.75,.99,1]).round(2).to_dict(), "asimetría",round(series.skew(),2))
print("TRAIN asimetría log1p",round(np.log1p(train.price_usd).skew(),2))
for a,b in [("total_m2","construction_m2"),("age_years","construction_year"),("bedrooms","full_bathrooms")]:
    obs=train[[a,b]].dropna()
    print("PEARSON train",a,b,len(obs),round(obs.corr().iloc[0,1],4))
cols=["total_m2","construction_m2","bedrooms","full_bathrooms","parking_spaces","age_years"]
cc=train[cols].dropna()
print("VIF train (casos completos)",len(cc),dict(zip(cols,np.linalg.inv(cc.corr().to_numpy()).diagonal().round(2))))
if not args.inventario:
    grouped_reference(train)
    print("REFERENCIAS EN TRAIN CON PRECIO CORROBORADO Y NORTE ESTRICTO")
    ids = set(matched.loc[matched._merge.eq("both"),"property_id"]) | set(extra.property_id)
    grouped_reference(train[train.property_id.isin(ids) & train.geo_band.eq("norte")])
