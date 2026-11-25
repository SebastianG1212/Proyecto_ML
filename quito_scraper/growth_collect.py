"""Adquisición incremental del corte ampliado con presupuestos y revisión dirigida."""

import argparse
import json
import logging
from contextlib import closing
from urllib.parse import urlsplit

import requests

from .cli import source_lock
from .common import canonical, config
from .crawl import SourceStop, do_run
from .growth_review import BASE_CUT, recovery_rows
from .storage import connect
from .training_import import csv_rows


def collect(c, source, pages, limit, mode, refresh=False, retry_errors=False):
    c["sectors"]["collection_margin_m"]=1000
    baseline=c["root"]/"data/training"/BASE_CUT/"auditoria/filas_origen.csv"
    retained=csv_rows(baseline)
    host=urlsplit(c["sources"][source]["base"]).hostname
    known={canonical(r["url"]) for r in retained if r["property_id"] and urlsplit(r["url"]).hostname==host}
    targets=()
    if mode=="review":
        targets=tuple(dict.fromkeys(canonical(r["url"]) for r in recovery_rows(c["root"])
            if r["decision"]!="duplicado_confirmado" and urlsplit(r["url"]).hostname==host))
        if not targets:
            return {"source":source,"status":"sin_urls_de_revision"}
        pages=0
    with source_lock(c,source),closing(connect(c,True)) as db:
        return do_run(c,db,source,mode,pages,limit,refresh,retry_errors,targets=targets,known_urls=known)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True)
    p.add_argument("--pages",required=True,type=int)
    p.add_argument("--limit",required=True,type=int)
    p.add_argument("--mode", choices=("review","pilot","growth"),required=True)
    p.add_argument("--refresh",action="store_true")
    p.add_argument("--retry-errors",action="store_true")
    args=p.parse_args()
    c=config()
    if args.source not in c["sources"] or min(args.pages,args.limit)<0 or args.limit==0:
        p.error("Fuente conocida y límite positivo de fichas requeridos.")
    if c["sectors"]["study_area"]!="main":
        p.error("La ampliación usa QUITO_AREA=main.")
    logging.basicConfig(filename=c["log_dir"]/"requests.jsonl",encoding="utf-8",level=logging.INFO,
                        format="%(message)s")
    try:
        result=collect(c,args.source,args.pages,args.limit,args.mode,args.refresh,args.retry_errors)
    except (SourceStop,ValueError,requests.RequestException) as exc:
        print(json.dumps({"source":args.source,"status":"detenida","reason":str(exc)},ensure_ascii=False))
        raise SystemExit(2) from None
    print(json.dumps(result,ensure_ascii=False))


if __name__=="__main__":
    main()
