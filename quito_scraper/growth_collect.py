"""Adquisición incremental del corte ampliado con presupuestos y revisión dirigida."""

import argparse
import json
import logging
from contextlib import closing, contextmanager
from urllib.parse import urlsplit
from uuid import uuid4

import requests
from filelock import FileLock, Timeout

from .cli import source_lock
from .common import canonical, config, dump, now
from .crawl import Client, SourceStop, do_run
from .growth_review import BASE_CUT, recovery_rows
from .storage import connect, rows
from .training_import import csv_rows


@contextmanager
def acquisition_slot(c):
    for index in range(3):
        lock = FileLock(c["data_dir"] / f"adquisicion-{index}.lock", timeout=0)
        try:
            lock.acquire()
        except Timeout:
            continue
        try:
            yield
        finally:
            lock.release()
        return
    raise ValueError("Ya hay tres dominios con adquisición activa.")


def probe(c, db, source):
    spec = c["sources"][source]
    url = spec.get("audit_url", spec["base"] + "/")
    pause = next(
        iter(rows(db, "SELECT reason FROM pauses WHERE source=? AND until_utc>?", (source, now()))), None
    )
    if pause:
        return {"source": source, "status": "blocked", "reason": pause["reason"]}
    run = uuid4().hex
    with db:
        db.execute(
            "INSERT INTO search_runs VALUES(?,?,'probe',?,NULL,'running',?)",
            (run, source, now(), dump({"url": url, "pages": 1, "limit": 0})),
        )
    client = Client(c, source, run)
    result = {"source": source, "run_id": run, "status": "interrupted"}
    try:
        client.prepare()
        response = client.fetch(url, "probe_catalog")
        result.update(status="completed", http=response.status_code)
    except (SourceStop, ValueError, requests.RequestException) as exc:
        result.update(status="blocked" if client.stopped.is_set() else "stopped", reason=str(exc))
    finally:
        client.close()
        with db:
            db.execute(
                "UPDATE search_runs SET status=?,finished=? WHERE run_id=?", (result["status"], now(), run)
            )
    return result


def collect(c, source, pages, limit, mode, refresh=False, retry_errors=False):
    c["sectors"]["collection_margin_m"] = 1000
    baseline = c["root"] / "data/training" / BASE_CUT / "auditoria/filas_origen.csv"
    retained = csv_rows(baseline)
    host = urlsplit(c["sources"][source]["base"]).hostname
    known = {
        canonical(r["url"]) for r in retained if r["property_id"] and urlsplit(r["url"]).hostname == host
    }
    targets = ()
    with acquisition_slot(c), source_lock(c, source), closing(connect(c, True)) as db:
        if mode == "probe":
            return probe(c, db, source)
        known.update(
            canonical(r["url"])
            for r in rows(
                db,
                "SELECT s.url FROM listing_snapshots s JOIN search_runs r USING(run_id) "
                "WHERE r.source=? AND r.command IN ('pilot','growth','review')",
                (source,),
            )
        )
        if mode == "review":
            visited = {
                canonical(r["url"])
                for r in rows(
                    db,
                    "SELECT e.url FROM http_events e JOIN search_runs r USING(run_id) "
                    "WHERE r.source=? AND r.command IN ('pilot','growth','review') AND e.kind='detail' "
                    "AND (e.status BETWEEN 200 AND 299 OR e.status IN (404,410))",
                    (source,),
                )
            }
            targets = tuple(
                dict.fromkeys(
                    canonical(r["url"])
                    for r in recovery_rows(c["root"])
                    if r["decision"] != "duplicado_confirmado"
                    and urlsplit(r["url"]).hostname == host
                    and canonical(r["url"]) not in visited
                )
            )
            if not targets:
                return {"source": source, "status": "sin_urls_de_revision"}
            pages = 0
        return do_run(
            c, db, source, mode, pages, limit, refresh, retry_errors, targets=targets, known_urls=known
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--pages", required=True, type=int)
    p.add_argument("--limit", required=True, type=int)
    p.add_argument("--mode", choices=("review", "pilot", "growth", "probe"), required=True)
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--retry-errors", action="store_true")
    args = p.parse_args()
    c = config()
    if (
        args.source not in c["sources"]
        or min(args.pages, args.limit) < 0
        or (args.limit == 0 and args.mode != "probe")
    ):
        p.error("Fuente conocida y límite positivo de fichas requeridos.")
    if c["sectors"]["study_area"] != "main":
        p.error("La ampliación usa QUITO_AREA=main.")
    logging.basicConfig(
        filename=c["log_dir"] / "requests.jsonl", encoding="utf-8", level=logging.INFO, format="%(message)s"
    )
    try:
        result = collect(c, args.source, args.pages, args.limit, args.mode, args.refresh, args.retry_errors)
    except (SourceStop, Timeout, ValueError, requests.RequestException) as exc:
        print(
            json.dumps({"source": args.source, "status": "detenida", "reason": str(exc)}, ensure_ascii=False)
        )
        raise SystemExit(2) from None
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
