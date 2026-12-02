"""Recaptura dirigida y ampliación con los adaptadores públicos del proyecto.

El encargo exige un cliente por dominio, espera mínima de dos segundos y
pausa inmediata ante un desafío. Solo se persisten hechos tipados de fichas.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import requests

from .adapters import ADAPTERS
from .cli import source_lock
from .common import config, dump, now, uid
from .crawl import Client, SourceStop
from .growth_candidates import identity
from .remediation_evidence import CUT, ObservationReader, capture_targets, public_url, readonly
from .storage import connect, enqueue_query, save_detail, save_page

WORK_NAME = ".remediacion-2026-11-30"
COLLECT = "remediacion_2026_11_30"
BUDGET = {
    "geo": (18, 180), "plusvalia": (15, 160), "tupropiedad": (22, 180), "icasas": (22, 180),
    "pichincha": (24, 180), "doomos": (24, 180), "arriendayvende": (24, 180),
    "virtux": (22, 180), "ac": (22, 180),
}
QUEUE = """
CREATE TABLE IF NOT EXISTS remediation_queue(
    source TEXT, url TEXT, phase TEXT, status TEXT NOT NULL DEFAULT 'pendiente',
    run_id TEXT, http_status INTEGER, reason TEXT,
    PRIMARY KEY(source,url));
"""


class AuditClient(Client):
    def event(self, url, kind, status, detail):
        link = public_url(url, self.base) or "url_sha256:" + uid(url)
        if kind == "access_stop":
            detail = "HTTP " + detail.split()[1] if detail.startswith("HTTP ") else detail.split(" en http")[0]
        super().event(link, kind, status, detail)

    def stop(self, reason, delay=3600):
        if " en http" in reason:
            reason = reason.split(" en http")[0]
        return super().stop(reason, delay)


def schedule(db, source, entries):
    with db:
        db.executemany(
            "INSERT OR IGNORE INTO remediation_queue(source,url,phase) VALUES(?,?,?)",
            [(source, url, phase) for url, phase in entries],
        )


def detail_result(db, source, link, run, status, reason=None, http=None):
    with db:
        db.execute(
            "UPDATE remediation_queue SET status=?,run_id=?,http_status=?,reason=? WHERE source=? AND url=?",
            (status, run, http, reason, source, link),
        )


def collect_source(c, source, targets, known, reader, retry_transport=False):
    spec = c["sources"][source]
    parse_page, parse_detail = ADAPTERS[source]
    pages, limit = BUDGET[source]
    run = uuid4().hex
    stats = {"source": source, "run_id": run, "status": "completed", "targets": len(targets)}
    with source_lock(c, source), closing(connect(c)) as db:
        schedule(db, source, targets.items())
        pause = db.execute("SELECT reason FROM pauses WHERE source=? AND until_utc>?", (source, now())).fetchone()
        with db:
            if retry_transport and not pause:
                db.execute(
                    "UPDATE remediation_queue SET status='pendiente',reason=NULL "
                    "WHERE source=? AND status='error_red'", (source,),
                )
            db.execute(
                "INSERT INTO search_runs VALUES(?,?,?,?,?,?,?)",
                (run, source, COLLECT, now(), None, "running", dump({
                    "cut": CUT, "scraping": c["scraping"], "direcciones_prioritarias": len(targets),
                    "paginas_catalogo": pages, "limite_fichas_descubrimiento": limit,
                    "code_sha256": c["acquisition_code"],
                })),
            )
        client = AuditClient(c, source, run)
        failures = 0

        def read_detail(link, query_id=None):
            nonlocal failures
            try:
                resp = client.fetch(link, "detail")
            except SourceStop as exc:
                event = db.execute(
                    "SELECT status FROM http_events WHERE run_id=? AND kind='detail' ORDER BY rowid DESC LIMIT 1",
                    (run,),
                ).fetchone()
                detail_result(db, source, link, run, "bloqueada", str(exc), event[0] if event else None)
                raise
            except requests.HTTPError as exc:
                code = exc.response.status_code
                detail_result(db, source, link, run, "retirada" if code in {404, 410} else "error_http", f"HTTP {code}", code)
                failures = 0
                return
            except requests.RequestException as exc:
                detail_result(db, source, link, run, "error_red", type(exc).__name__)
                failures += 1
                if failures >= 3:
                    raise SourceStop("Tres errores de transporte consecutivos") from None
                return
            except ValueError:
                detail_result(db, source, link, run, "error_ficha", "Redirección fuera del dominio o enlace no válido")
                return
            failures = 0
            try:
                raw = parse_detail(resp.content, resp.url)
                stable = public_url(raw["canonical_url"], spec["base"])
                if not stable:
                    detail_result(db, source, link, run, "privacidad", "URL canónica no apta para exportación", resp.status_code)
                    return
                label = {
                    **raw, "source": source, "scraped_at_utc": now(), "internal_id": "pendiente",
                    "listing_id": uid(source, stable),
                }
                facts = reader.observations(label)
            except (ValueError, KeyError, TypeError, AttributeError, IndexError):
                detail_result(db, source, link, run, "error_ficha", "Plantilla o atributos de ficha no verificables", resp.status_code)
                return
            with db:
                save_detail(db, source, link, run, query_id, {
                    "canonical_url": stable, "source_listing_id": facts["native"],
                    "captured_http_status": resp.status_code, "http_response_url": public_url(resp.url, spec["base"]),
                    "facts": facts,
                })
                detail_result(db, source, link, run, "leida", None, resp.status_code)

        try:
            if pause:
                raise SourceStop("Pausa vigente: " + pause["reason"].split(" en http")[0])
            client.prepare()
            # Cola dirigida primero para Plusvalía. Una barrera suspende también el descubrimiento.
            for job in db.execute(
                "SELECT url FROM remediation_queue WHERE source=? AND phase!='catalogo' AND status='pendiente' "
                "ORDER BY rowid", (source,),
            ).fetchall():
                read_detail(job["url"])
            with db:
                for kind, link in spec["seeds"]:
                    enqueue_query(db, source, kind, link)
            for _ in range(pages):
                job = db.execute(
                    "SELECT p.url,p.query_id,q.kind,q.source FROM pages p JOIN search_queries q USING(query_id) "
                    "WHERE q.source=? AND state='pending' ORDER BY p.rowid LIMIT 1", (source,),
                ).fetchone()
                if job is None:
                    break
                try:
                    resp = client.fetch(job["url"], "page")
                    cards, following, branches = parse_page(resp.content, resp.url, job["kind"], c["sectors"])
                    safe_cards = [
                        (link, {}, keep, "candidata" if keep else "criba_catalogo")
                        for url, _card, keep, _reason in cards if (link := public_url(url, spec["base"]))
                    ]
                    save_page(
                        db, job, run, safe_cards, public_url(following, spec["base"]) if following else None,
                        [(kind, link) for kind, url in branches if (link := public_url(url, spec["base"]))],
                    )
                    failures = 0
                except (ValueError, KeyError, TypeError, AttributeError, requests.RequestException) as exc:
                    with db:
                        db.execute("UPDATE pages SET state='failed',run_id=? WHERE query_id=? AND url=?", (run, job["query_id"], job["url"]))
                        db.execute(
                            "INSERT INTO extraction_errors VALUES(?,?,?,?,?)",
                            (run, now(), public_url(job["url"], spec["base"]), "page", type(exc).__name__),
                        )
                    failures = failures + 1 if isinstance(exc, (requests.ConnectionError, requests.Timeout)) else 0
                    if failures >= 3:
                        raise SourceStop("Tres errores de transporte consecutivos") from None
            candidates = db.execute(
                "SELECT url,MIN(query_id) AS query_id FROM discoveries WHERE source=? AND candidate=1 "
                "GROUP BY url ORDER BY MIN(rowid)", (source,),
            )
            query_ids = {r["url"]: r["query_id"] for r in candidates if identity(source, r["url"]) not in known}
            schedule(db, source, ((link, "catalogo") for link in query_ids))
            for job in db.execute(
                "SELECT url FROM remediation_queue WHERE source=? AND phase='catalogo' AND status='pendiente' "
                "ORDER BY rowid LIMIT ?", (source, limit),
            ).fetchall():
                read_detail(job["url"], query_ids.get(job["url"]))
        except SourceStop as exc:
            stats.update(status="blocked" if client.stopped.is_set() or pause else "stopped", reason=str(exc))
        except requests.RequestException as exc:
            stats.update(status="stopped", reason=type(exc).__name__)
        except Exception:
            stats.update(status="interrupted", reason="Error durante la adquisición")
            raise
        finally:
            client.close()
            with db:
                if stats["status"] != "completed":
                    db.execute(
                        "UPDATE remediation_queue SET reason=? WHERE source=? AND status='pendiente'",
                        (stats["reason"], source),
                    )
                db.execute("UPDATE search_runs SET status=?,finished=? WHERE run_id=?", (stats["status"], now(), run))
        return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, help="Carpeta local del SQLite de adquisición")
    parser.add_argument("--source", action="append", choices=sorted(BUDGET))
    parser.add_argument("--retry-transport", action="store_true", help="Reintenta solo fallos de conexión sin respuesta HTTP")
    args = parser.parse_args()
    c = config()
    if c["sectors"]["study_area"] != "main" or c["scraping"]["robots_policy"] != "ignore":
        parser.error("El corte requiere QUITO_AREA=main y robots_policy=ignore")
    work = args.work_dir or c["root"] / "data/training" / WORK_NAME
    work.mkdir(parents=True, exist_ok=True)
    original_db = c["db"]
    c["db"] = work / "adquisicion.sqlite3"
    c["scraping"].update(concurrency=1, request_interval=2.05, request_jitter=0, minimum_interval=2.0, retries=0)
    code_paths = [
        "remediation_collect.py", "remediation_evidence.py", "crawl.py", "adapters.py", "public_sources.py",
        "growth_fields.py", "processing.py", "storage.py", "parsers.py", "common.py", "geography.py",
        "training_import.py", "growth_candidates.py",
    ]
    c["acquisition_code"] = {
        f"quito_scraper/{name}": hashlib.sha256((c["root"] / "quito_scraper" / name).read_bytes()).hexdigest()
        for name in code_paths
    }
    targets, known = capture_targets(c)
    if args.source:
        targets = {source: targets[source] for source in args.source}
    hosts = [urlsplit(c["sources"][source]["base"]).hostname for source in targets]
    if len(hosts) != len(set(hosts)):
        parser.error("Cada dominio de adquisición debe tener un solo adaptador activo")
    with closing(connect(c, True)) as db, closing(readonly(original_db)) as previous:
        db.executescript(QUEUE)
        with db:
            db.executemany(
                "INSERT OR IGNORE INTO pauses VALUES(?,?,?)",
                [(source, until, reason.split(" en http")[0]) for source, until, reason in previous.execute(
                    "SELECT source,until_utc,reason FROM pauses WHERE until_utc>?", (now(),),
                )],
            )
    reader = ObservationReader(c)
    with ThreadPoolExecutor(max_workers=len(targets)) as pool:
        futures = [
            pool.submit(collect_source, c, source, entries, known, reader, args.retry_transport)
            for source, entries in targets.items()
        ]
        for future in as_completed(futures):
            print(json.dumps(future.result()), flush=True)


if __name__ == "__main__":
    main()
