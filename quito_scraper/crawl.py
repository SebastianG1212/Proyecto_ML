import json
import logging
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit
from uuid import uuid4

import requests
from protego import Protego

from .adapters import ADAPTERS, StructureError
from .common import canonical, dump, now, sectors_in
from .geography import northern_claim
from .sitemaps import discover_sitemaps
from .storage import connect, enqueue_query, rows, save_detail, save_page


class SourceStop(RuntimeError):
    """La fuente exige suspender el trabajo."""


def wait_seconds(value):
    if not value:
        return 0
    try:
        return max(0, int(value))
    except ValueError:
        try:
            return max(0, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return 0


class Client:
    def __init__(self, c, source, run):
        self.c, self.source, self.run = c, source, run
        self.cfg = c["scraping"]
        self.base = c["sources"][source]["base"]
        self.agent = self.cfg["user_agent"]
        self.local = threading.local()
        self.lock = threading.Lock()
        self.sessions = []
        self.next = 0.0
        self.delay = self.cfg["request_interval"]
        self.stopped = threading.Event()
        self.robots = None
        self.robots_policy = self.cfg.get("robots_policy", "enforce")
        self.sitemaps = []

    def event(self, url, kind, status, detail):
        ts = now()
        with closing(connect(self.c)) as db, db:
            db.execute(
                "INSERT INTO http_events VALUES(?,?,?,?,?,?)", (self.run, ts, url, kind, status, detail)
            )
        logging.getLogger(__name__).info(
            dump(
                {
                    "ts": ts,
                    "run": self.run,
                    "source": self.source,
                    "url": url,
                    "kind": kind,
                    "status": status,
                    "detail": detail,
                }
            )
        )

    def stop(self, reason, delay=3600):
        self.stopped.set()
        self.event(self.base,"access_stop",None,reason)
        until = (datetime.now(UTC) + timedelta(seconds=delay)).isoformat()
        with closing(connect(self.c)) as db, db:
            db.execute("INSERT OR REPLACE INTO pauses VALUES(?,?,?)", (self.source, until, reason))
        raise SourceStop(reason)

    def prepare(self):
        r = self.fetch(self.base + "/robots.txt", "robots")
        response_is_html = b"<html" in r.content[:2000].lower()
        if response_is_html and r.status_code == 200 and self.robots_policy == "enforce":
            self.stop("robots.txt devolvió una página HTML inesperada")
        self.robots = Protego.parse(r.text if r.status_code == 200 and not response_is_html else "")
        self.sitemaps = list(dict.fromkeys(self.robots.sitemaps))
        self.delay = max(self.delay, self.robots.crawl_delay(self.agent) or 0)
        metadata = {
            "policy": self.robots_policy,
            "sitemaps": self.sitemaps,
            "available": r.status_code == 200 and not response_is_html,
        }
        self.event(r.url, "robots_summary", r.status_code, dump(metadata))

    def fetch(self, url, kind, redirects=0):
        canonical(url, self.base)
        if kind != "robots" and self.robots is not None and not self.robots.can_fetch(url, self.agent):
            self.event(url, "robots_disallowed", None, self.robots_policy)
            if self.robots_policy == "enforce":
                raise SourceStop("Ruta excluida por robots.txt: " + url)
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
            self.local.session.headers["User-Agent"] = self.agent
            self.sessions.append(self.local.session)
        for attempt in range(self.cfg["retries"] + 1):
            with self.lock:
                time.sleep(max(0, self.next - time.monotonic()))
                if self.stopped.is_set():
                    raise SourceStop("Fuente detenida")
                jitter = self.cfg.get("request_jitter", 0)
                floor = self.cfg.get("minimum_interval", 0)
                robot_delay = (self.robots.crawl_delay(self.agent) or 0) if self.robots else 0
                self.next = time.monotonic() + max(floor, robot_delay, self.delay * random.uniform(1-jitter,1+jitter))
            try:
                r = self.local.session.get(url, timeout=self.cfg["timeout"], allow_redirects=False)
            except (requests.ConnectionError, requests.Timeout) as exc:
                self.event(url, kind, None, type(exc).__name__)
                if attempt >= self.cfg["retries"]:
                    raise
                time.sleep(2 ** (attempt + 1))
                continue
            self.event(url, kind, r.status_code, None)
            after = wait_seconds(r.headers.get("Retry-After"))
            challenge = r.headers.get("cf-mitigated") == "challenge" or any(
                x in r.content[:18000].lower()
                for x in (b"<title>just a moment",b"<title>one moment",b"<title>captcha",b"cf-chl-opt",b"<title>access denied")
            )
            if challenge:
                self.stop(f"Desafío de acceso en {url}", max(after,3600))
            if r.status_code == 429 and 0 < after <= 30 and attempt < min(self.cfg["retries"],2):
                time.sleep(max(2**(attempt+1),after))
                continue
            if r.status_code in (401, 403, 429) or (r.status_code == 503 and after):
                self.stop(f"HTTP {r.status_code} en {url}", max(after, 3600))
            if r.is_redirect:
                route=urlsplit(r.headers.get("Location","")).path.casefold()
                if any(s in route for s in ("/login","/signin","/account-verification","/paywall","/captcha")):
                    self.stop("La ficha redirige a una barrera de acceso")
                if redirects >= 4:
                    raise StructureError("Bucle de redirección")
                return self.fetch(canonical(r.headers["Location"], url), kind, redirects + 1)
            if r.status_code in (500, 502, 503, 504) and attempt < self.cfg["retries"]:
                time.sleep(max(2 ** (attempt + 1), after))
                continue
            if not (kind == "robots" and r.status_code == 404):
                r.raise_for_status()
            return r

    def close(self):
        for session in self.sessions:
            session.close()


def do_run(c, db, source, cmd, pages=None, limit=None, refresh=False, retry_errors=False, targets=(), known_urls=()):
    cfg = c["sources"][source]
    if not cfg.get("enabled") or source not in ADAPTERS:
        raise ValueError(f"{source} deshabilitada: {cfg['status']}")
    pause = db.execute("SELECT * FROM pauses WHERE source=? AND until_utc>?", (source, now())).fetchone()
    if pause:
        raise SourceStop(f"{pause['reason']} (hasta {pause['until_utc']})")
    run = uuid4().hex
    parse_page, parse_detail = ADAPTERS[source]
    with db:
        db.execute(
            "UPDATE search_runs SET status='interrupted',finished=? WHERE source=? AND status='running'",
            (now(), source),
        )
        db.execute(
            "INSERT INTO search_runs VALUES(?,?,?,?,?,?,?)",
            (
                run,
                source,
                cmd,
                now(),
                None,
                "running",
                dump(
                    {
                        "pages": pages,
                        "limit": limit,
                        "refresh": refresh,
                        "retry_errors": retry_errors,
                        "targets": len(targets),
                        "seeds": cfg["seeds"],
                        "scraping": c["scraping"],
                    }
                ),
            ),
        )
        for kind, url in (() if targets else cfg["seeds"]):
            if (
                kind == "sector"
                and c["sectors"]["study_area"] == "secondary"
                and not sectors_in(url, c["sectors"], c["sectors"]["secondary"])
            ):
                continue
            enqueue_query(db, source, kind, canonical(url, cfg["base"]))
        if (refresh or retry_errors) and not targets:
            states = "('done','failed','gone')" if refresh else "('failed')"
            db.execute(
                f"UPDATE pages SET state='pending' WHERE state IN {states} AND query_id IN (SELECT query_id FROM search_queries WHERE source=?)",
                (source,),
            )
            db.execute(
                f"UPDATE discovered_urls SET state='pending' WHERE state IN {states} AND source=?", (source,)
            )
    client = Client(c, source, run)
    status = "completed"
    count = errors = 0

    def error(url, kind, exc):
        nonlocal errors
        errors += 1
        db.execute("INSERT INTO extraction_errors VALUES(?,?,?,?,?)", (run, now(), url, kind, str(exc)[:600]))

    try:
        client.prepare()
        if pages != 0 and not targets and cfg.get("sitemap"):
            discover_sitemaps(client, db, run, cfg["sitemap"])
        while pages is None or count < pages:
            job = db.execute(
                    """SELECT p.url,p.query_id,q.kind,q.source FROM pages p JOIN search_queries q USING(query_id)
             WHERE q.source=? AND state='pending' AND q.kind!='sitemap' ORDER BY CASE q.kind WHEN 'sector' THEN 0 WHEN 'directory' THEN 1
             WHEN 'area' THEN 2 ELSE 3 END,p.rowid LIMIT 1""",
                (source,),
            ).fetchone()
            if not job:
                break
            try:
                resp = client.fetch(job["url"], "page")
                save_page(db, job, run, *parse_page(resp.content, resp.url, job["kind"], c["sectors"]))
            except (ValueError, requests.RequestException) as exc:
                with db:
                    error(job["url"], "page", exc)
                    db.execute(
                        "UPDATE pages SET state='failed',run_id=? WHERE query_id=? AND url=?",
                        (run, job["query_id"], job["url"]),
                    )
            count += 1
        if cmd != "discover":
            if source == "geo" and not targets and c["sectors"]["study_area"] == "main":
                with db:
                    for row in rows(
                        db,
                        """SELECT u.url,d.card FROM discovered_urls u JOIN discoveries d
                        ON u.source=d.source AND u.url=d.url WHERE u.source=? AND u.state='screened'""",
                        (source,),
                    ):
                        if northern_claim(json.loads(row["card"]).get("title"), c["sectors"]):
                            db.execute(
                                "INSERT OR IGNORE INTO screening_overrides VALUES(?,?,?,?,?)",
                                (
                                    source,
                                    row["url"],
                                    run,
                                    "Sector norte explícito en título en conflicto con pin de tarjeta",
                                    now(),
                                ),
                            )
                            db.execute(
                                "UPDATE discovered_urls SET state='pending' WHERE source=? AND url=?",
                                (source, row["url"]),
                            )
            jobs = rows(
                db,
                """SELECT u.url,(SELECT query_id FROM discoveries d WHERE
                d.source=u.source AND d.url=u.url ORDER BY candidate DESC,d.rowid LIMIT 1) AS q FROM discovered_urls u
                WHERE u.source=? AND state='pending' ORDER BY u.rowid""",
                (source,),
            )
            if targets:
                wanted=list(dict.fromkeys(canonical(u,cfg["base"]) for u in targets))
                with db:
                    db.executemany(
                        "INSERT INTO discovered_urls VALUES(?,?,'pending',?,?) ON CONFLICT(source,url) DO UPDATE SET state='pending'",
                        [(source,u,now(),now()) for u in wanted],
                    )
                jobs=[{"url":u,"q":None} for u in wanted]
            elif known_urls:
                known=set(known_urls)
                jobs.sort(key=lambda row: row["url"] in known)
            if limit is not None:
                jobs=jobs[:limit]

            def detail(job):
                try:
                    r = client.fetch(job["url"], "detail")
                    return parse_detail(r.content, r.url), None
                except (ValueError, requests.RequestException) as exc:
                    return None, exc

            workers = 1
            with ThreadPoolExecutor(workers) as pool:
                for off in range(0, len(jobs), workers):
                    batch = jobs[off : off + workers]
                    for job, (raw, exc) in zip(batch, pool.map(detail, batch)):
                        if exc:
                            with db:
                                error(job["url"], "detail", exc)
                                response = getattr(exc, "response", None)
                                state = (
                                    "gone"
                                    if response is not None and response.status_code in (404, 410)
                                    else "failed"
                                )
                                db.execute(
                                    "UPDATE discovered_urls SET state=? WHERE source=? AND url=?",
                                    (state, source, job["url"]),
                                )
                        else:
                            save_detail(db, source, job["url"], run, job["q"], raw)
        if errors:
            status = "with_errors"
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else (
            "blocked" if client.stopped.is_set() else "stopped"
        )
        with db:
            error(cfg["base"], "run", exc)
        raise
    finally:
        client.close()
        with db:
            db.execute("UPDATE search_runs SET finished=?,status=? WHERE run_id=?", (now(), status, run))
    return {"source": source, "run_id": run, "status": status, "pages": count, "errors": errors}
