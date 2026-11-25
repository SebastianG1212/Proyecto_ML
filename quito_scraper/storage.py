import json
import sqlite3
from datetime import datetime

from . import VERSION
from .common import LOCAL, dump, now, uid
from .privacy import redact_payload

SCHEMA = """
CREATE TABLE IF NOT EXISTS sources(source TEXT PRIMARY KEY, config TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS search_runs(run_id TEXT PRIMARY KEY, source TEXT REFERENCES sources, command TEXT,
    started TEXT NOT NULL, finished TEXT, status TEXT, settings TEXT);
CREATE TABLE IF NOT EXISTS search_queries(query_id TEXT PRIMARY KEY, source TEXT REFERENCES sources, kind TEXT, seed TEXT);
CREATE TABLE IF NOT EXISTS pages(query_id TEXT REFERENCES search_queries, url TEXT, state TEXT DEFAULT 'pending',
    run_id TEXT REFERENCES search_runs, processed_at TEXT, cards INTEGER, PRIMARY KEY(query_id,url));
CREATE TABLE IF NOT EXISTS discovered_urls(source TEXT REFERENCES sources, url TEXT, state TEXT DEFAULT 'pending',
    first_seen TEXT, last_seen TEXT, PRIMARY KEY(source,url));
CREATE TABLE IF NOT EXISTS discoveries(query_id TEXT REFERENCES search_queries, page TEXT, pos INTEGER, source TEXT,
    url TEXT, card TEXT, candidate INTEGER, reason TEXT, run_id TEXT REFERENCES search_runs,
    PRIMARY KEY(query_id,page,pos,run_id), FOREIGN KEY(source,url) REFERENCES discovered_urls);
CREATE INDEX IF NOT EXISTS idx_queue ON discovered_urls(source,state);
CREATE INDEX IF NOT EXISTS idx_discoveries_url ON discoveries(source,url,candidate);
CREATE TABLE IF NOT EXISTS listings(listing_id TEXT PRIMARY KEY, source TEXT REFERENCES sources, source_listing_id TEXT,
    canonical_url TEXT, UNIQUE(source,canonical_url));
CREATE TABLE IF NOT EXISTS listing_snapshots(internal_id TEXT PRIMARY KEY, listing_id TEXT REFERENCES listings,
    run_id TEXT REFERENCES search_runs, search_query_id TEXT REFERENCES search_queries, scraped_at_utc TEXT,
    scraped_at_local TEXT, extractor_version TEXT, content_hash TEXT, url TEXT, payload TEXT, UNIQUE(listing_id,run_id,url));
CREATE INDEX IF NOT EXISTS idx_latest ON listing_snapshots(listing_id,scraped_at_utc);
CREATE TABLE IF NOT EXISTS http_events(run_id TEXT REFERENCES search_runs, ts TEXT, url TEXT, kind TEXT, status INTEGER, detail TEXT);
CREATE TABLE IF NOT EXISTS extraction_errors(run_id TEXT REFERENCES search_runs, ts TEXT, url TEXT, kind TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS normalized(listing_id TEXT PRIMARY KEY REFERENCES listings, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS filter_decisions(listing_id TEXT REFERENCES listings, stage TEXT, outcome TEXT, reason TEXT,
    evidence TEXT, ts TEXT, version TEXT, PRIMARY KEY(listing_id,stage));
CREATE TABLE IF NOT EXISTS duplicate_candidates(left_id TEXT REFERENCES listings, right_id TEXT REFERENCES listings,
    payload TEXT, PRIMARY KEY(left_id,right_id));
CREATE TABLE IF NOT EXISTS duplicate_groups(duplicate_group_id TEXT, listing_id TEXT PRIMARY KEY REFERENCES listings,
    property_id TEXT, is_representative INTEGER, method TEXT);
CREATE TABLE IF NOT EXISTS unique_properties(property_id TEXT PRIMARY KEY, payload TEXT);
CREATE TABLE IF NOT EXISTS pair_reviews(left_id TEXT REFERENCES listings, right_id TEXT REFERENCES listings, decision TEXT,
    note TEXT, ts TEXT, PRIMARY KEY(left_id,right_id));
CREATE TABLE IF NOT EXISTS corrections(listing_id TEXT REFERENCES listings, field TEXT, value TEXT, note TEXT, ts TEXT,
    PRIMARY KEY(listing_id,field));
CREATE TABLE IF NOT EXISTS correction_basis(listing_id TEXT REFERENCES listings, field TEXT, content_hash TEXT,
    PRIMARY KEY(listing_id,field));
CREATE TABLE IF NOT EXISTS review_history(id INTEGER PRIMARY KEY, listing_id TEXT REFERENCES listings,
    internal_id TEXT REFERENCES listing_snapshots, status TEXT, fields TEXT, note TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS pauses(source TEXT PRIMARY KEY REFERENCES sources, until_utc TEXT, reason TEXT);
CREATE TABLE IF NOT EXISTS screening_overrides(source TEXT,url TEXT,run_id TEXT REFERENCES search_runs,
    reason TEXT,ts TEXT,PRIMARY KEY(source,url,run_id), FOREIGN KEY(source,url) REFERENCES discovered_urls);
"""


def connect(c, initialize=False):
    db = sqlite3.connect(c["db"], timeout=30)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA secure_delete=ON")
    if initialize:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)
        with db:
            db.executemany(
                "INSERT INTO sources VALUES(?,?) ON CONFLICT(source) DO UPDATE SET config=excluded.config",
                [(key, dump(val)) for key, val in c["sources"].items()],
            )
    return db


def rows(db, sql, args=()):
    return [dict(row) for row in db.execute(sql, args)]


def enqueue_query(db, source, kind, seed):
    key = uid(source, kind, seed)
    db.execute("INSERT OR IGNORE INTO search_queries VALUES(?,?,?,?)", (key, source, kind, seed))
    db.execute("INSERT OR IGNORE INTO pages(query_id,url) VALUES(?,?)", (key, seed))


def save_page(db, job, run_id, cards, following, branches):
    source, page, q = job["source"], job["url"], job["query_id"]
    ts = now()
    with db:
        for i, (url, card, candidate, reason) in enumerate(cards):
            card = redact_payload(dict(card))
            db.execute(
                """INSERT INTO discovered_urls VALUES(?,?,?,?,?) ON CONFLICT(source,url) DO UPDATE SET
                       last_seen=excluded.last_seen,state=CASE WHEN discovered_urls.state='screened' AND excluded.state='pending'
                       THEN 'pending' ELSE discovered_urls.state END""",
                (source, url, "pending" if candidate else "screened", ts, ts),
            )
            db.execute(
                "INSERT INTO discoveries VALUES(?,?,?,?,?,?,?,?,?)",
                (q, page, i, source, url, dump(card), int(candidate), reason, run_id),
            )
        if following:
            db.execute("INSERT OR IGNORE INTO pages(query_id,url) VALUES(?,?)", (q, following))
        for kind, seed in branches:
            enqueue_query(db, source, kind, seed)
        db.execute(
            "UPDATE pages SET state='done', run_id=?, processed_at=?, cards=? WHERE query_id=? AND url=?",
            (run_id, ts, len(cards), q, page),
        )


def save_detail(db, source, url, run_id, q, raw):
    raw = redact_payload(dict(raw))
    if source == "ac" and not raw.get("city"):
        card = db.execute(
            "SELECT card FROM discoveries WHERE source=? AND url=? ORDER BY rowid DESC LIMIT 1", (source, url)
        ).fetchone()
        if card:
            raw = {**raw, "city": json.loads(card[0]).get("city"), "city_evidence": "tarjeta de resultados"}
    canonical = raw["canonical_url"]
    listing = uid(source, canonical)
    ts = now()
    internal = uid(listing, run_id, url)
    with db:
        db.execute(
            "INSERT OR IGNORE INTO listings VALUES(?,?,?,?)",
            (listing, source, raw.get("source_listing_id"), canonical),
        )
        db.execute(
            "INSERT OR IGNORE INTO listing_snapshots VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                internal,
                listing,
                run_id,
                q,
                ts,
                datetime.fromisoformat(ts).astimezone(LOCAL).isoformat(),
                VERSION,
                uid(raw),
                url,
                dump(raw),
            ),
        )
        db.execute("UPDATE discovered_urls SET state='done' WHERE source=? AND url=?", (source, url))


def latest(db):
    sql = """SELECT s.*,l.source,u.state AS current_url_state FROM listing_snapshots s JOIN listings l USING(listing_id)
             LEFT JOIN discovered_urls u ON u.source=l.source AND u.url=s.url
             WHERE s.internal_id=(SELECT t.internal_id FROM listing_snapshots t WHERE t.listing_id=s.listing_id
             ORDER BY t.scraped_at_utc DESC,t.internal_id DESC LIMIT 1) ORDER BY s.listing_id"""
    for row in rows(db, sql):
        yield {**json.loads(row.pop("payload")), **row}
