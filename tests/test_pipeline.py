import csv
import json

import pyarrow.parquet as pq
import pytest
import requests

from quito_scraper.adapters import ADAPTERS, StructureError
from quito_scraper.crawl import Client, SourceStop, do_run, wait_seconds
from quito_scraper.dedup import deduplicate
from quito_scraper.geography import boundaries
from quito_scraper.processing import normalize, validate
from quito_scraper.reporting import report
from quito_scraper.reviews import import_reviews
from quito_scraper.storage import latest, rows


@pytest.mark.parametrize("source", ["geo", "virtux", "ac"])
def test_real_fragments(source, project, real_html):
    c, _ = project
    page, detail = ADAPTERS[source]
    u, h = real_html[source + "_page.html"]
    cards, nxt, _ = page(h, u, "sector", c["sectors"])
    assert len(cards) >= 2 and nxt and nxt != u
    u, h = real_html[source + "_detail.html"]
    raw = detail(h, u)
    assert raw["property_type_raw"].casefold() == "departamento"
    assert raw["canonical_url"] == u
    assert raw["source_listing_id"] == {"geo": "32758", "virtux": "HZ26981", "ac": "6595"}[source]
    with pytest.raises(StructureError):
        detail(b"<html><h1>sin ficha</h1></html>", u)
    with pytest.raises(StructureError):
        page(b"<main>otra plantilla</main>", u, "area", c["sectors"])


def test_pipeline_resume_and_versioning(monkeypatch, project, real_html):
    c, db = project
    u, page = real_html["geo_page.html"]
    _detail_url, body = real_html["geo_detail.html"]
    c["sources"]["geo"]["seeds"] = [["sector", u]]
    disk = ADAPTERS["geo"][0](page, u, "sector", c["sectors"])
    urls = [x[0] for x in disk[0]]
    assert len(urls) == 2
    good = boundaries(c["root"] / "config")[0]["CARCELEN"].representative_point()
    changed = [False]

    def fetch(self, url, kind):
        r = requests.Response()
        r.status_code = 200
        r.url = url
        if kind == "robots":
            r._content = b"User-agent: *\nAllow: /"
        elif kind == "page":
            r._content = page
        else:
            from bs4 import BeautifulSoup

            d = BeautifulSoup(body, "lxml")
            tag = d.select_one('script[type="application/ld+json"]')
            obj = json.loads(tag.string)
            obj.update(url=url, name="Ejemplo de prueba aislada", description="73 m² de construcción")
            obj["offers"].update(price="169000" if changed[0] else "159900")
            item = obj["offers"]["itemOffered"]
            item.update(
                geo={"latitude": good.y, "longitude": good.x},
                address={"addressLocality": "Quito"},
                containedInPlace={"name": "Carcelén"},
            )
            tag.string = json.dumps(obj)
            r._content = str(d).encode()
        return r

    monkeypatch.setattr(Client, "fetch", fetch)
    assert do_run(c, db, "geo", "crawl", 1, 1)["status"] == "completed"
    assert len(list(latest(db))) == 1
    assert do_run(c, db, "geo", "crawl", 0, 1)["status"] == "completed"
    normalize(db, c)
    validate(db, c)
    deduplicate(db, c)
    result = report(db, c)
    assert result["final"] == 2 and result["pending_pairs"] == 1
    assert len(pq.read_table(c["data_dir"] / "final/unique_properties.parquet")) == 2
    waterfall = list(csv.DictReader((c["report_dir"] / "filter_summary.csv").open(encoding="utf-8-sig")))
    assert all(int(r["removed"]) >= 0 for r in waterfall)
    assert sum(int(r["removed"]) for r in waterfall) + 2 == int(waterfall[0]["remaining"])
    assert db.execute("pragma foreign_key_check").fetchall() == []
    assert do_run(c, db, "geo", "crawl", 0, 20)["status"] == "completed"
    assert len(rows(db, "SELECT * FROM listing_snapshots")) == 2
    changed[0] = True
    do_run(c, db, "geo", "crawl", 1, 1, refresh=True)
    assert (
        len(list(latest(db))) == 2
        and len(rows(db, "SELECT DISTINCT content_hash FROM listing_snapshots")) == 3
    )
    assert db.execute("SELECT count(*) FROM search_runs WHERE finished IS NULL").fetchone()[0] == 0
    pairs = list(csv.DictReader((c["report_dir"] / "duplicate_candidates.csv").open(encoding="utf-8-sig")))
    pair = pairs[0]
    pair["review_status"] = "confirmada"
    f = c["root"] / "pair.csv"
    with f.open("w", newline="", encoding="utf-8") as out:
        w = csv.DictWriter(out, fieldnames=list(pair))
        w.writeheader()
        w.writerow(pair)
    assert import_reviews(db, f, True) == 1
    assert import_reviews(db, f, True) == 0
    normalize(db, c)
    validate(db, c)
    deduplicate(db, c)
    result = report(db, c)
    assert result["final"] == 1
    final = json.loads(db.execute("SELECT payload FROM unique_properties").fetchone()[0])
    assert sorted(json.loads(final["source_prices_json"]).values()) == [159900, 169000]


def test_network_retry_and_access_stop(monkeypatch, project):
    c, db = project
    from quito_scraper.common import now

    db.execute("INSERT INTO search_runs VALUES('r','geo','test',?,NULL,'running','{}')", (now(),))
    db.commit()
    events = iter([requests.Timeout(), 503, 200, 429])

    def mock(self, url, **kwargs):
        e = next(events)
        if isinstance(e, Exception):
            raise e
        r = requests.Response()
        r.status_code = e
        r.url = url
        r._content = b"ok"
        r.headers["Retry-After"] = "1" if e == 429 else "0"
        return r

    monkeypatch.setattr(requests.Session, "get", mock)
    monkeypatch.setattr("quito_scraper.crawl.time.sleep", lambda _: None)
    client = Client(c, "geo", "r")
    url = c["sources"]["geo"]["base"] + "/"
    assert client.fetch(url, "detail").status_code == 200
    with pytest.raises(SourceStop):
        client.fetch(url, "detail")
    assert db.execute("SELECT count(*) FROM pauses").fetchone()[0] == 1
    assert wait_seconds("50") == 50
    assert wait_seconds("invalid") == 0
    client.close()


def test_hard_interrupt_leaves_pending(monkeypatch, project, real_html):
    c, db = project
    monkeypatch.setattr(Client, "prepare", lambda self: None)

    def stop(*args):
        raise KeyboardInterrupt()

    monkeypatch.setattr(Client, "fetch", stop)
    with pytest.raises(KeyboardInterrupt):
        do_run(c, db, "geo", "discover", 1, 0)
    assert db.execute("SELECT count(*) FROM pages WHERE state='pending'").fetchone()[0] > 0
    assert db.execute("SELECT status FROM search_runs").fetchone()[0] == "interrupted"
