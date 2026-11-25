import csv
import json

from quito_scraper.adapters import geo_detail, soup
from quito_scraper.audit import visible_ac
from quito_scraper.cli import main, process
from quito_scraper.common import CONTACT, clean_text, now
from quito_scraper.reviews import import_reviews
from quito_scraper.storage import enqueue_query, save_detail


def test_audit_compares_total_area_with_its_own_label(real_html):
    _, html = real_html["ac_detail.html"]
    header = visible_ac(soup(html))
    assert header["total_m2"][0] == 143
    assert header["price_usd"][0] == 135000


def test_review_applies_to_snapshot_without_overwriting_raw(project, real_html):
    c, db = project
    url, html = real_html["geo_detail.html"]
    raw = geo_detail(html, url)
    with db:
        enqueue_query(db, "geo", "sector", url)
        query = db.execute("SELECT query_id FROM search_queries").fetchone()[0]
        db.execute("INSERT INTO search_runs VALUES('run','geo','test',?,?,'completed','{}')", (now(), now()))
        db.execute("INSERT INTO discovered_urls VALUES('geo',?,'pending',?,?)", (url, now(), now()))
    save_detail(db, "geo", url, "run", query, raw)
    rec = db.execute("SELECT * FROM listing_snapshots").fetchone()
    path = c["root"] / "review.csv"
    values = {
        "listing_id": rec["listing_id"],
        "internal_id": rec["internal_id"],
        "review_status": "corregido",
        "corrected_fields": json.dumps({"price_raw": "USD 165000"}),
        "observations": "Comprobación de prueba aislada",
    }
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(values))
        w.writeheader()
        w.writerow(values)
    assert import_reviews(db, path) == 1
    assert import_reviews(db, path) == 0
    process(c, db, "validate")
    assert json.loads(db.execute("SELECT payload FROM normalized").fetchone()[0])["price_usd"] == 165000
    assert (
        json.loads(db.execute("SELECT payload FROM listing_snapshots").fetchone()[0])["price_raw"]
        == raw["price_raw"]
    )
    with db:
        db.execute(
            "INSERT INTO search_runs VALUES('later','geo','test',?,?,'completed','{}')", (now(), now())
        )
    save_detail(db, "geo", url, "later", query, {**raw, "price_raw": "170000"})
    process(c, db, "validate")
    assert json.loads(db.execute("SELECT payload FROM normalized").fetchone()[0])["price_usd"] == 170000
    with db:
        db.execute("UPDATE discovered_urls SET state='gone'")
    process(c, db, "build")
    assert (
        json.loads(db.execute("SELECT payload FROM normalized").fetchone()[0])["extraction_status"]
        == "retirada"
    )
    assert db.execute("SELECT count(*) FROM listing_snapshots").fetchone()[0] == 2


def test_signature_is_removed_before_storage():
    assert clean_text("Dos dormitorios.\nCBR.\nPersona De Ejemplo") == "Dos dormitorios."
    assert clean_text("Agente inmobiliaria: Persona De Ejemplo") is None
    assert clean_text("Área habitable: 78 m²") == "Área habitable: 78 m²"
    assert clean_text("Dos dormitorios. Persona De Ejemplo Ver datos") == "Dos dormitorios."
    assert not CONTACT.search("USD 109.000.\n1.263 metros.")


def test_disabled_source_cannot_crawl(monkeypatch, project):
    c, db = project
    monkeypatch.setenv("QUITO_ROOT", str(c["root"]))

    def no_network(*args, **kwargs):
        raise AssertionError("Una fuente deshabilitada no debe realizar solicitudes")

    monkeypatch.setattr("requests.Session.get", no_network)
    assert main(["crawl", "--source", "arriendayvende"]) == 2
    assert main(["doctor", "--offline"]) == 0
    assert main(["sources"]) == 0
    assert main(["status"]) == 0
    assert db.execute("SELECT count(*) FROM http_events").fetchone()[0] == 0
