import json

from quito_scraper.common import dump
from quito_scraper.dedup import compare, deduplicate
from quito_scraper.processing import normalize_one
from quito_scraper.storage import rows


def record(key, source, project, **changes):
    c, db = project
    raw = {
        "listing_id": key,
        "source": source,
        "source_listing_id": key,
        "canonical_url": f"https://example.invalid/{key}",
        "url": f"https://example.invalid/{key}",
        "title": "Departamento en venta sector Carcelén",
        "description": "Departamento con terraza, patio privado y dos parqueaderos.",
        "property_type_raw": "Departamento",
        "operation_raw": "Venta",
        "price_raw": "USD 100000",
        "total_area_raw": "124 m²",
        "bedrooms": 3,
        "parking_spaces": 2,
        "bathrooms": 2,
        "scraped_at_utc": "2026-11-19T12:00:00+00:00",
        "city": "Quito",
        "sector_raw": "Carcelén",
    }
    raw.update(changes)
    r = normalize_one(raw, c)
    r.update(inclusion_status="included")
    with db:
        db.execute(
            "INSERT INTO listings VALUES(?,?,?,?)", (key, source, r["source_listing_id"], r["canonical_url"])
        )
        db.execute("INSERT INTO normalized VALUES(?,?)", (key, dump(r)))
    return r


def test_cross_portal_similar_is_pending_not_merged(project):
    c, db = project
    record("a", "geo", project)
    record("b", "virtux", project, price_raw="$118000", total_area_raw="120 m²")
    deduplicate(db, c)
    assert len(rows(db, "SELECT * FROM unique_properties")) == 2
    p = json.loads(rows(db, "SELECT payload FROM duplicate_candidates")[0]["payload"])
    assert p["suggestion"] in ("probable", "ambigua") and p["review_status"] == "pendiente"


def test_same_native_rep_and_price_provenance(project):
    c, db = project
    record("a", "geo", project, source_listing_id="347")
    record("b", "geo", project, source_listing_id="347", price_raw="$110000")
    deduplicate(db, c)
    r = json.loads(db.execute("SELECT payload FROM unique_properties").fetchone()[0])
    assert sorted(json.loads(r["source_prices_json"]).values()) == [100000, 110000]
    assert r["price_usd"] in (100000, 110000) and r["duplicate_group_id"]


def test_explicit_unit_conflict(project):
    c, db = project
    a = record("a", "geo", project, title="Departamento #101 en Carcelén")
    b = record("b", "virtux", project, title="Departamento #102 en Carcelén")
    assert compare(a, b, c["validation"]["dedup"])[2] == "descartada"
    deduplicate(db, c)
    assert len(rows(db, "SELECT * FROM unique_properties")) == 2


def test_no_transitive_merge(project):
    c, db = project
    for k in ("a", "b", "c"):
        record(k, "geo", project)
    with db:
        for x, y, state in [("a", "b", "confirmada"), ("b", "c", "confirmada"), ("a", "c", "rechazada")]:
            db.execute("INSERT INTO pair_reviews VALUES(?,?,?,'','2026-11-19')", (x, y, state))
    deduplicate(db, c)
    assert len(rows(db, "SELECT * FROM unique_properties")) == 2
    groups = {r["listing_id"]: r["property_id"] for r in rows(db, "SELECT * FROM duplicate_groups")}
    assert groups["a"] != groups["c"]


def test_confirm_same_unit_across_portals(project):
    c, db = project
    args = {
        "title": "Departamento #101 en Carcelén",
        "address_hint": "Calle de ejemplo N32-450",
        "description": "Detalle exclusivamente ficticio de prueba. " * 7,
    }
    record("a", "geo", project, **args)
    record("b", "virtux", project, **args)
    deduplicate(db, c)
    assert len(rows(db, "SELECT * FROM unique_properties")) == 1
    pair = json.loads(db.execute("SELECT payload FROM duplicate_candidates").fetchone()[0])
    assert pair["suggestion"] == "unidad_y_direccion"


def test_empty_report(project):
    import pyarrow.parquet as pq

    from quito_scraper.reporting import report

    c, db = project
    assert report(db, c)["final"] == 0
    assert pq.read_table(c["data_dir"] / "final/unique_properties.parquet").num_rows == 0
