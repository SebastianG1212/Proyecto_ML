from collections import Counter

import pandas as pd

from quito_scraper.growth_candidates import location_reason
from quito_scraper.growth_fields import explicit_baths, property_from_snapshot
from quito_scraper.growth_links import assign_new_splits
from quito_scraper.training_import import Territory
from quito_scraper.training_split import CATEGORIES, MODEL_NUMBERS, fit_preprocessor


def test_explicit_bath_counts_and_unknowns():
    assert explicit_baths("2 baños y medio") == (2, 1)
    assert explicit_baths("Tres baños completos y un baño social") == (3, 1)
    assert explicit_baths("Dormitorio con un baño completo") == (None, None)
    assert explicit_baths("Baños descritos sin cifra") == (None, None)


def test_textual_fields_use_explicit_value_and_provenance(project):
    c, _ = project
    raw = {
        "title": "Departamento de venta en Kennedy",
        "description": "Área cubierta: 123 m2\nAntigüedad: 12\n2 baños y medio",
        "source": "geo",
        "canonical_url": "https://geopropiedadesecuador.com/propiedad/111",
        "listing_id": "fixture",
        "internal_id": "snapshot",
        "scraped_at_utc": "2026-11-25T12:30:00+00:00",
        "operation_raw": "Venta",
        "property_type_raw": "Departamento",
        "price_raw": "92000",
        "price_currency": "USD",
        "total_area_raw": "130 m2",
        "bathrooms": 3,
        "city": "Quito",
        "sector_raw": "Kennedy",
        "latitude": None,
        "longitude": None,
    }
    row, why = property_from_snapshot(raw, c)
    assert why is None
    assert row["construction_m2"] == 123 and row["construction_m2_source"] == "text_parsed"
    assert row["age_years"] == 12 and row["age_years_source"] == "text_parsed"
    assert row["full_bathrooms"] == 2 and row["half_bathrooms"] == 1
    assert row["parking_spaces"] is None and row.get("parking_spaces_source") is None
    assert location_reason(Territory(c), row, Counter()) is None
    bad, reason = property_from_snapshot({**raw, "price_currency": "EUR"}, c)
    assert reason[0] == "precio" and bad["price_usd"] is None


def features(price, group, split, sector="Kennedy", area=100):
    values = {k: None for k in MODEL_NUMBERS}
    values.update(dict(zip(CATEGORIES, ("departamento", sector), strict=True)))
    values.update(
        property_id=group, split_group=group, split=split, total_m2=area, geo_band="norte", price_usd=price
    )
    return values


def test_new_group_inherits_old_split_and_conflict_is_reserved():
    old = [features(10, "old-train", "train"), features(20, "old-test", "test", area=110)]
    spec = fit_preprocessor(pd.DataFrame([old[0]]))
    candidates = {"a": features(30, "a", "", area=112), "b": features(40, "b", "", area=132)}
    groups = {
        "a": [{"key": "a", "possible_anchors": {"old-test"}}],
        "b": [{"key": "b", "possible_anchors": {"old-train", "old-test"}}],
    }
    reserved = {}
    assigned = assign_new_splits(pd.DataFrame(old), candidates, groups, [], spec, reserved)
    assert assigned["a"]["split"] == "test" and assigned["a"]["split_group"] == "old-test"
    assert "b" not in assigned and "particiones" in reserved["b"]
