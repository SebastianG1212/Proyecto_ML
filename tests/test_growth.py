from collections import Counter

import pandas as pd
import pytest

from quito_scraper.growth_candidates import location_reason
from quito_scraper.growth_fields import explicit_baths, property_from_snapshot
from quito_scraper.growth_links import assign_new_splits
from quito_scraper.public_sources import parsed_feature_map
from quito_scraper.remediation_inventory import capture_http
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


@pytest.mark.parametrize(
    ("price", "construction", "total", "flags"),
    [
        (800, "285 m²", "285 m²", {"precio_atipico"}),
        (165000, "18358 m²", "23879 m²", {"construction_m2_atipico", "total_m2_atipico"}),
        (160000, None, "8152 m²", {"total_m2_atipico"}),
    ],
)
def test_extreme_values_are_flagged_and_rejected(project, price, construction, total, flags):
    c, _ = project
    raw = {
        "title": "Casa en venta", "source": "plusvalia", "canonical_url": "https://www.plusvalia.com/property",
        "listing_id": "fixture", "internal_id": "snapshot", "scraped_at_utc": "2026-11-25T12:30:00+00:00",
        "property_type_raw": "Casa", "operation_raw": "Venta", "price_raw": price, "price_currency": "USD",
        "construction_area_raw": construction, "total_area_raw": total,
    }
    row, reason = property_from_snapshot(raw, c)
    assert reason is not None and reason[0] == "consistencia"
    assert row["price_usd"] == price and flags <= row["quality_flags"]


def test_typed_decimal_area_and_explicit_amenities(project):
    c, _ = project
    raw = {
        **parsed_feature_map([("Superficie construida", 183.583), ("Área total", 200), ("Área de terraza", 8)]),
        "title": "Departamento a estrenar en venta",
        "description": "Sin ascensor. Cuenta con piscina. Antigüedad: 6 años",
        "features": {"Gimnasio": False},
        "source": "plusvalia", "canonical_url": "https://www.plusvalia.com/property",
        "listing_id": "fixture", "internal_id": "snapshot", "scraped_at_utc": "2026-11-25T12:30:00+00:00",
        "property_type_raw": "Departamento", "operation_raw": "Venta", "price_raw": "165000", "price_currency": "USD",
    }
    row, reason = property_from_snapshot(raw, c)
    assert reason is None
    assert row["construction_m2"] == 183.583 and row["construction_m2_source"] == "structured"
    assert row["terrace_area_m2"] == 8 and row["terrace_area_m2_source"] == "structured"
    assert row["property_condition"] == "a estrenar" and row["age_years"] == 6
    assert row["elevator"] is False and row["pool"] is True
    assert row["gym"] is False and row["gym_source"] == "structured"
    assert row["patio"] is None


def test_capture_http_verifies_the_redirect_destination():
    request_url = "https://www.plusvalia.com/anuncio-original"
    final_url = "https://www.plusvalia.com/anuncio-canonico"
    events = [{
        "event_id": 18, "status": 301, "url": request_url, "ts": "2026-11-30T20:00:02+00:00",
    }, {
        "event_id": 19, "status": 200, "url": final_url, "ts": "2026-11-30T20:00:05+00:00",
    }]
    raw = {
        "run_id": "run", "url": request_url, "canonical_url": final_url,
        "scraped_at_utc": "2026-11-30T20:00:05.040000+00:00",
    }
    timestamps = {"run": [e["ts"] for e in events]}
    assert capture_http(raw, {"run": events}, timestamps, {}) == (200, "18|19")
    assert capture_http({**raw, "canonical_url": request_url}, {"run": events}, timestamps, {}) == (None, None)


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
