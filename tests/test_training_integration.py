from collections import Counter

import pandas as pd
import pytest

from quito_scraper.training_import import EXTRA, METRES_PER_DEGREE, Territory, previous_record
from quito_scraper.training_links import EVIDENCE_FIELDS, compare, consolidation, prepare
from quito_scraper.training_split import MODEL_NUMBERS, fit_preprocessor, transform_features


def test_extent_uses_line_urban_polygon_and_independent_pin(project):
    c, _ = project
    study = Territory(c)

    def locate(metres, zone="", repeated=False):
        lat = study.cut - metres / METRES_PER_DEGREE
        r = {
            "latitude": lat,
            "longitude": -78.4892,
            "source": "plusvalia",
            "zone": zone,
            "title": "Casa en venta",
            "notes": [],
        }
        pins = Counter({("plusvalia", round(lat, 5), round(r["longitude"], 5)): 3 if repeated else 1})
        return study.locate(r, pins), r

    for offset, band in ((0, "norte"), (999, "franja_sur")):
        why, r = locate(offset)
        assert why is None and r["geo_band"] == band
    assert locate(1001)[0] == "mas_de_1km_al_sur"
    assert locate(500, repeated=True)[0] == "pin_repetido_sin_respaldo_parroquial"
    assert locate(-300, zone="Cumbayá")[0] == "sector_excluido_o_valle"
    assert locate(-300, zone="Calderón")[0] == "sector_excluido_o_valle"


def prop(key, **overrides):
    r = dict.fromkeys((*EVIDENCE_FIELDS, *EXTRA))
    r.update(
        key=key,
        source="geo",
        pid_hint=None,
        title="Venta casa Carcelén edificio Arupo",
        price_usd=100000,
        bedrooms=3,
        bathrooms=3,
        full_bathrooms=2,
        half_bathrooms=1,
        parking_spaces=1,
        total_m2=120,
        latitude=-0.112345,
        longitude=-78.494567,
        pin_ok=True,
        price_date="2026-11-21",
        from_base=False,
        notes=[],
        sector="Carcelén",
        parish="Carcelén",
        geo_band="norte",
        property_type="casa",
    )
    return {**r, **overrides}


def test_syndicated_listing_and_conflicting_units():
    rows = {
        "geo": prop("geo"),
        "plus": prop("plus", source="plusvalia", bathrooms=2, title="Venta casa Carcelén edificio Arupo"),
    }
    prepare(rows)
    assert compare(rows["geo"], rows["plus"])["decision"] == "confirmar"
    rows["geo"]["title"] += " piso 3"
    rows["plus"]["title"] += " piso 4"
    prepare(rows)
    assert compare(rows["geo"], rows["plus"]) is None


def test_confirmation_chain_cannot_merge_distinct_units_or_cross_splits():
    records = {k: prop(k) for k in "abcd"}
    pairs = {
        ("a", "b"): {"decision": "confirmar"},
        ("b", "c"): {"decision": "confirmar"},
        ("a", "c"): {"decision": "distintos"},
        ("c", "d"): {"decision": "posible"},
    }
    chosen, status, groups = consolidation(records, pairs)
    assert groups["a"] == groups["b"] and groups["c"] != groups["a"]
    assert bool(status["b"][0]) != bool(status["c"][0])
    assert max(len(r["members"]) for r in chosen) <= 2
    assert len({r["split_group"] for r in chosen}) == 1


def test_missing_bathroom_breakdown_preserves_unknowns():
    row = {
        "source": "geo",
        "description": "Dormitorio principal con 1 baño completo. Cocina.",
        "bathrooms": 4,
        "half_bathrooms": None,
        "sector_normalized": "Carcelén",
        "location_precision": "pin_del_portal",
        "scraped_at_utc": "2026-11-23",
        "canonical_url": "https://example.invalid/a",
        "listing_id": "a",
    }
    r = previous_record(row)
    assert r["full_bathrooms"] is None and r["half_bathrooms"] is None
    counted = previous_record({**row, "bathrooms": 2.5, "description": ""})
    assert (counted["full_bathrooms"], counted["half_bathrooms"]) == (2, 1)


def test_preprocessing_is_fit_on_train_and_preserves_unknown_category():
    train = pd.DataFrame(
        [
            {
                **dict.fromkeys(MODEL_NUMBERS),
                "construction_m2": m,
                "property_type": "casa",
                "sector": "Carcelén",
                "split": "train",
                "geo_band": "norte",
            }
            for m in (75, 125)
        ]
    )
    validation = (
        train.iloc[:1].copy().assign(split="validation", sector="Otro", construction_m2=None, price_usd=9)
    )
    with pytest.raises(ValueError):
        fit_preprocessor(pd.concat([train, validation]))
    spec = fit_preprocessor(train)
    x = transform_features(validation, spec)
    assert x["construction_m2"].iat[0] == 100
    assert x["construction_m2__faltante"].iat[0] == 1 and x["sector__otra"].iat[0] == 1
    pd.testing.assert_frame_equal(x, transform_features(validation.drop(columns="price_usd"), spec))
