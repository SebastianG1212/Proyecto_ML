import pytest

from quito_scraper.common import canonical, clean_text, fold, sectors_in
from quito_scraper.geography import boundaries, locate
from quito_scraper.parsers import (
    age,
    area_evidence,
    area_value,
    classify,
    count_from,
    price,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("$125,000", 125000),
        ("USD 125.000", 125000),
        ("US$ 125000", 125000),
        ("$125.000,50", 125000.5),
        ("$125,000.50", 125000.5),
        ("$ 125 000", 125000),
        ("125000 USD", 125000),
        ("$125.000 negociables", 125000),
        ("$0", 0),
        ("$ 1.25", 1.25),
        ("EUR 125.000", None),
        ("125000", None),
        ("desde $125.000", None),
        ("$1200 por m²", None),
        ("alícuota $100", None),
        ("cuota mensual $350", None),
        ("antes $120000 ahora $110000", 110000),
        ("Venta USD 125.000, alícuota $113", 125000),
        ("precio anterior $157.000", None),
        ("arriendo $800", None),
        ("anticipo $3000", None),
        ("$50 /mes", None),
        ("$100.000 a $110.000", None),
    ],
)
def test_prices(raw, expected):
    assert price(raw)[0] == expected


def test_area_categories():
    result, flags = area_evidence(
        "73 m² de construcción, 17 m2 de parqueadero, 4 metros cuadrados de bodega y 94 m² totales"
    )
    assert {k: v[0] for k, v in result.items()} == {
        "construction_m2": 73,
        "parking_area_m2": 17,
        "storage_area_m2": 4,
        "total_m2": 94,
    }
    assert not flags
    assert area_value("22,5 m²") == 22.5
    assert area_value("22 ft²") is None
    assert area_evidence("100 m² de construcción y 85 m² de construcción")[1]
    parts, _ = area_evidence("Patio cubierto de 28 m². Bodega cubierta de 12,24 m².")
    assert "construction_m2" not in parts
    assert parts["patio_area_m2"][0] == 28
    assert parts["storage_area_m2"][0] == 12.24


@pytest.mark.parametrize(
    "text,kind,expected",
    [
        ("tres dormitorios", "dormitorios?", 3),
        ("sin parqueadero", "parqueaderos?", 0),
        ("2.5 baños", "banos?", 2.5),
        ("1 medio baño", "medios? banos?", 1),
        ("100 m2", "dormitorios?", None),
        ("Alícuota $50 Parqueaderos para visitas", "parqueaderos?", None),
        ("Produce $2.000 Estacionamientos: 6 Precio $329000", "estacionamientos?", 6),
        ("USD 5 dormitorios con clóset", "dormitorios?", None),
        ("1/2 baño social", "banos?", None),
    ],
)
def test_counts(text, kind, expected):
    assert count_from(text, kind) == expected


@pytest.mark.parametrize(
    "year,desc,ref,result",
    [
        (2003, "", 2026, 23),
        (None, "a estrenar", 2026, None),
        (2026, "a estrenar", 2026, 0),
        (None, "en construcción", 2026, None),
        (None, "10 años de antigüedad", 2026, 10),
        (None, "", 2026, None),
    ],
)
def test_age(year, desc, ref, result):
    assert age(year, desc, ref)[1] == result


@pytest.mark.parametrize(
    "typ,op,title,result",
    [
        ("Casa", "En Venta", "Casa", ("casa", "venta")),
        ("Terreno", "Venta", "Casa ideal para construir", ("otro", "venta")),
        ("Suite", "Venta", "Suite con dormitorio", ("departamento", "venta")),
        ("Departamento", "Venta", "Venta o arriendo", ("departamento", "mixta")),
        ("Casa", "Arriendo", "", ("casa", "arriendo")),
    ],
)
def test_classification(typ, op, title, result):
    assert classify(typ, op, title) == result


def test_separate_rental_offer_in_description():
    assert (
        classify("Casa", "Venta", "Casa en venta", "Precio de venta $220.000. Precio de alquiler $1.100")[1]
        == "mixta"
    )
    assert classify("Casa", "Venta", "Casa en venta", "Con potencial de renta")[1] == "venta"


def test_urls_text_privacy():
    assert canonical("https://x.test/a?id=2&id=1&utm_source=z#c") == "https://x.test/a?id=2&id=1"
    with pytest.raises(ValueError):
        canonical("https://other.test/a", "https://x.test")
    assert fold("  ÁrEA  ÚTIL ") == "area util"
    assert clean_text("3 dormitorios.\nContacto: Persona Ejemplo 0991234567") == "3 dormitorios."
    assert clean_text("correo@ejemplo.org") is None
    assert clean_text("Venta con patio. Más información: Persona De Ejemplo Ver datos") == "Venta con patio."


def test_cutline_and_valleys(project):
    c, _ = project
    geo = c["sectors"]
    assert sectors_in("Ponciano Alto", geo) == ["Ponceano Alto"]
    shapes, line = boundaries(c["root"] / "config")
    good = shapes["CARCELEN"].representative_point()
    base = {"city": "Quito", "latitude": good.y, "longitude": good.x}
    assert locate(base, geo)["location_status"] == "inside"
    assert locate({**base, "sector_raw": "Cumbayá"}, geo)["location_status"] == "outside"
    assert locate({**base, "sector_raw": "Tababela"}, geo)["location_status"] == "outside"
    assert locate({**base, "address_hint": "Rusia y Shyris, La Carolina"}, geo)["location_status"] == "review"
    assert locate({**base, "title": "Departamento en Bellavista"}, geo)["location_status"] == "review"
    assert locate({**base, "longitude": -78.40}, geo)["location_status"] == "outside"
    assert locate({"city": "Quito", "sector_raw": "Carcelén"}, geo)["location_status"] == "inside"
    assert locate({"city": "Quito", "sector_raw": "Centro Norte"}, geo)["location_status"] == "review"
    assert (
        locate({"city": "Quito", "latitude": line, "longitude": -78.4871}, geo)["location_status"] == "review"
    )
    assert (
        locate({"city": "Quito", "latitude": line - 0.02, "longitude": -78.4871}, geo)["location_status"]
        == "outside"
    )
    assert locate({**base, "shared_pin": True, "pin_listing_count": 18}, geo)["location_status"] == "review"
    assert locate({**base, "shared_pin": True, "sector_raw": "Carcelén"}, geo)["location_status"] == "inside"
    secondary = {**geo, "study_area": "secondary"}
    from quito_scraper.geography import secondary_polygon

    s = secondary_polygon(geo["_folder"]).representative_point()
    assert (
        locate({"latitude": s.y, "longitude": s.x, "city": "Quito"}, secondary)["location_status"] == "inside"
    )
    assert locate({"latitude": s.y, "longitude": s.x, "city": "Quito"}, geo)["location_status"] == "outside"
