"""Fragmentos de campos reales de ficha. Se omitieron vendedores, imágenes y formularios."""

from pathlib import Path

from quito_scraper.parsers import area_value, price
from quito_scraper.public_sources import arrienda_detail, doomos_detail


FIX = Path(__file__).parent / "fixtures"


def test_doomos_uses_sale_total_and_ignores_price_per_square_metre():
    # https://www.doomos.com.ec/propiedad/departamento-de-venta-3-cuartos-urbanizacion-el-condado
    page = (FIX / "doomos_detail.html").read_bytes()
    url = "https://www.doomos.com.ec/propiedad/departamento-de-venta-3-cuartos-urbanizacion-el-condado"
    r = doomos_detail(page, url)
    assert price(r["price_raw"], r["price_currency"])[0] == 179000
    assert r["operation_raw"] == "Venta" and r["parking_spaces"] == 2
    assert area_value(r["total_area_raw"]) == 265 and r["latitude"] == -0.10454
    assert r.get("construction_area_raw") is None


def test_arrienda_reads_transaction_and_construction_in_separate_labels():
    url = (
        "https://arriendayvende.com/propiedades/departamento-de-venta-en-san-isidro-del-inca-quito-ecuador-3/"
    )
    page = (FIX / "arriendayvende_detail.html").read_bytes()
    r = arrienda_detail(page, url)
    assert r["sector_raw"] == "El Inca" and r["operation_raw"] == "Venta"
    assert price(r["price_raw"], r["price_currency"])[0] == 68000
    assert area_value(r["construction_area_raw"]) == 66 and r["parking_spaces"] is None
