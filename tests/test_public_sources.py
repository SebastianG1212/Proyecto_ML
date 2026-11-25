"""Regresiones de plantillas públicas, con fragmentos mínimos sin datos de contacto."""

import pytest

from quito_scraper.parsers import area_value, price
from quito_scraper.public_sources import (
    icasas_detail, icasas_page, pichincha_detail, plus_detail, plus_page, tupropiedad_detail,
)


def test_plusvalia_structured_and_numeric_price_separate_from_dues():
    # Campos observados en la ficha 151203800. Se conservaron únicamente elementos inmobiliarios.
    url="https://www.plusvalia.com/propiedades/clasificado/veclcain-ba-sector-ponceano-bajo-en-venta-casa-3d-144-151203800.html"
    doc="""<h1 class="title-property">Casa de venta Ponceano</h1>
    <script type="application/ld+json">{"@type":"House","address":{"addressLocality":"Quito, Pichincha","addressRegion":"Norte de Quito"}}</script>
    <div class="price-container-property"><div class="price-value">USD 167.000</div><span class="price-expenses">Alícuota USD 60</span></div>
    <div class="section-location-property"><h4>Ponceano Bajo, Quito</h4></div>
    <script>const mapLatOf="LTAuMDk2NjY5MjEzMDQyNzAw"; const mapLngOf="LTc4LjQ4Njk0NDI0MTI5OTk5NA==";
    mainFeatures={"CFT":{"label":"cub.","value":"144"},"B":{"label":"baños","value":"2"},"M":{"label":"medio baño","value":"1"}};
    postingStatus="ONLINE";</script>""".encode()
    r=plus_detail(doc,url)
    assert price(r["price_raw"],r["price_currency"])[0]==167000
    assert area_value(r["construction_area_raw"])==144
    assert r["bathrooms"]==2 and r["half_bathrooms"]==1 and r["hoa_monthly_usd"]==60
    assert r["latitude"]==pytest.approx(-.096669213) and r["longitude"]==pytest.approx(-78.486944)
    assert r.get("parking_spaces") is None
    assert plus_detail(doc.replace(b"ONLINE",b"OFFLINE"),url)["retired"]


def test_catalogues_keep_real_pagination_and_identity(project):
    c,_=project
    b="https://www.plusvalia.com/venta/departamentos/pichincha/quito/ponceano"
    markup=b"""<h1>Venta</h1><a href="/propiedades/clasificado/veclapin-departamento-1234.html?n_src=Listado">Depto</a>
    <a href="/propiedades/clasificado/veclapin-departamento-1234.html?n_pos=2">Depto</a><a href="/propiedades/proyecto/foo.html">Proyecto</a>
    <a data-qa="PAGING_2" href="/venta/departamentos/pichincha/quito/ponceano">2</a>"""
    cards,nxt,_=plus_page(markup,b,"sector",c["sectors"])
    assert len(cards)==1 and "?" not in cards[0][0] and nxt is None
    u="https://www.icasas.ec/venta/departamentos/quito/norte-quito"
    doc=b'<link href="/venta/departamentos/quito/norte-quito/p_2" rel="next"><a href="/propiedad/97a3-a2ea-1a1323f-7316f8421b5e-74a9">Ficha</a>'
    cards,nxt,_=icasas_page(doc,u,"sector",c["sectors"])
    assert len(cards)==1 and nxt==u+"/p_2"


def test_tupropiedad_area_pin_and_unknown_parking():
    url="https://tupropiedad.ec/propiedades/departamento-de-venta-urbanizacion-el-condado/"
    doc="""<main id="main"><h1>Departamento de Venta Urbanización El Condado</h1>
    <div class="property-detail"><table>
    <tr><th>Precio:</th><td>$ 96,000</td></tr><tr><th>Tipo:</th><td>Departamentos</td></tr>
    <tr><th>Detalle de mercado:</th><td>Venta</td></tr><tr><th>Ubicación:</th><td>El Condado</td></tr>
    <tr><th>Area:</th><td>92m<sup>2</sup></td></tr>
    </table></div><div id="property-map"></div>
    <script>new google.maps.LatLng(-0.10498066455965281,-78.51539910302732)</script></main>""".encode()
    r=tupropiedad_detail(doc,url)
    assert r["sector_raw"]=="El Condado" and r["latitude"]<0
    assert area_value(r["total_area_raw"])==92 and r.get("parking_spaces") is None


def test_pichincha_rotulated_metrics_with_separate_social_bath():
    url="https://bienesinmuebles.pichincha.com/propiedades/departamento/quito/departamento-en-venta-en-quito-sector-ponceano"
    doc="""<h1>Departamento en venta en Quito sector Ponceano</h1>
    <div class="property-data__location"><span class="property-data__location-item">Ponceano</span></div>
    <span class="property-data__price">USD $ 130.000</span>
    <div class="property-info-features"><div class="feature-label">Total construido</div><div>167 m2</div></div>
    <div class="feature-group"><div class="feature"><div>Medio baño</div><div>1</div></div></div>""".encode()
    r=pichincha_detail(doc,url)
    assert r["sector_raw"]=="Ponceano" and r.get("latitude") is None
    assert area_value(r["construction_area_raw"])==167 and r["half_bathrooms"]==1


def test_icasas_range_is_not_the_price_of_a_single_home():
    url="https://www.icasas.ec/propiedad/97a3-a2ea-1a1323f-7316f8421b5e-74a9"
    html="""<h1>Departamento en venta El Condado, Centro Norte</h1>
    <ul class="detail-pagination"><li>icasas</li><li>Departamentos en Venta</li><li>Pichincha</li><li>Quito</li>
    <li>Centro Norte</li><li>El Condado</li></ul><div class="priceChars"><p class="price">140.000 $</p>85m2 2 Habitaciones 2 Baños</div>
    <p class="description" itemprop="description">Unidad 201 de dos dormitorios</p>
    <span class="location_info" itemprop="address">El Condado, Quito</span>""".encode()
    r=icasas_detail(html,url)
    assert r["operation_raw"]=="Venta" and r["sector_raw"]=="El Condado"
    assert area_value(r["total_area_raw"])==85 and price(r["price_raw"],r["price_currency"])[0]==140000
    assert icasas_detail(html.replace(b"140.000 $",b"Desde 140.000 $"),url)["price_raw"] is None
