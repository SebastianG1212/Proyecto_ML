# Resumen del encargo: extraer fichas residenciales públicas, medir aporte y conservar evidencia verificable.
"""Adaptadores de catálogos y fichas públicas identificados en los pilotos de ampliación."""

import base64
import binascii
import json
import re
from urllib.parse import urlsplit, urlunsplit

from bs4 import BeautifulSoup

from .common import canonical, clean_text, fold
from .parsers import number

PLUS_PATH = re.compile(r"/propiedades/clasificado/(vecl(?:ca|ap)(?:in|pa))-[^/]+-(\d+)\.html")
PLUS_CATALOG = re.compile(r"/venta/(?:casas|departamentos)/pichincha/quito(?:/[^/?]+){1,3}")
TU_PATH = re.compile(r"/propiedades/[^/]+/?")
IC_PATH = re.compile(r"/propiedad/[0-9a-f]+(?:-[0-9a-f]+)+/?")
PICH_PATH = re.compile(r"/propiedades/(casa|departamento)/quito/[^/]+/?")
DOOMOS_PATH = re.compile(r"/propiedad/[^/]+/?")
DOOMOS_ZONE = re.compile(r"/inmuebles/quito/zona/[^/]+/?")


def page_doc(content):
    return BeautifulSoup(content, "lxml", from_encoding="utf-8")


def text(el):
    return " ".join(el.stripped_strings) if el else ""


def selected(doc, selector):
    return text(doc.select_one(selector))


def listing_url(href, base):
    value = canonical(href, base)
    parts = urlsplit(value)
    return urlunsplit(parts._replace(query=""))


def canonical_detail(doc, url, pattern):
    tag = doc.select_one("link[rel=canonical][href]")
    address = listing_url(tag["href"] if tag else url, url)
    match = pattern.fullmatch(urlsplit(address).path)
    if not match:
        raise ValueError("La URL canónica no corresponde a una ficha individual")
    return address, match


def documents(doc):
    for tag in doc.select('script[type="application/ld+json"]'):
        try:
            value = json.loads(tag.string or "")
        except ValueError:
            continue
        if isinstance(value, dict):
            yield value


def cards_from(doc, url, selector, pattern):
    result = {}
    for item in doc.select(selector):
        try:
            target = listing_url(item["href"], url)
        except ValueError:
            continue
        if pattern.fullmatch(urlsplit(target).path) and target not in result:
            result[target] = (target, {"title": clean_text(text(item))}, True, "enlace público a ficha")
    return list(result.values())


def linkage(doc, url, selector):
    element = doc.select_one(selector)
    if element:
        result = canonical(element["href"], url)
        if result != url:
            return result
    return None


def public_script_json(doc, name):
    pattern = re.compile(r"\b" + re.escape(name) + r'\s*=\s*(?=[{"\[])')
    for script in doc.find_all("script"):
        payload = script.string or ""
        for m in pattern.finditer(payload):
            try:
                value, _ = json.JSONDecoder().raw_decode(payload[m.end() :])
                yield value
            except ValueError:
                continue


def coordinates_encoded(doc, name):
    for item in public_script_json(doc, name):
        try:
            value = base64.b64decode(item, validate=True).decode("ascii")
            return float(value) if re.fullmatch(r"-?\d+(?:\.\d+)?", value) else None
        except (ValueError, TypeError, binascii.Error):
            continue
    return None


def parsed_feature_map(label_values):
    data = {}
    area_labels = {
        "total_area_raw": {"tot", "superficie total", "area", "superficie", "area total"},
        "construction_area_raw": {"cub", "superficie cubierta", "total construido", "superficie construida",
                                  "area construida", "area de construccion"},
        "land_area_raw": {"terreno", "area del terreno", "area de terreno", "superficie del terreno", "area de lote"},
        "usable_area_raw": {"area util", "superficie util", "area habitable", "superficie habitable"},
        "terrace_area_raw": {"area de terraza", "superficie de terraza"},
        "patio_area_raw": {"area de patio", "superficie de patio"},
    }
    area_keys = {label: key for key, labels in area_labels.items() for label in labels}
    for label, value in label_values:
        key = fold(label).strip(" .:")
        unit = re.fullmatch(r"\s*(-?\d+(?:[.,]\d+)*)\s*(?:m\s*[²2]|años?)\s*", str(value), re.I)
        v = number(unit[1] if unit else value)
        if v is None:
            continue
        if key in area_keys:
            raw_key = area_keys[key]
            data[raw_key] = f"{v:g} m²"
            # Una cantidad JSON numérica ya distingue milésimas de separadores de miles.
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                data.setdefault("structured_areas_m2", {})[raw_key] = v
        elif key in {"banos", "bano", "banos completos", "bano completo"}:
            data["bathrooms"] = v
        elif key in {"medio bano", "medio banos", "medios banos", "bano social", "banos sociales"}:
            data["half_bathrooms"] = v
        elif key in {"habitaciones", "hab", "dormitorios", "dorm", "dormitorio", "habitacion"}:
            data["bedrooms"] = v
        elif key in {"estacionamientos", "estac", "parqueaderos", "garajes", "parqueos"}:
            data["parking_spaces"] = v
        elif key in {"antiguedad", "anos"}:
            data["age_years_declared"] = v
        elif key in {"piso de la unidad", "planta del departamento", "numero de piso", "piso"}:
            data["unit_floor_declared"] = v
        elif key in {"plantas de la casa", "pisos de la casa", "numero de plantas", "numero de pisos"}:
            data["floors_declared"] = v
    return data


def usd_price(value):
    # Etiquetas mensuales, cuotas y otros importes quedan sometidos al parser de precio.
    return " ".join(value.split()) if value else None


def regional_catalog(doc, url, geo, pattern):
    buckets = {fold(n).replace(" ", "-") for n in geo["included"]}
    buckets.update({"norte-de-quito", "norte-quito", "ponceano-alto"})
    result = {}
    for tag in doc.select("a[href]"):
        try:
            link = canonical(tag["href"], url)
        except ValueError:
            continue
        path = urlsplit(link).path
        if pattern.fullmatch(path) and any(part in buckets for part in path.split("/")) and link != url:
            result[link] = ("sector", link)
    return list(result.values())


def plus_page(content, url, kind, geo):
    doc = page_doc(content)
    cards = cards_from(doc, url, "a[href*='/propiedades/clasificado/']", PLUS_PATH)
    if not cards and not doc.select_one("h1"):
        raise ValueError("Fuera de plantilla de catálogo Plusvalía")
    following = linkage(doc, url, "link[rel=next][href], a[rel=next][href]")
    branches = regional_catalog(doc, url, geo, PLUS_CATALOG)
    return cards, following, branches


def plus_detail(content, url):
    doc = page_doc(content)
    link, match = canonical_detail(doc, url, PLUS_PATH)
    ld = next(
        (v for v in documents(doc) if v.get("@type") in {"House", "Apartment", "SingleFamilyResidence"}), {}
    )
    title = clean_text(selected(doc, "h1.title-property") or ld.get("name"))
    if not title or not ld:
        raise ValueError("Faltan título y esquema de ficha Plusvalía")
    features = next((d for d in public_script_json(doc, "mainFeatures") if isinstance(d, dict) and d), {})
    labels = [(f.get("label", ""), f.get("value")) for f in features.values() if isinstance(f, dict)]
    data = parsed_feature_map(labels)
    location = selected(doc, ".section-location-property h4")
    adr = ld.get("address") or {}
    city = adr.get("addressLocality", "").split(",")[0].strip()
    sector = adr.get("addressRegion")
    body = doc.select_one("#reactDescription, .section-description")
    description = clean_text("\n".join(body.stripped_strings) if body else ld.get("description"))
    price_nodes = sorted(
        {text(el) for el in doc.select(".price-container-property .price-value") if text(el)}
    )
    dues = re.search(r"(?:USD|\$)\s*([\d.,]+)", selected(doc, ".price-container-property .price-expenses"))
    hoa = number(dues[1], money=True) if dues else None
    statuses = {s for s in public_script_json(doc, "postingStatus") if isinstance(s, str) and s}
    return {
        **data,
        "title": title,
        "description": description,
        "canonical_url": link,
        "source_listing_id": match[2],
        "property_type_raw": "Casa" if match[1].startswith("veclca") else "Departamento",
        "schema_type": ld.get("@type"),
        "operation_raw": "Venta",
        "price_raw": usd_price(price_nodes[0]) if len(price_nodes) == 1 else None,
        "multiple_offers": len(price_nodes) > 1,
        "price_currency": "USD" if price_nodes and "USD" in price_nodes[0] else None,
        "hoa_monthly_usd": hoa,
        "city": city,
        "sector_raw": sector,
        "address_hint": clean_text(location),
        "latitude": coordinates_encoded(doc, "mapLatOf"),
        "longitude": coordinates_encoded(doc, "mapLngOf"),
        "bathrooms_separate": True,
        "retired": bool(statuses and "ONLINE" not in statuses),
    }


def tupropiedad_page(content, url, kind, geo):
    doc = page_doc(content)
    cards = cards_from(doc, url, "#main a[href*='/propiedades/']", TU_PATH)
    if not cards and not doc.select_one("#main .properties-grid"):
        raise ValueError("Catálogo TuPropiedad sin cuadrícula reconocible")
    following = linkage(
        doc, url, "link[rel=next][href], .pagination a.next[href], .pagination li.next a[href]"
    )
    # La plantilla WordPress también publica las páginas con numeración.
    branches = []
    for a in doc.select(".pagination a[href]"):
        link = canonical(a["href"], url)
        if link != url and re.fullmatch(r"/mas-propiedades/[^/]+/page/\d+/?", urlsplit(link).path):
            branches.append(("sector", link))
    return cards, following, list(dict.fromkeys(branches))


def tupropiedad_detail(content, url):
    doc = page_doc(content)
    link, _ = canonical_detail(doc, url, TU_PATH)
    table = doc.select_one(".property-detail table")
    title = clean_text(selected(doc, "#main h1"))
    if not table or not title:
        raise ValueError("Ficha TuPropiedad sin tabla o título")
    fields = {}
    for row in table.select("tr"):
        key = fold(selected(row, "th")).rstrip(":")
        if key:
            fields[key] = selected(row, "td")
    blocks = doc.select(".property-detail p")
    desc = clean_text("\n".join(text(p) for p in blocks))
    loc = fields.get("ubicacion")
    m = None
    if doc.select_one("#property-map"):
        m = re.search(rb"new google\.maps\.LatLng\(\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)\s*\)", content)
    return {
        **parsed_feature_map(fields.items()),
        "title": title,
        "description": desc,
        "canonical_url": link,
        "source_listing_id": fields.get("id", "").lstrip("#") or None,
        "price_raw": usd_price(fields.get("precio")),
        "price_currency": "USD" if fields.get("precio", "").startswith("$") else None,
        "property_type_raw": fields.get("tipo"),
        "operation_raw": fields.get("detalle de mercado"),
        "sector_raw": loc,
        "address_hint": loc,
        "latitude": float(m[1]) if m else None,
        "longitude": float(m[2]) if m else None,
    }


def icasas_page(content, url, kind, geo):
    doc = page_doc(content)
    cards = cards_from(doc, url, "a[href^='/propiedad/']", IC_PATH)
    if not cards and not doc.select_one(".detail-pagination"):
        raise ValueError("Catálogo iCasas sin navegación reconocible")
    branches = regional_catalog(doc, url, geo, re.compile(r"/venta/(?:casas|departamentos)/quito/[^/?]+"))
    return cards, linkage(doc, url, "link[rel=next][href], li.next a[href]"), branches


def icasas_detail(content, url):
    doc = page_doc(content)
    link, match = canonical_detail(doc, url, IC_PATH)
    title = clean_text(selected(doc, "h1"))
    price_block = doc.select_one(".priceChars .price") or doc.select_one(".price")
    desc = doc.select_one("[itemprop=description].description")
    loc = selected(doc, ".location_info[itemprop=address]")
    bc = [text(el) for el in doc.select(".detail-pagination li")]
    if not (title and price_block and desc and len(bc) >= 5):
        raise ValueError("Ficha iCasas sin precio, descripción o ruta de categoría")
    raw_price = re.match(r"\s*(?:USD\s*)?\d[\d., ]*\s*\$|\s*\$\s*\d[\d., ]*", text(price_block))
    features = text(doc.select_one(".priceChars"))
    labels = {}
    for m in re.finditer(r"(?<![-\d])(\d+(?:[.,]\d+)?)\s*(m²|m2|habitaciones?|baños?)", features, re.I):
        labels["area" if m[2] in ("m²", "m2") else fold(m[2])] = m[1]
    if re.search(r"\b(?:desde|proyecto|desarrollo)\b", fold(text(price_block))):
        raw_price = None
    return {
        **parsed_feature_map(labels.items()),
        "title": title,
        "description": clean_text("\n".join(desc.stripped_strings)),
        "canonical_url": link,
        "source_listing_id": match[0].strip("/").rsplit("/", 1)[-1],
        "operation_raw": "Venta" if "en venta" in fold(bc[1]) else None,
        "property_type_raw": "Departamento"
        if "departamento" in fold(bc[1])
        else ("Casa" if "casa" in fold(bc[1]) else None),
        "price_raw": raw_price[0] if raw_price else None,
        "price_currency": "USD" if raw_price else None,
        "city": "Quito" if "quito" in [fold(x) for x in bc] else None,
        "sector_raw": bc[-1],
        "address_hint": clean_text(loc),
    }


def pichincha_page(content, url, kind, geo):
    doc = page_doc(content)
    cards = cards_from(doc, url, "a[href*='/propiedades/']", PICH_PATH)
    structured = next((d for d in documents(doc) if d.get("@type") == "ItemList"), None)
    if structured is None and not cards:
        raise ValueError("Catálogo Pichincha sin lista publicada")
    return cards, linkage(doc, url, "link[rel=next][href], a[rel=next][href]"), []


def pichincha_detail(content, url):
    doc = page_doc(content)
    link, match = canonical_detail(doc, url, PICH_PATH)
    title = clean_text(selected(doc, "h1"))
    p = selected(doc, ".property-data__price")
    if not (title and p and doc.select_one(".property-data__location")):
        raise ValueError("Ficha Pichincha sin portada y precio rotulado")
    label_values = []
    for el in doc.select(".property-info-features .feature-label"):
        label_values.append((text(el), text(el.find_next_sibling())))
    for el in doc.select(".feature-group .feature"):
        content = [text(t) for t in el.find_all("div", recursive=False) if text(t)]
        if len(content) == 2:
            label_values.append(tuple(content))
    locations = [text(el) for el in doc.select(".property-data__location-item")]
    descr = doc.select_one(
        ".property-data__description, .property-description, [class*='detail-description']"
    )
    return {
        **parsed_feature_map(label_values),
        "canonical_url": link,
        "source_listing_id": link.rsplit("/", 1)[-1],
        "title": title,
        "description": clean_text("\n".join(descr.stripped_strings) if descr else None),
        "property_type_raw": match[1],
        "operation_raw": "Venta",
        "price_raw": usd_price(p),
        "price_currency": "USD" if "USD" in p else None,
        "city": "Quito",
        "sector_raw": locations[-1] if locations else None,
        "address_hint": clean_text(", ".join(locations)),
        "bathrooms_separate": any(fold(k) in {"medio bano", "medios banos"} for k, _ in label_values),
    }


def doomos_page(content, url, kind, geo):
    doc = page_doc(content)
    cards = cards_from(doc, url, "a.group[href^='/propiedad/']", DOOMOS_PATH)
    if not cards and not doc.select_one("h1"):
        raise ValueError("Catálogo Doomos sin estructura reconocible")
    for _, card, _, _ in cards:
        # Se descartan más tarde las operaciones ambiguas. El encabezado pertenece a la tarjeta.
        if card["title"]:
            card["title"] = card["title"][:180]
    return (
        cards,
        linkage(doc, url, "link[rel=next][href], a[rel=next][href]"),
        regional_catalog(doc, url, geo, DOOMOS_ZONE),
    )


def doomos_detail(content, url):
    doc = page_doc(content)
    link, match = canonical_detail(doc, url, DOOMOS_PATH)
    listing = next((j for j in documents(doc) if j.get("@type") == "RealEstateListing"), {})
    item = listing.get("mainEntity") or {}
    offer = listing.get("offers") or {}
    if not item or not doc.h1 or not isinstance(offer, dict):
        raise ValueError("Ficha Doomos sin entidad inmobiliaria")
    labels = {}
    for label in doc.select("p.uppercase"):
        value = text(label.find_next_sibling())
        if value:
            labels[fold(text(label))] = value
    fields = parsed_feature_map(labels.items())
    area = item.get("floorSize") or {}
    if area.get("unitCode") == "MTK" and isinstance(area.get("value"), (int, float)):
        fields["total_area_raw"] = f"{area['value']:g} m²"
    address = item.get("address") or {}
    coords = item.get("geo") or {}
    return {
        **fields,
        "canonical_url": link,
        "source_listing_id": labels.get("id de propiedad", match[0].strip("/")).lstrip("# "),
        "price_raw": str(offer["price"]) if offer.get("price") is not None else None,
        "price_currency": offer.get("priceCurrency"),
        "title": clean_text(text(doc.h1)),
        "description": clean_text(listing.get("description")),
        "property_type_raw": labels.get("tipo de inmueble") or item.get("@type"),
        "operation_raw": offer.get("category") or labels.get("operacion"),
        "schema_type": item.get("@type"),
        "city": address.get("addressLocality"),
        "address_hint": clean_text(address.get("streetAddress")),
        "latitude": coords.get("latitude"),
        "longitude": coords.get("longitude"),
        "bedrooms": item.get("numberOfBedrooms", fields.get("bedrooms")),
        "bathrooms": item.get("numberOfBathroomsTotal", fields.get("bathrooms")),
        "retired": fold(offer.get("availability")).endswith(("outofstock", "soldout", "discontinued")),
    }


def arrienda_page(content, url, kind, geo):
    doc = page_doc(content)
    cards = []
    for block in doc.select(".item-listing-wrap, .item-wrap"):
        tags = {fold(text(a)) for a in block.select(".label-status")}
        if tags and "venta" not in tags:
            continue
        cards.extend(cards_from(block, url, "a.listing-featured-thumb[href]", TU_PATH))
    unique = {a[0]: a for a in cards}
    if not unique and not doc.select_one(".item-listing-wrap, .item-wrap"):
        raise ValueError("Catálogo Arrienda y Vende sin tarjetas reconocibles")
    next_page = linkage(
        doc, url, "link[rel=next][href], .pagination a.next[href], .pagination li a[aria-label=Next][href]"
    )
    branches = []
    for link in doc.select(".pagination a[href]"):
        label = text(link)
        if label.isdigit() and int(label) <= 15:
            address = canonical(link["href"], url)
            if address != url and re.fullmatch(r"/busqueda-avanzada/page/\d+/?", urlsplit(address).path):
                branches.append(("sector", address))
    return list(unique.values()), next_page, list(dict.fromkeys(branches))


def arrienda_detail(content, url):
    doc = page_doc(content)
    link, _ = canonical_detail(doc, url, TU_PATH)
    listing = next((j for j in documents(doc) if j.get("@type") == "RealEstateListing"), {})
    labels = {}
    for line in doc.select("#property-detail-wrap li, #property-address-wrap li"):
        key = fold(text(line.strong)).rstrip(": ")
        value = text(line.span)
        if value and key in {
            "id de propiedad",
            "precio",
            "metros de construccion",
            "dormitorios",
            "banos",
            "garaje",
            "tipo de propiedad",
            "transaccion",
            "ciudad",
            "sector",
            "provincia",
            "area del terreno",
            "tamano de propiedad",
            "medio bano",
            "antiguedad",
        }:
            labels[key] = value
    if not doc.h1 or not listing or not labels:
        raise ValueError("Ficha Arrienda y Vende sin encabezado o tabla")
    coords = listing.get("geo") or {}
    offer = listing.get("offers") or {}
    if not isinstance(offer, dict):
        offer = {}
    desc = doc.select_one("#property-description-wrap .description-content")
    return {
        "canonical_url": link,
        "title": clean_text(text(doc.h1)),
        "source_listing_id": labels.get("id de propiedad"),
        "description": clean_text("\n".join(desc.stripped_strings) if desc else listing.get("description")),
        "price_raw": labels.get("precio"),
        "price_currency": offer.get("priceCurrency"),
        "property_type_raw": labels.get("tipo de propiedad"),
        "operation_raw": labels.get("transaccion"),
        "latitude": coords.get("latitude"),
        "longitude": coords.get("longitude"),
        "city": labels.get("ciudad"),
        "sector_raw": labels.get("sector"),
        "bedrooms": labels.get("dormitorios"),
        "bathrooms": labels.get("banos"),
        "parking_spaces": labels.get("garaje"),
        "construction_area_raw": labels.get("metros de construccion"),
        "total_area_raw": labels.get("tamano de propiedad"),
        "land_area_raw": labels.get("area del terreno"),
        "half_bathrooms": labels.get("medio bano"),
        "bathrooms_separate": labels.get("medio bano") is not None,
        "age_years_declared": labels.get("antiguedad"),
    }
