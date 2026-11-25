import json
import re
from urllib.parse import urlsplit

from bs4 import BeautifulSoup

from .common import canonical, clean_text, fold, sectors_in
from .geography import boundaries, northern_claim, pin, secondary_polygon
from .public_sources import (
    arrienda_detail,
    arrienda_page,
    doomos_detail,
    doomos_page,
    icasas_detail,
    icasas_page,
    pichincha_detail,
    pichincha_page,
    plus_detail,
    plus_page,
    tupropiedad_detail,
    tupropiedad_page,
)


class StructureError(ValueError):
    """La respuesta no contiene la estructura de catálogo o ficha esperada."""


def soup(content):
    return BeautifulSoup(content, "lxml", from_encoding="utf-8" if isinstance(content, bytes) else None)


def txt(node):
    return node.get_text(" ", strip=True) if node else None


def listing_ld(doc):
    for tag in doc.select('script[type="application/ld+json"]'):
        try:
            obj = json.loads(tag.string or "")
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("@type") == "RealEstateListing":
            return obj
    return {}


def next_url(link, base):
    return canonical(link["href"], base) if link and link.has_attr("href") else None


def geo_page(content, url, kind, geo):
    doc = soup(content)
    cards, branches = [], []
    names = geo["secondary"] if geo["study_area"] == "secondary" else geo["included"]
    if kind == "directory":
        for a in doc.select('a[href^="/propiedades/quito/"]'):
            path = a["href"]
            if re.fullmatch(r"/propiedades/quito/[^/?]+", path) and sectors_in(
                path.split("/")[-1], geo, names
            ):
                branches.append(("area", canonical(path, url)))
        if not branches:
            raise StructureError("Directorio sin enlaces de sectores configurados")
        return [], None, list(dict.fromkeys(branches))
    if kind == "area":
        for a in doc.select("a[href]"):
            if re.fullmatch(
                re.escape(urlsplit(url).path.rstrip("/")) + r"/(?:casas|departamentos)-en-venta", a["href"]
            ):
                branches.append(("sector", canonical(a["href"], url)))
    pins = {}
    if kind == "broad":
        # Solo JSON inerte del HTML público. Se extraen exclusivamente ID y posición.
        for tag in doc.find_all("script"):
            data = (tag.string or "").strip().removesuffix(";")
            if not data.startswith("self.__next_f.push(") or "longitude" not in data:
                continue
            try:
                chunk = json.loads(data[len("self.__next_f.push(") : -1])[1]
                for m in re.finditer(r'"initial"\s*:\s*(?=\[)', chunk):
                    objects, _ = json.JSONDecoder().raw_decode(chunk[m.end() :])
                    for obj in objects:
                        if isinstance(obj, dict) and obj.get("id"):
                            pins[str(obj["id"])] = pin(obj.get("latitude"), obj.get("longitude"))
            except (ValueError, TypeError, IndexError):
                continue
    for a in doc.select('article.aents-property-card a[href^="/propiedad/"]'):
        title = txt(a.select_one("h3"))
        if not title:
            continue
        href = a["href"]
        if not re.fullmatch(r"/propiedad/\d+", href):
            continue
        label = txt(a.select_one("p.text-textMuted")) or ""
        card = {"title": clean_text(title), "price_raw": txt(a.select_one("p span")), "category": label}
        # En catálogos municipales la tarjeta sirve solo para priorizar candidatos.
        point = pins.get(href.split("/")[-1])
        candidate = True
        if kind == "broad" and point:
            shapes, line = boundaries(geo["_folder"])
            margin = geo.get("collection_margin_m", geo["border_m"]) / 110574
            spatial = point.y >= line - margin and any(g.distance(point) <= margin for g in shapes.values())
            candidate = (
                secondary_polygon(geo["_folder"]).distance(point) <= margin
                if geo["study_area"] == "secondary"
                else spatial or northern_claim(title, geo)
            )
            card.update(latitude=point.y, longitude=point.x)
        cards.append(
            (
                canonical(href, url),
                card,
                candidate,
                "candidato" if candidate else "pin de tarjeta fuera del área",
            )
        )
    nxt = next_url(doc.select_one('a[aria-label="Página siguiente"][href]'), url)
    if not cards and not any(
        x in fold(txt(doc.select_one("main")))
        for x in ("no hay propiedades", "sin resultados", "no encontramos")
    ):
        raise StructureError("Catálogo sin tarjetas reconocibles")
    return cards, nxt, list(dict.fromkeys(branches))


def geo_detail(content, url):
    doc = soup(content)
    j = listing_ld(doc)
    h = doc.select_one("main h1")
    if not j or not h:
        raise StructureError("Falta RealEstateListing o el encabezado de ficha")
    canonical_url = canonical(j["url"], url)
    match = re.fullmatch(r"/propiedad/(\d+)", urlsplit(canonical_url).path)
    if not match:
        raise StructureError("Identidad de ficha Geo no reconocida")
    offers = j.get("offers") or {}
    multiple = isinstance(offers, list)
    offer = (offers[0] if offers else {}) if multiple else offers
    item = offer.get("itemOffered") or {}
    addr = item.get("address") or {}
    tags = [txt(x) for x in h.parent.select("div:first-child > span") if txt(x) not in {"·", None}]
    header = h.find_previous_sibling("div")
    labels = [txt(x) for x in header.select("span") if txt(x) != "·"] if header else tags
    size = item.get("floorSize") or {}
    attrs = {x.get("name"): x.get("value") for x in item.get("amenityFeature", []) if x.get("name")}
    place = item.get("containedInPlace") or {}
    coords = item.get("geo") or {}
    return {
        "canonical_url": canonical_url,
        "source_listing_id": match[1],
        "title": clean_text(j.get("name")),
        "description": clean_text(j.get("description")),
        "operation_raw": " ".join(labels[1:]) or None,
        "property_type_raw": labels[0] if labels else None,
        "schema_type": item.get("@type"),
        "price_raw": str(offer["price"]) if offer.get("price") is not None else None,
        "price_currency": offer.get("priceCurrency"),
        "multiple_offers": multiple and len(offers) > 1,
        "total_area_raw": f"{size['value']} {size.get('unitText', '')}" if "value" in size else None,
        "city": addr.get("addressLocality"),
        "province": addr.get("addressRegion"),
        "sector_raw": clean_text(place.get("name")),
        "address_hint": clean_text(addr.get("streetAddress")),
        "latitude": coords.get("latitude"),
        "longitude": coords.get("longitude"),
        "bedrooms": item.get("numberOfBedrooms"),
        "bathrooms": item.get("numberOfBathroomsTotal"),
        "parking_spaces": attrs.get("Parqueaderos"),
        "features": attrs,
        "published_at": j.get("datePosted"),
        "updated_at": j.get("dateModified"),
    }


def virtux_page(content, url, kind, geo):
    doc = soup(content)
    cards = []
    for block in doc.select(".item-listing-wrap"):
        a = block.select_one("a.listing-featured-thumb[href]")
        if a:
            cards.append(
                (
                    canonical(a["href"], url),
                    {
                        "title": clean_text(txt(block.select_one(".item-title"))),
                        "price_raw": txt(block.select_one(".item-price")),
                    },
                    True,
                    "catálogo venta",
                )
            )
    arrow = doc.select_one(".page-link .icon-arrow-right-1")
    if not cards:
        raise StructureError("Catálogo Virtux sin tarjetas")
    return cards, next_url(arrow.parent if arrow else None, url), []


def virtux_detail(content, url):
    doc = soup(content)
    j = listing_ld(doc)
    labels = {}
    for li in doc.select("#property-detail-wrap li, #property-address-wrap li"):
        k, v = txt(li.strong), txt(li.span)
        if k and v:
            labels[fold(k.strip(": "))] = v
    if not doc.h1 or not labels or (not labels.get("id de propiedad") and not j.get("url")):
        raise StructureError("Ficha Virtux sin identidad o campos reconocibles")
    meta = lambda p: (doc.select_one(f'meta[property="{p}"]') or {}).get("content")
    link = doc.select_one('link[rel="canonical"]')
    features = [txt(t) for t in doc.select("#property-features-wrap li")]
    desc = doc.select_one("#property-description-wrap .description-content")
    return {
        "canonical_url": next_url(link, url) or url,
        "source_listing_id": labels.get("id de propiedad"),
        "latitude": (j.get("geo") or {}).get("latitude"),
        "longitude": (j.get("geo") or {}).get("longitude"),
        "title": clean_text(txt(doc.h1)),
        "description": clean_text(desc.get_text("\n", strip=True) if desc else j.get("description")),
        "property_type_raw": labels.get("tipo de propiedad"),
        "operation_raw": labels.get("estado de la propiedad"),
        "price_raw": labels.get("precio"),
        "price_currency": (j.get("offers") or {}).get("priceCurrency"),
        "sector_raw": labels.get("zona"),
        "city": labels.get("ciudad"),
        "province": labels.get("provincia"),
        "bedrooms": labels.get("habitaciones"),
        "bathrooms": labels.get("banos"),
        "parking_spaces": labels.get("garaje"),
        "construction_year": labels.get("ano construido"),
        "total_area_raw": labels.get("tamano de propiedad"),
        "land_area_raw": labels.get("area del terreno"),
        "features": features,
        "published_at": meta("article:published_time"),
        "updated_at": meta("article:modified_time"),
    }


def ac_page(content, url, kind, geo):
    doc = soup(content)
    cards = []
    for block in doc.select(".wdk-listings-results .wdk-listing-card"):
        a = block.select_one(".wdk-title h2 a[href]")
        if a and "/wdk-listing/" in a["href"]:
            card = {
                "title": clean_text(txt(a)),
                "price_raw": txt(block.select_one(".wdk-field-6")),
                "city": txt(block.select_one(".wdk-field-location_id")),
            }
            cards.append((canonical(a["href"], url), card, True, "catálogo de venta AC"))
    if not cards:
        raise StructureError("Sin tarjetas reconocidas de AC")
    nxt = next((a for a in doc.select("a.next.page-numbers[href]") if "siguiente" in fold(txt(a))), None)
    return cards, next_url(nxt, url), []


def ac_detail(content, url):
    doc = soup(content)
    labels = {
        fold(txt(e.select_one(".field_label"))).strip(": "): txt(e.select_one(".field_value"))
        for e in doc.select("div.field-group")
    }
    native = (
        next((v[7:] for v in doc.body.get("class", []) if re.fullmatch(r"postid-\d+", v)), None)
        if doc.body
        else None
    )
    if not native or not labels or not doc.h1:
        raise StructureError("Ficha AC sin identidad o tabla de atributos")
    title = clean_text(txt(doc.h1))
    box = doc.select_one(".wdk-field-value.TEXTAREA")
    desc = clean_text(box.get_text("\n", strip=True) if box else None)
    lead = (desc or "").splitlines()[0] if desc else ""
    categories = r"\b(casa|departamento|suite|terreno|edificio|oficina|local comercial|bodega)\b"
    in_title = re.search(categories, fold(title))
    in_description = re.search(categories, fold(lead))
    typ = in_title[1] if in_title and in_description and in_title[1] == in_description[1] else None
    zone = next(
        (line for line in (desc or "").splitlines()[:6] if re.search(r"\bsector\b|📍", line, re.IGNORECASE)),
        None,
    )
    canonical_url = next_url(doc.select_one('link[rel="canonical"]'), url) or url
    return {
        "canonical_url": canonical_url,
        "source_listing_id": native,
        "title": title,
        "description": desc,
        "property_type_raw": typ,
        "type_basis": [title, lead],
        "operation_raw": labels.get("proposito"),
        "price_raw": labels.get("precio de venta"),
        "sector_raw": zone,
        "total_area_raw": labels.get("area total"),
        "usable_area_raw": labels.get("area habitable"),
        "construction_area_raw": labels.get("area de construccion"),
        "land_area_raw": labels.get("area de terreno"),
        "bedrooms": labels.get("dormitorios"),
        "bathrooms": labels.get("banos"),
        "half_bathrooms": labels.get("bano social"),
        "parking_spaces": labels.get("parqueaderos"),
        "age_years_declared": labels.get("antiguedad"),
        "hoa_fee_raw": labels.get("alicuota"),
        "features": [
            txt(label)
            for label in doc.select("div.field-group:has(.field_checkbox_success) .field_label")
            if txt(label)
        ],
    }


ADAPTERS = {
    "geo": (geo_page, geo_detail),
    "virtux": (virtux_page, virtux_detail),
    "ac": (ac_page, ac_detail),
    "plusvalia": (plus_page, plus_detail),
    "tupropiedad": (tupropiedad_page, tupropiedad_detail),
    "pichincha": (pichincha_page, pichincha_detail),
    "icasas": (icasas_page, icasas_detail),
    "doomos": (doomos_page, doomos_detail),
    "arriendayvende": (arrienda_page, arrienda_detail),
}
