"""Inventario de evidencia propia y proyección de hechos inmobiliarios.

Encargo del 30 de noviembre: recapturar precios históricos y conservar solo
hechos observados, con su identificación, fecha, procedencia y decisión.
"""

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pandas as pd

from .common import canonical, fold, uid
from .geography import pin
from .growth_candidates import identity
from .growth_fields import property_from_snapshot
from .parsers import classify, price
from .training_import import Territory, csv_rows

BASE = "2026-11-25"
PREVIOUS = "2026-11-25-ampliado"
CUT = "2026-11-30-remediado"
RESERVE = {"reserva_duplicado_probable", "reserva"}
GEO_JSONL = f"data/imports/{BASE}/verificacion_geo.jsonl"
PLUS_CSV = f"data/imports/{BASE}/plusvalia_norte_ml.csv"
PHYSICAL = (
    "construction_m2", "land_m2", "total_m2", "usable_area_m2", "terrace_area_m2", "patio_area_m2",
    "bedrooms", "full_bathrooms", "half_bathrooms", "parking_spaces", "age_years",
    "property_condition", "unit_floor", "floors", "hoa_monthly_usd",
    "elevator", "gated", "security_24h", "terrace", "balcony", "patio", "storage", "pool", "gym",
)
CONTACT_VALUE = re.compile(
    r"(?i)[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?:\+?593[ -]?(?:9|2)|(?<!\d)0[29])(?:[ .()\-]*\d){7,9}(?!\d)"
    r"|\b(?:whatsapp|mailto:|tel:|contacto\s*[:=]|agente\s*[:=]|asesor[ao]?\s*[:=])"
)
MARKUP = re.compile(r"(?i)<\s*/?\s*[a-z][a-z0-9]*(?:[\s/>])")
PRIVATE_URL = re.compile(r"\b(?:whatsapp|tel[eé]fono|celular|cont[aá]ctanos|asesor[ao]?|agente inmobiliari[oa])\b", re.I)
RENT = re.compile(r"\b(?:arriendo|alquiler|renta)\b")
LAND = re.compile(r"\bterrenos?\b")
RENT_OFFER = re.compile(
    r"\b(?:se (?:arrienda|alquila|renta)|en (?:arriendo|alquiler|renta)|"
    r"(?:de|para) (?:arriendo|alquiler|renta)|(?:vendo|venta)\s+(?:y|o)\s+(?:arrienda|arriendo|renta|alquiler)|"
    r"(?:arriendo|alquiler|renta)\s+(?:y|o)\s+(?:vendo|venta)|"
    r"(?:arriendo|alquiler|renta)\s+(?:mensual|usd|\$))\b"
)
LAND_ONLY = re.compile(r"^(?:(?:venta|vendo|se vende|en)\s+(?:de\s+)?)?(?:terreno|lote)\b")
HOUSE_LOT = re.compile(r"\b(?:terreno|lote|area (?:de |del )?terreno)\b")
UNIT_NO = re.compile(r"\b(?:departamento|suite|unidad|casa)\s*(?:nro\.?|numero|no\.|#)\s*([a-z]?\d{1,4}[a-z]?)\b")
BUILDING = re.compile(r"\b(?:edificio|torre)\s+([a-z][a-z0-9]+(?:\s+[a-z][a-z0-9]+){0,2})")
DESCRIPTORS = set(
    """venta casa casas departamento departamentos apartamento suite duplex penthouse piso planta baja
    alta niveles remodelada remodelado nueva nuevo estrenar dormitorio dormitorios habitacion habitaciones
    construccion construida terreno lote superficie total cubierta util patio terraza balcon bodega
    estacionamiento parqueadero parqueaderos parqueo garaje bano banos completo completos social jardin
    ascensor piscina gimnasio seguridad vigilancia conjunto privado urbanizacion condominio edificio
    torre norte urbano residencial vista salon comedor cocina independiente lavanderia jardin comunal
    estudio oportunidad credito hipotecario negociable mascotas cerca sector prime porche piscina
    panoramica esquinera esquinero frontal posterior interior alicuota vivienda amplios amplia amplia
    iluminado iluminada espacios walking closet tranquilo acceso vehicular guardiania acabados granito
    sala familiar chimenea jacuzzi terraza cubierto cubiertos balcones cisterna gas central""".split()
)


def readonly(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def baseline_paths(root):
    previous = root / "data/training" / PREVIOUS
    manifest = json.loads((previous / "manifest.json").read_text("utf-8"))
    return previous, root / manifest["sqlite"]


def snapshots(path):
    with closing(readonly(path)) as db:
        for row in db.execute(
            "SELECT s.*, l.source, l.canonical_url, l.source_listing_id AS listing_native "
            "FROM listing_snapshots s JOIN listings l USING(listing_id) ORDER BY s.scraped_at_utc, s.internal_id"
        ):
            meta = dict(row)
            payload = json.loads(meta.pop("payload"))
            yield {**payload, **meta, "payload_ok": uid(payload) == meta["content_hash"]}


def geo_captures(root):
    for i, line in enumerate((root / GEO_JSONL).read_text("utf-8").splitlines(), 1):
        record = json.loads(line)
        if record["estado"] == "verificado" and record.get("raw"):
            raw = record["raw"]
            url = canonical(raw.get("canonical_url") or record["url"])
            at = record["observado_utc"]
            yield {
                **raw, "source": "geo", "canonical_url": url, "url": record["url"],
                "scraped_at_utc": at, "internal_id": uid(GEO_JSONL, i, url, at),
                "listing_id": uid("geo", url), "run_id": None, "evidence_row": i,
                "content_hash": uid(raw), "payload_ok": True,
            }


def evidence_key(source, url, at, kind, amount):
    return source, canonical(url), at[:10], kind, amount


def price_key(raw):
    kind, op = classify(raw.get("property_type_raw"), raw.get("operation_raw"), raw.get("title"), raw.get("description"))
    if op == "venta" and not raw.get("retired") and not raw.get("multiple_offers"):
        amount = price(raw.get("price_raw"), raw.get("price_currency"))[0]
        return evidence_key(raw["source"], raw["canonical_url"], raw["scraped_at_utc"], kind, amount)
    return None


def original_inventory(root):
    previous, snapshot = baseline_paths(root)
    master = pd.read_csv(previous / "viviendas_limpias.csv", low_memory=False)
    own = {price_key(raw) for raw in snapshots(snapshot)}
    geo = {price_key(raw) for raw in geo_captures(root)}
    history = pd.read_csv(previous / "price_history.csv", keep_default_na=False)
    history_keys = {
        (r.property_id, r.url, r.capture_at[:10], r.price_usd)
        for r in history.itertuples() if r.evidence == Path(PLUS_CSV).name
    }
    master["evidencia_precio_anterior"] = [
        "sqlite" if (key := evidence_key(r.source, r.canonical_url, r.capture_date, r.property_type, r.price_usd)) in own
        else "jsonl" if key in geo
        else "csv_plusvalia" if (r.property_id, r.canonical_url, r.capture_date, r.price_usd) in history_keys
        else "sin_acreditar"
        for r in master.itertuples()
    ]
    master["caso_renta"] = master.canonical_url.map(lambda u: bool(RENT.search(url_words(u))))
    master["caso_terreno"] = master.canonical_url.map(lambda u: bool(LAND.search(url_words(u))))
    return master


def url_words(url):
    return fold(unquote(urlsplit(url).path).replace("-", " "))


def public_url(url, base=None):
    try:
        link = canonical(url, base)
    except (TypeError, ValueError):
        return None
    parts = urlsplit(link)
    path = unquote(parts.path)
    # El último número de una URL de ficha puede ser el ID nativo del portal.
    scan = re.sub(r"(?:/|-)\d{5,}(?:\.html)?/?$", "", path)
    if CONTACT_VALUE.search(scan) or MARKUP.search(path) or PRIVATE_URL.search(path.replace("-", " ")):
        return None
    if parts.query and not re.fullmatch(r"(?:[\w-]+=[\w-]+)(?:&[\w-]+=[\w-]+)*", parts.query):
        return None
    if CONTACT_VALUE.search(unquote(parts.query)):
        return None
    return link


def source_for(row, hosts):
    return row.get("source") or hosts.get(urlsplit(row["url"]).hostname)


def capture_targets(c):
    """990 precios sin captura concordante y expedientes concretos de revisión."""
    root = c["root"]
    master = original_inventory(root)
    historical = master[master.geo_band.eq("norte") & master.evidencia_precio_anterior.eq("csv_plusvalia")]
    if len(master) != 1689 or len(historical) != 990 or not historical.source.eq("plusvalia").all():
        raise ValueError("Cambió el inventario histórico esperado de Plusvalía")
    imported = {canonical(r["url"]) for r in csv_rows(root / PLUS_CSV)}
    if not set(historical.canonical_url).issubset(imported):
        raise ValueError("Hay objetivos que no se identificaron en el CSV histórico")
    previous, snapshot = baseline_paths(root)
    known = {identity(r["source"], r["canonical_url"]) for r in snapshots(snapshot)}
    known.update(identity(r["source"], r["canonical_url"]) for r in geo_captures(root))
    targets = {s: {} for s, spec in c["sources"].items() if spec.get("enabled")}
    hosts = {urlsplit(c["sources"][s]["base"]).hostname: s for s in targets}

    def queue(source, url, group):
        if source in targets and (link := public_url(url, c["sources"][source]["base"])):
            targets[source].setdefault(link, group)

    for r in historical.itertuples():
        queue(r.source, r.canonical_url, "plusvalia_990")
    priority = (
        master.caso_renta | master.caso_terreno | master.price_usd.lt(12000)
        | master[["construction_m2", "total_m2", "land_m2"]].gt(5000).any(axis=1)
    )
    for r in master.loc[priority | master.geo_basis.eq("dos_parroquias_integramente_al_norte")].itertuples():
        if r.geo_band == "norte":
            queue(r.source, r.canonical_url, "anomalia")
    for r in csv_rows(previous / "auditoria/filas_origen.csv"):
        if r["final_status"] in RESERVE and (source := source_for(r, hosts)) in targets:
            if identity(source, r["url"]) not in known:
                queue(source, r["url"], "reserva")
    return targets, known | {identity(r.source, r.canonical_url) for r in master.itertuples()}


class ObservationReader:
    def __init__(self, c):
        self.c = c
        self.territory = Territory(c)
        geo = c["sectors"]
        self.landmarks = geo.get("southern_landmarks", [])
        self.places = {
            name: [name, *geo["aliases"].get(name, []), *geo["sector_export_aliases"].get(name, [])]
            for name in set(
                list(self.territory.names.values()) + geo["included"] + self.territory.blocked
                + list(geo["sector_export_aliases"]) + geo.get("sector_avenues", []) + self.landmarks
                + geo.get("ambiguous_sector_names", []) + ["San Antonio", "Centro Histórico", "Sur de Quito"]
            )
        }
        self.words = DESCRIPTORS | {w for name in self.places for w in fold(name).split()}
        self.place_patterns = {
            name: re.compile(r"(?<!\w)(?:" + "|".join(re.escape(fold(v)) for v in aliases) + r")(?!\w)")
            for name, aliases in self.places.items()
        }

    def matching_places(self, text):
        text = fold(text).replace("-", " ")
        return sorted(k for k, pattern in self.place_patterns.items() if pattern.search(text))

    def observations(self, raw):
        row, problem = property_from_snapshot(raw, self.c)
        title = raw.get("title") or ""
        desc = raw.get("description") or ""
        title_key = fold(title)
        description = fold(desc)
        native = str(raw.get("source_listing_id") or raw.get("listing_native") or "")
        if not re.fullmatch(r"[A-Za-z0-9_\-]{1,70}", native):
            native = None
        point = pin(row.get("latitude"), row.get("longitude"))
        # Solo códigos territoriales, atributos tipados y tokens de vocabulario inmobiliario.
        unit = UNIT_NO.search(title_key + "\n" + description)
        buildings = {
            m[1] for line in (title, raw.get("address_hint") or "", *desc.splitlines()[:3])
            for part in re.split(r"[,/.;:()]|\b(?:con|ubicad[oa]|cuenta|departamento|suite|de venta)\b", fold(line))
            for m in BUILDING.finditer(part.strip())
            if m[1].split()[0] not in {"de", "del", "nuevo", "nueva", "moderno", "esquinero", "con", "en", "que"}
        }
        sale_type, operation = classify(raw.get("property_type_raw"), raw.get("operation_raw"), title, desc)
        claim = self.matching_places(raw.get("sector_raw") or "")
        address = self.matching_places(raw.get("address_hint") or "")
        text_places = self.matching_places(title)
        features = {k: row.get(k) for k in PHYSICAL}
        origins = {k: row.get(k + "_source") for k, v in features.items() if v is not None}
        if row.get("construction_year") is not None and features["age_years"] is not None:
            if raw.get("age_years_declared") is None and origins["age_years"] != "declarada":
                origins["age_years"] = "anio_de_construccion_y_fecha_de_captura"
        return {
            "property_type": sale_type, "operation": operation, "price_usd": row["price_usd"],
            "point": [point.y, point.x] if point else None,
            "pin_valid": point is not None or (row.get("latitude") is None and row.get("longitude") is None),
            "city_ok": fold(raw.get("city")) in {"", "quito", "distrito metropolitano de quito", "dm quito"},
            "claim": claim, "address": address, "title_places": text_places,
            "declared_zone": row["zone"] if row["zone_declared"] and row["zone"] in self.places else None,
            "description_places": self.matching_places("\n".join(desc.splitlines()[:4])),
            "rent_signal": bool(RENT.search(title_key) or RENT_OFFER.search(description)),
            "land_signal": bool(LAND.search(title_key)),
            "lot_of_house": bool(sale_type == "casa" and not LAND_ONLY.search(title_key) and (
                HOUSE_LOT.search(title_key + "\n" + description) or features["land_m2"] is not None
            ) and features["construction_m2"] is not None),
            "unit": unit[1] if unit else None, "native": native,
            "building": uid("edificio", next(iter(buildings))) if len(buildings) == 1 else None,
            "title_tokens": " ".join(w for w in re.findall(r"[a-z]+", title_key) if w in self.words),
            "description_tokens": " ".join(w for w in re.findall(r"[a-z]+", description) if w in self.words)[:2000],
            "title_digest": uid(title_key) if len(title_key.split()) >= 5 else None,
            "description_digest": uid(description) if len(description) >= 180 else None,
            "features": features, "origins": origins, "quality_flags": sorted(row["quality_flags"]),
            "problem": list(problem) if problem else None,
        }
