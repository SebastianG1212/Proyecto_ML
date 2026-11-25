"""Homologación de los tres insumos y verificación territorial del conjunto de entrenamiento."""

import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pyarrow.parquet as pq
from shapely.ops import unary_union

from .common import canonical, fold, terms_in, uid
from .geography import boundaries, pin
from .parsers import count_from
from .processing import checks, normalize_one
from .schema import AMENITIES

NORTH_FILE = "norte_quito_ventas_2026-11-25.csv"
PLUS_FILE = "plusvalia_norte_ml.csv"
BASE_FILE = "unique_properties.parquet"
NUMERIC = (
    "total_m2",
    "construction_m2",
    "land_m2",
    "bedrooms",
    "bathrooms",
    "half_bathrooms",
    "parking_spaces",
    "age_years",
    "latitude",
    "longitude",
)
EXTRA = (
    "usable_area_m2",
    "terrace_area_m2",
    "patio_area_m2",
    "storage_area_m2",
    "parking_area_m2",
    "floors",
    "construction_year",
    "property_condition",
    "hoa_monthly_usd",
    *AMENITIES,
)
RECORD = ("source", "property_type", "price_usd", "title", *NUMERIC, *EXTRA)
AREAS = ("total_m2", "construction_m2", "land_m2")
METRES_PER_DEGREE = 110574.0
SOUTH_M = 1000
SECTOR_ALIASES = {
    "la kennedy": "Kennedy",
    "el inca": "San Isidro del Inca",
    "ponciano": "Ponceano",
    "quito tennis": "Quito Tenis",
}
MULTIPLE = re.compile(
    r"\b(?:renter[ao]s?|multifamiliar|bifamiliar|unifamiliar y comercial|casa comercial|terreno comercial|"
    r"casa terreno|casa o terreno|terreno con casa|comercial o residencia|rentista|uso mixto|"
    r"casa para oficinas|restaurante|sede corporativa|local comercial o departamento|"
    r"familiar o comercial|propiedad comercial|rentable con|remate judicial|derechos y acciones|"
    r"edificio en venta|venta de edificio|o terreno para|(?:dos|tres|cuatro|[2-9]) (?:casas?|departamentos?|suites?)\b|"
    r"departamentos de [1-9] y [1-9]|suites y departamentos|casas (?:vip|de venta)|proyecto (?:de |inmobiliario)|"
    r"arriendo|alquiler|en renta|vendo o arriendo|desde (?:usd|[0-9])|precio por m2|"
    r"mas (?:un )?(?:departamento|suite)|con departamento independiente|proyecto .{0,28} departamentos de)\b"
)


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def numeric(value):
    if value in (None, ""):
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Número no finito: {value!r}")
    return result


def clean_zone(value):
    value = str(value or "").strip()
    return SECTOR_ALIASES.get(fold(value), value)


def original_slug(url):
    slug = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
    return re.sub(r"^vecl[a-z]+-|-\d+\.html$", "", slug).replace("-", " ").replace("sup2", "2").strip()


def meaningful_zone(value):
    return fold(value) not in {"", "unknown", "quito", "norte de quito", "quito norte", "centro norte"}


class Territory:
    def __init__(self, c):
        self.geo = c["sectors"]
        self.shapes, self.cut = boundaries(c["root"] / "config")
        self.urban = unary_union(list(self.shapes.values()))
        proper = {fold(x): x for x in self.geo["included"]}
        self.names = {fold(k): proper.get(fold(k), k.title()) for k in self.shapes}
        self.by_name = {fold(k): poly for k, poly in self.shapes.items()}
        self.blocked = self.geo["excluded"] + self.geo["secondary"] + ["Llano Chico", "Pusuquí", "Sangolquí"]

    def excluded_text(self, zone, other=""):
        return fold(zone) in {"san antonio", "san antonio de pichincha"} or bool(
            terms_in(f"{zone} | {other}", self.blocked)
        )

    def locate(self, r, pins):
        zone = clean_zone(r["zone"])
        title = r.get("title") or ""
        text = r.get("address") or ""
        if self.excluded_text(zone, f"{title} | {text}"):
            return "sector_excluido_o_valle"
        if r.get("city") and fold(r["city"]) not in {"quito", "distrito metropolitano de quito", fold(zone)}:
            return "ciudad_en_conflicto"
        point = pin(r["latitude"], r["longitude"])
        declared = self.by_name.get(fold(zone))
        whole_north = declared is not None and declared.bounds[1] > self.cut and r.get("zone_declared", True)
        if point is None:
            if r["latitude"] is not None or r["longitude"] is not None:
                return "coordenadas_invalidas"
            if not whole_north:
                return "ubicacion_sin_pin_ni_parroquia_inequivoca"
            r.update(
                parish=self.names[fold(zone)],
                sector=zone,
                geo_band="norte",
                geo_basis="parroquia",
                distance_south_m=None,
                pin_ok=False,
            )
            return None
        parish = next((k for k, g in self.shapes.items() if g.covers(point)), None)
        if parish is None:
            return "fuera_de_quito_urbano"
        south = (self.cut - point.y) * METRES_PER_DEGREE
        if south > SOUTH_M:
            return "mas_de_1km_al_sur"
        if self.urban.boundary.distance(point) * METRES_PER_DEGREE < 100 and not whole_north:
            return "borde_urbano_sin_respaldo"
        uncertain_parish = False
        if declared is not None and not declared.covers(point):
            # Un límite entre dos parroquias urbanas no es el límite del estudio.
            offset = declared.distance(point) * METRES_PER_DEGREE
            if offset > 250 or south > 0:
                if (
                    whole_north
                    and self.by_name[fold(parish)].bounds[1] > self.cut
                    and offset <= 1500
                    and south < -1000
                ):
                    uncertain_parish = True
                else:
                    return "sector_y_pin_incompatibles"
        if terms_in(f"{title} | {zone} | {text}", self.geo.get("southern_landmarks", [])):
            return "referencia_meridional_en_conflicto"
        if terms_in(title, self.geo.get("ambiguous_sector_names", [])) and not meaningful_zone(zone):
            return "toponimo_ambiguo"
        if uncertain_parish:
            r.update(
                parish=None,
                sector="Norte urbano (sector sin confirmar)",
                geo_band="norte",
                geo_basis="dos_parroquias_integramente_al_norte",
                distance_south_m=None,
                pin_ok=False,
            )
            r["notes"].append("parroquias cercanas pero discordantes; coordenadas y parroquia omitidas")
            return None
        shared = (
            r.get("known_shared", False) or pins[(r["source"], round(point.y, 5), round(point.x, 5))] >= 3
        )
        if shared and not (whole_north and declared.covers(point) and south <= 0):
            return "pin_repetido_sin_respaldo_parroquial"
        r.update(
            parish=self.names[fold(parish)],
            sector=zone if meaningful_zone(zone) else self.names[fold(parish)],
            geo_band="franja_sur" if south > 0 else "norte",
            distance_south_m=round(south, 2),
            geo_basis="parroquia" if shared else "pin_urbano",
            pin_ok=not shared,
        )
        return None


def previous_record(row):
    r = {k: row.get(k) for k in RECORD}
    zone = row["sector_normalized"]
    if not meaningful_zone(zone):
        zone = ""
    # El campo de Geo puede contar baños completos y sociales como piezas enteras.
    # Solo un desglose explícito permite convertirlo a baños completos.
    desc = fold(row.get("description") or "")
    # Una referencia a un baño de un dormitorio no establece el total del inmueble.
    explicit = re.search(
        r"\b(?:total(?: de)?\s*:?\s*\d+\s+banos? completos?|\d+\s+banos? completos?\s+en total|\d+\s+banos? completos?\s+(?:y|mas|\+)\s+(?:un|\d+)\s+(?:medio bano|bano social))\b",
        desc,
    )
    full = count_from(explicit[0], r"banos? completos?") if explicit else None
    published = r["bathrooms"]
    if published is not None and published % 1 == 0.5 and full is None:
        full = int(published)
        if r["half_bathrooms"] is None:
            r["half_bathrooms"] = 1
    if r["source"] == "ac" and r["half_bathrooms"] is not None:
        full = published
    r["full_bathrooms"] = (
        int(full)
        if full is not None
        and 0 <= full <= 18
        and int(full) == full
        and (published is None or full <= published)
        else None
    )
    evidence = row.get("location_evidence") or ""
    geographic_text = " | ".join(
        filter(None, [row.get("sector_raw"), evidence.partition(" | ")[2], row.get("title")])
    )
    aliases = [key for key, name in SECTOR_ALIASES.items() if fold(name) == fold(zone)]
    r.update(
        zone=zone,
        zone_declared=bool(zone and terms_in(geographic_text, [zone, *aliases])),
        address=evidence,
        city=row.get("city"),
        known_shared=fold(evidence).startswith("pin repetido")
        or "pin_compartido" in str(row.get("quality_flags", ""))
        or row["location_precision"] == "parroquia",
        description=row.get("description") or "",
        price_date=row["scraped_at_utc"][:10],
        price_evidence=BASE_FILE if row.get("property_id") else "normalized_listings.parquet",
        url=row["canonical_url"],
        listing_ids=set(json.loads(row.get("member_listing_ids") or "[]")) | {row["listing_id"]},
        pid_hint=row.get("property_id"),
        notes=[],
        from_base=bool(row.get("property_id")),
    )
    return r


def non_geographic_reason(row, c):
    # La geografía se vuelve a evaluar con la franja acordada. Todas las demás reglas siguen activas.
    for stage, ok, _status, reason, _details in checks({**row, "location_status": "inside"}, c["validation"]):
        if stage != "ubicacion" and not ok:
            return f"ficha_{stage}: {reason}"
    return None


def plus_record(row):
    url = canonical(row["url"])
    path = urlsplit(url).path
    match = re.fullmatch(r"/propiedades/clasificado/(vecl(?:ca|ap)(?:in|pa))-.+-(\d+)\.html", path)
    kind = {"Casas": "casa", "Departamentos": "departamento"}.get(row["tipo_inmueble"])
    if (
        urlsplit(url).hostname not in {"plusvalia.com", "www.plusvalia.com"}
        or not match
        or match[2] != row["id"]
        or kind != ("casa" if match[1].startswith("veclca") else "departamento")
    ):
        raise ValueError(f"Identidad, tipo u operación no verificables en la URL {url}")
    r = {k: None for k in (*NUMERIC, *EXTRA)}
    for k, field in {
        "construction_m2": "area_construccion_m2",
        "total_m2": "area_total_m2",
        "bedrooms": "dormitorios",
        "bathrooms": "banos",
        "half_bathrooms": "medios_banos",
        "parking_spaces": "estacionamientos",
        "age_years": "antiguedad_anios",
        "latitude": "latitud",
        "longitude": "longitud",
    }.items():
        r[k] = numeric(row[field])
    r.update(
        source="plusvalia",
        title=original_slug(url),
        property_type=kind,
        price_usd=numeric(row["precio_usd"]),
        full_bathrooms=r["bathrooms"],
        price_date=row["fecha_extraccion"],
        price_evidence=PLUS_FILE,
        zone=clean_zone(row["zona"]),
        url=url,
        description="",
        listing_ids=set(),
        pid_hint=None,
        from_base=False,
        notes=[],
    )
    return r


def physical_reason(r, c):
    if fold(r.get("title")).startswith(("retirado:", "retirada:")):
        return "anuncio_retirado_en_ficha"
    if MULTIPLE.search(fold(r.get("title") or "")):
        return "operacion_uso_o_unidad_ambigua"
    if r.get("property_type") not in {"casa", "departamento"}:
        return "tipo_no_residencial"
    lo, hi = c["validation"]["price_range"]
    if not r["price_usd"] or not lo <= r["price_usd"] <= hi:
        return "precio_no_valido"
    lo, hi = c["validation"]["area_range"]
    if not any(r[k] is not None for k in ("total_m2", "construction_m2")):
        return "sin_superficie_construida_o_total"
    if any(r[k] is not None and not lo <= r[k] <= hi for k in AREAS):
        return "superficie_por_revisar"
    for k, cap in (
        ("bedrooms", 18),
        ("bathrooms", 18),
        ("half_bathrooms", 12),
        ("parking_spaces", 24),
        ("age_years", 150),
    ):
        v = r[k]
        if v is not None and (not 0 <= v <= cap or (k != "bathrooms" and int(v) != v)):
            return "conteo_o_antiguedad_por_revisar"
    total, built = r["total_m2"], r["construction_m2"]
    if total and built and built > total * 1.05:
        if r["property_type"] == "departamento":
            return "construccion_supera_total_departamento"
        r["total_m2"] = None
        r["notes"].append("total_m2 omitido: menor que la construcción; posible lote de casa en varios pisos")
    return None


def load_inputs(root, folder, c):
    base = pq.read_table(root / "data/final/unique_properties.parquet").to_pylist()
    normalized = pq.read_table(root / "data/normalized/normalized_listings.parquet").to_pylist()
    geo_index = {r["canonical_url"]: r for r in normalized if r["source"] == "geo"}
    members = {}
    records, ledger, blocked = {}, [], {}
    territory = Territory(c)

    def register(src, idx, url, key, identity, link_status=""):
        ledger.append(
            {
                "input_file": src,
                "input_row": idx,
                "url": url,
                "source_id": identity,
                "key": key,
                "link_status": link_status,
                "input_reason": "",
                "final_status": "",
                "property_id": "",
            }
        )
        return ledger[-1]

    for idx, row in enumerate(base, 1):
        key = "base:" + row["property_id"]
        rec = previous_record(row)
        records[key] = rec
        for listing in rec["listing_ids"]:
            members[listing] = key
        register(BASE_FILE, idx, row["canonical_url"], key, row["property_id"])

    verification = folder / "verificacion_geo.jsonl"
    snapshots = (
        {
            j["url"]: j
            for line in verification.read_text(encoding="utf8").splitlines()
            if (j := json.loads(line))
        }
        if verification.exists()
        else {}
    )
    north_seen = set()
    for idx, row in enumerate(csv_rows(folder / NORTH_FILE), 1):
        url = canonical(row["url_anuncio"])
        native = re.fullmatch(r"https://geopropiedadesecuador\.com/propiedad/(\d+)", url)
        if not native or row["fuente"] != "Geo Propiedades Ecuador":
            raise ValueError(f"Identidad Geo inesperada en registro {idx}")
        historical = geo_index.get(url)
        key = members.get(historical["listing_id"]) if historical else None
        key = key or "geo:" + native[1]
        item = register(NORTH_FILE, idx, url, key, native[1], row["estado_reverificacion_enlace"])
        item["input_zone"] = row["sector"]
        if url in north_seen:
            item["input_reason"] = "misma_url_en_csv"
            continue
        north_seen.add(url)
        zone = clean_zone(row["sector"])
        if territory.excluded_text(zone):
            item["input_reason"] = "sector_excluido_o_valle"
            if key in records:
                blocked[key] = "mismo_anuncio_con_sector_excluido_en_csv"
            continue
        check = snapshots.get(url, {})
        if check.get("http_status") in (404, 410):
            blocked[key] = "ficha_retirada"
            item["input_reason"] = blocked[key]
            continue
        doc = historical
        if check.get("estado") == "verificado":
            raw = dict(
                check["raw"],
                source="geo",
                listing_id=uid("geo", url),
                scraped_at_utc=check["observado_utc"],
                url=url,
            )
            if fold(raw.get("title")).startswith(("retirado:", "retirada:")):
                blocked[key] = "anuncio_retirado_en_ficha"
                item["input_reason"] = blocked[key]
                item["link_status"] = "retirado_en_integracion"
                continue
            doc = normalize_one(raw, c)
            item["link_status"] = "verificado_en_integracion"
        if doc is None:
            item["input_reason"] = "sin_ficha_local_para_validar_unidad_y_ubicacion"
            continue
        why = non_geographic_reason(doc, c)
        if why:
            item["input_reason"] = why
            if key in records and records[key]["url"] == url:
                blocked[key] = why
            continue
        if doc["property_type"] != row["tipo"]:
            item["input_reason"] = "tipo_distinto_entre_ficha_y_csv"
            if key in records and records[key]["url"] == url:
                blocked[key] = item["input_reason"]
            continue
        is_base = key in records and records[key]["from_base"]
        if is_base and records[key]["url"] != url:
            # El archivo original ya consolidó esta URL como miembro de otro representante.
            item["input_reason"] = "miembro_de_grupo_previo"
            continue
        rec = records[key] if is_base and check.get("estado") != "verificado" else previous_record(doc)
        if check.get("estado") == "verificado":
            rec["price_evidence"] = "verificacion_geo.jsonl"
        if is_base:
            old = records[key]
            rec.update(from_base=True, pid_hint=old["pid_hint"], listing_ids=old["listing_ids"])
        if meaningful_zone(zone):
            rec["zone"] = zone
            rec["zone_declared"] = True
        if (
            check.get("estado") != "verificado"
            and historical
            and historical["location_precision"] == "parroquia"
        ):
            rec["known_shared"] = True
        external_price = numeric(row["precio_usd"])
        if rec["price_usd"] != external_price:
            rec["notes"].append(f"precio CSV {external_price:g}; se utilizó la ficha de {rec['price_date']}")
        # Solo se completan campos numéricos rotulados y compatibles para la misma URL.
        for field, column in (
            ("construction_m2", "area_construccion_m2"),
            ("land_m2", "area_terreno_m2"),
            ("total_m2", "area_publicada_m2"),
            ("bedrooms", "dormitorios"),
            ("bathrooms", "banos"),
            ("parking_spaces", "estacionamientos"),
        ):
            value = numeric(row[column])
            if rec[field] is None and value is not None:
                rec[field] = value
                rec["notes"].append(f"{field} completado con CSV Geo")
        records[key] = rec

    for idx, row in enumerate(csv_rows(folder / PLUS_FILE), 1):
        key = "plusvalia:" + row["id"]
        item = register(PLUS_FILE, idx, row["url"], key, row["id"])
        item.update(input_zone=row["zona"], source_boundary_flag=row["zona_limite"])
        if key in records:
            item["input_reason"] = "mismo_id_en_csv"
            continue
        records[key] = plus_record(row)
    pins = Counter()
    for r in records.values():
        pt = pin(r["latitude"], r["longitude"])
        if pt is not None:
            pins[r["source"], round(pt.y, 5), round(pt.x, 5)] += 1
    corrections = folder / "revision_campos.csv"
    reviewed = {row["url"]: row for row in csv_rows(corrections)} if corrections.exists() else {}
    for key, rec in records.items():
        rec["key"] = key
        review = reviewed.get(rec["url"])
        if review:
            rec["notes"].append(review["evidence"])
            if review["exclusion"]:
                blocked[key] = review["exclusion"]
            else:
                changed = json.loads(review["fields"])
                if set(changed) - set(NUMERIC) - {"full_bathrooms"}:
                    raise ValueError("Campo fuera de la revisión física admitida.")
                rec.update(changed)
        reason = blocked.get(key) or physical_reason(rec, c) or territory.locate(rec, pins)
        if reason:
            blocked[key] = reason
    return ({key: r for key, r in records.items() if key not in blocked}, ledger, blocked, members)
