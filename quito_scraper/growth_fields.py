"""Lectura de atributos observados y validación de candidatos residenciales."""

import json
import math
import re

from .common import fold, sectors_in
from .parsers import area_value, count_from, count_value, number
from .processing import AMENITY_LABELS, ANCILLARY_AREA, RAW_FOR_AREA, checks, normalize_one
from .schema import AMENITIES
from .training_import import MULTIPLE, clean_zone, meaningful_zone, previous_record

FIELD_ORIGINS = (
    "construction_m2",
    "total_m2",
    "land_m2",
    "usable_area_m2",
    "terrace_area_m2",
    "patio_area_m2",
    "bedrooms",
    "full_bathrooms",
    "half_bathrooms",
    "parking_spaces",
    "age_years",
    "construction_year",
    "floors",
    "unit_floor",
    "property_condition",
    "hoa_monthly_usd",
    "unit_type",
    "view",
    "is_preventa",
    *AMENITIES,
)
EXTRA_OBSERVED = ("unit_floor", "unit_type", "view", "is_preventa")


def explicit_baths(text):
    clean = fold(text)
    totals = set()
    # Cantidades de la distribución general. Un baño de un dormitorio queda fuera.
    for line in text.splitlines():
        line = fold(line).strip("•-: ")
        for pattern in (
            r"^(\d+|dos|tres|cuatro|cinco|seis)\s+banos?\s+completos?\b(?!\s+(?:en|del?)\s+dormitorio)",
            r"\b(?:total|cuenta con|distribucion|contiene)(?: de)?\s*[:=]?\s*(\d+|dos|tres|cuatro|cinco)\s+banos?\s+completos?\b",
            r"\b(\d+|dos|tres|cuatro|cinco)\s+banos? completos?\s+(?:y|mas|\+)\s+(?:un|1|\d+)\s+(?:bano social|medio bano)\b",
        ):
            totals.update(count_value(m) for m in re.findall(pattern, line))
    fractions = {
        count_value(m) for m in re.findall(r"\b(\d+[.,]5)\s+banos?(?:\s+(?:en total|totales?))?\b", clean)
    }
    fractions.update(
        count_value(m) + 0.5
        for m in re.findall(r"\b(\d+|dos|tres|cuatro|cinco)\s+banos?\s+(?:y|más)\s+(?:medio|1/2)\b", clean)
    )
    if len(fractions) == 1:
        complete = int(next(iter(fractions)))
        if not totals or totals == {complete}:
            return complete, 1
    full = next(iter(totals)) if len(totals) == 1 else None
    half = count_from(text, r"(?:medios?\s+banos?|banos?\s+social(?:es)?)")
    if half is None and re.search(r"\b(?:y|mas|\+)\s+(?:un|1)\s+(?:medio bano|bano social)\b", clean):
        half = 1
    return full, half


def describe_unit(title, description):
    corpus = fold(title + "\n" + description)
    heading = fold(title)
    units = {
        k
        for k, p in (("suite", r"\bsuite\b"), ("penthouse", r"\bpent\s?house\b"), ("duplex", r"\bduplex\b"))
        if re.search(p, heading)
    }
    floor = re.search(
        r"\b(?:ubicad[oa] en (?:el )?|departamento (?:en )?|unidad (?:en )?)(?:el )?piso\s*(\d{1,2})\b",
        corpus,
    )
    if not floor:
        floor = re.search(r"\bpiso\s*(\d{1,2})\b", heading)
    ground = bool(re.search(r"\b(?:departamento|suite|unidad)\s+(?:en\s+)?planta baja\b", heading))
    view = (
        True
        if re.search(
            r"\b(?:con|tiene|incluye|cuenta con)\s+vista (?:panoramica|privilegiada|a la ciudad|al pichincha)\b",
            corpus,
        )
        else None
    )
    presale = bool(re.search(r"\b(?:preventa|en planos|en construccion|entrega futura)\b", heading))
    return {
        "unit_type": next(iter(units)) if len(units) == 1 else None,
        "unit_floor": int(floor[1]) if floor else (0 if ground else None),
        "view": view,
        "is_preventa": True if presale else None,
    }


def resolve_field_evidence(raw, row):
    description = raw.get("description") or ""
    full, half = explicit_baths(description)
    published = row["bathrooms"]
    if raw.get("bathrooms_separate") or (raw["source"] == "ac" and raw.get("half_bathrooms") is not None):
        structured = count_value(raw.get("bathrooms"))
        if structured is not None and structured == int(structured):
            row.update(full_bathrooms=int(structured), full_bathrooms_source="structured")
    elif full is not None and (published is None or full <= published):
        row.update(full_bathrooms=int(full), full_bathrooms_source="text_parsed")
    elif published is not None and published % 1 == 0.5:
        row.update(
            full_bathrooms=int(published),
            full_bathrooms_source=("structured" if raw.get("bathrooms") is not None else "text_parsed"),
        )
    explicit_half = count_value(raw.get("half_bathrooms"))
    if explicit_half is not None:
        row["half_bathrooms_source"] = "structured"
    elif half is not None:
        row.update(half_bathrooms=int(half), half_bathrooms_source="text_parsed")
    elif row["half_bathrooms"] is not None:
        row["half_bathrooms_source"] = "text_parsed"
    for key, original in {**RAW_FOR_AREA, **ANCILLARY_AREA}.items():
        if row.get(key) is not None:
            row[key + "_source"] = (
                "structured" if original in (raw.get("structured_areas_m2") or {})
                or area_value(raw.get(original)) is not None else "text_parsed"
            )
    for key in ("bedrooms", "parking_spaces"):
        if row.get(key) is not None:
            row[key + "_source"] = "structured" if count_value(raw.get(key)) is not None else "text_parsed"
    for key, evidence in (
        ("age_years", "age_years_declared"),
        ("construction_year", "construction_year"),
        ("hoa_monthly_usd", "hoa_fee_raw"),
    ):
        if row.get(key) is not None:
            row[key + "_source"] = "structured" if raw.get(evidence) is not None else "text_parsed"
    corpus = fold(description)
    if row["age_years"] is None:
        explicit = re.search(
            r"\b(?:antiguedad|edad de (?:la casa|la vivienda|el departamento))\s*[:=]\s*(\d{1,3})\b(?!\s*(?:meses|dias|[.,]\d))",
            corpus,
        )
        if explicit and 0 <= int(explicit[1]) <= 150:
            row.update(age_years=int(explicit[1]), age_years_source="text_parsed")
    if row["construction_m2"] is None:
        areas = {
            number(x)
            for x in re.findall(
                r"\b(?:area|superficie)\s+(?:de )?(?:construccion\s+)?cubierta\s*[:=]?\s*(\d+(?:[.,]\d+)*)\s*m2\b",
                corpus,
            )
        }
        if len(areas) == 1 and (area := next(iter(areas))) is not None and area > 0:
            row.update(construction_m2=area, construction_m2_source="text_parsed")
    if raw.get("hoa_monthly_usd") is not None:
        row.update(hoa_monthly_usd=raw["hoa_monthly_usd"], hoa_monthly_usd_source="structured")
    row.update(describe_unit(raw.get("title") or "", raw.get("description") or ""))
    floor = count_value(raw.get("unit_floor_declared"))
    if floor is not None and floor == int(floor) and -10 <= floor <= 100:
        row["unit_floor"] = int(floor)
    if row["is_preventa"] is None and fold(row.get("property_condition")) == "en construccion":
        row["is_preventa"] = True
    for key in (*EXTRA_OBSERVED, "floors", "property_condition", *AMENITIES):
        if row.get(key) is not None:
            row[key + "_source"] = "text_parsed"
    explicit_features = raw.get("features") or ()
    for k, label in AMENITIES.items():
        labels = AMENITY_LABELS.get(k, (fold(label),))
        if row.get(k) is not None and (
            isinstance(explicit_features, dict)
            and any(
                fold(v) in labels and fold(str(b)) in (
                    {"si", "true", "1"} if row[k] else {"no", "false", "0"}
                ) for v, b in explicit_features.items()
            )
            or isinstance(explicit_features, list)
            and row[k] is True and any(fold(v) in labels for v in explicit_features)
        ):
            row[k + "_source"] = "structured"
    if floor is not None and row.get("unit_floor") == floor:
        row["unit_floor_source"] = "structured"
    if raw.get("floors_declared") is not None and row.get("floors") == count_value(raw["floors_declared"]):
        row["floors_source"] = "structured"


def growth_validate(row, norm, config):
    validation = config["validation"]
    price_low, price_high = validation["price_range"]
    area_low, area_high = validation["area_range"]
    price_usd = row["price_usd"]
    numeric_flags = set()
    if price_usd is not None and not (math.isfinite(price_usd) and price_low <= price_usd <= price_high):
        numeric_flags.add("precio_atipico")
    for field in validation.get("growth_area_fields", RAW_FOR_AREA):
        value = row.get(field)
        if value is not None and not (math.isfinite(value) and area_low <= value <= area_high):
            numeric_flags.add(field + "_atipico")
    row["quality_flags"].update(numeric_flags)
    for stage, ok, _status, reason, details in checks({**norm, "location_status": "inside"}, validation):
        if stage == "consistencia":
            row["quality_flags"].update(details)
            if numeric_flags or not ok:
                return stage, "|".join(sorted(numeric_flags | set(details)))
        if ok or stage == "ubicacion":
            continue
        return stage, reason
    if (
        row["price_usd"] is None
        or not math.isfinite(row["price_usd"])
        or row["price_usd"] <= 0
        or norm["price_currency"] != "USD"
    ):
        return "precio", "sin_precio_total_USD"
    if MULTIPLE.search(fold(row["title"])) or re.search(
        r"\b(?:estudios\s*,|suites\s+y\s+departamentos|(?:desde|a partir de)\s+(?:USD|\$))\b",
        fold(row["title"]),
    ):
        return "unidad", "operacion_uso_o_unidad_ambigua"
    if not any(row.get(k) is not None and row[k] > 0 for k in ("total_m2", "construction_m2")):
        return "superficie", "sin_superficie_construida_o_total"
    if any(row[k] is not None and row[k] <= 0 for k in ("total_m2", "construction_m2", "land_m2")):
        return "superficie", "superficie_no_positiva"
    if row.get("is_preventa") and not re.search(
        r"\b(?:unidad|departamento|suite|casa)\s*(?:nro|numero|no|#)?\s+[a-z]?\d{2,}[a-z]?\b",
        fold(row["title"] + "\n" + row.get("description", "")),
    ):
        return "unidad", "preventa_sin_identificador_de_unidad"
    if row["construction_m2"] and row["total_m2"] and row["construction_m2"] > 1.05 * row["total_m2"]:
        if row["property_type"] == "departamento":
            return "consistencia", "construccion_supera_total"
        row.update(total_m2=None, total_m2_source=None)
        row["notes"].append("total ambiguo menor que construcción de la casa")
    return None


def property_from_snapshot(raw, c):
    norm = normalize_one(raw, c)
    if raw.get("retired") or fold(norm.get("title")).startswith(("retirado:", "retirada:")):
        norm["extraction_status"] = "retirada"
    data = previous_record(norm)
    loc = raw.get("sector_raw") or ""
    candidates = sectors_in(loc, c["sectors"])
    if len(candidates) != 1:
        candidates = sectors_in(raw.get("address_hint") or "", c["sectors"])
    if len(candidates) == 1:
        data.update(zone=candidates[0], zone_declared=True)
    elif meaningful_zone(clean_zone(loc)):
        data.update(zone=clean_zone(loc), zone_declared=True)
    data["address"] = " | ".join(str(raw[k]) for k in ("sector_raw", "address_hint", "city") if raw.get(k))
    # El criterio de pin repetido se recalcula sobre todo el inventario capturado.
    data["known_shared"] = False
    data.update(
        capture_date=raw["scraped_at_utc"][:10],
        capture_at=raw["scraped_at_utc"],
        source_id=raw.get("source_listing_id"),
        snapshot_id=raw["internal_id"],
        quality_flags=set(json.loads(norm["quality_flags"])),
    )
    resolve_field_evidence(raw, data)
    if data.get("age_years") is not None and data["age_years"] > 150:
        data.update(age_years=None, age_years_source=None)
        data["quality_flags"].add("antiguedad_ambigua")
    return data, growth_validate(data, norm, c)
