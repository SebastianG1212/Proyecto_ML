import json
import re
from collections import Counter
from datetime import date

from . import VERSION
from .common import dump, fold, now
from .geography import locate, pin
from .parsers import (
    age,
    area_evidence,
    area_value,
    classify,
    count_from,
    count_value,
    number,
    price,
)
from .schema import AMENITIES, CORE, FIELDS, FINAL_ONLY
from .storage import latest, rows

STAGES = ("identidad", "evidencia", "tipo", "venta", "precio", "ubicacion", "unidad", "consistencia")
COUNT_FIELDS = {
    "bedrooms": r"(?:dormitorios?|habitaciones?|alcobas?)",
    "bathrooms": r"banos?(?: completos?)?",
    "half_bathrooms": r"medios? banos?",
    "parking_spaces": r"(?:garajes?|parqueaderos?|parquederos?|estacionamientos?|parqueos?)",
}
RAW_FOR_AREA = {
    "construction_m2": "construction_area_raw",
    "usable_area_m2": "usable_area_raw",
    "land_m2": "land_area_raw",
    "total_m2": "total_area_raw",
}
ANCILLARY_AREA = {"terrace_area_m2": "terrace_area_raw", "patio_area_m2": "patio_area_raw"}
AMENITY_LABELS = {
    "elevator": ("ascensor", "elevador"),
    "security_24h": ("seguridad 24 horas", "seguridad 24/7", "vigilancia 24 horas", "guardiania 24 horas"),
    "gated": ("conjunto privado", "conjunto cerrado", "urbanizacion cerrada"),
    "storage": ("bodega", "cuarto de almacenamiento"),
}
EXPLICIT_FEATURE = re.compile(r"^(?:si|true|1|no|false|0)$")


def normalize_one(raw, c):
    record = {key: raw.get(key) for key in FIELDS if key not in FINAL_ONLY}
    flags = []
    text = raw.get("description") or ""
    title = raw.get("title") or ""
    corpus = fold(title + "\n" + text)
    record.update(locate(raw, c["sectors"]))
    if raw.get("shared_pin"):
        flags.append("pin_compartido")
    record["neighborhood"] = raw.get("sector_raw")
    typ, operation = classify(raw.get("property_type_raw"), raw.get("operation_raw"), title, text)
    record.update(property_type=typ, operation=operation)
    record["classification_confidence"] = (
        "media" if typ in ("casa", "departamento") and operation == "venta" else "baja"
    )
    schema = raw.get("schema_type")
    if (schema == "Apartment" and typ == "casa") or (
        schema in ("SingleFamilyResidence", "House") and typ == "departamento"
    ):
        flags.append("tipo_contradictorio")
    val, qualifier = price(raw.get("price_raw"), raw.get("price_currency"))
    if raw.get("multiple_offers"):
        qualifier, val = "varias_ofertas", None
    if re.search(r"\bdesde\s*(?:usd|us\$|\$|\d)|\bprecio\s+(?:de\s+)?(?:entrada|anticipo)\b", corpus):
        qualifier, val = "desde_o_anticipo", None
    if re.search(r"(?:precio de venta|precio ofertado)\s*[:=]?\s*\$?\s*\d[\d.,]*\s*(?:/|por)\s*m2", corpus):
        qualifier, val = "por_m2", None
    record.update(price_usd=val if operation == "venta" else None, price_qualifier=qualifier)
    if val is not None:
        record["price_currency"] = "USD"
        if qualifier == "total" and re.search(
            r"(?:precio (?:de venta )?negociable|\d[\d.,]*\s+negociables?\b)", corpus
        ):
            record["price_qualifier"] = "negociable"
    if val and operation == "venta":
        stated = re.search(r"\bprecio de venta\s*[:=]?\s*((?:usd|us\$|\$)\s*[\d.,]+(?: \d{3}\b)*)", corpus)
        if stated:
            other = price(stated[1], "USD")[0]
            if other and abs(other - val) > max(1, val * 0.01):
                flags.append("conflicto_precio_descripcion")
    found, warnings = area_evidence(text)
    flags.extend(warnings)
    typed = raw.get("structured_areas_m2") or {}
    for key, (v, evidence) in found.items():
        record[key] = v
        raw_key = RAW_FOR_AREA.get(key)
        if raw_key and not record.get(raw_key):
            record[raw_key] = evidence
    for key, original in {**RAW_FOR_AREA, **ANCILLARY_AREA}.items():
        if raw.get(original) or original in typed:
            v = number(typed[original]) if original in typed else area_value(raw[original])
            if v is not None:
                if key in found and abs(v - found[key][0]) > max(1, abs(v) * 0.03):
                    flags.append("conflicto_" + key)
                record[key] = v
    if typ == "departamento" and record["land_m2"] and record["total_m2"] == record["land_m2"]:
        flags.append("terreno_puede_ser_total")
        record["land_m2"] = None
    for key, pattern in COUNT_FIELDS.items():
        value = count_value(raw.get(key)) if raw.get(key) is not None else count_from(text, pattern)
        if value is not None and key != "bathrooms":
            if value != int(value):
                flags.append("conteo_fraccionario_" + key)
                value = None
            else:
                value = int(value)
        record[key] = value
    for key, kind in (("bedrooms", r"(?:dormitorios?|habitaciones?)"), ("bathrooms", r"banos? completos?")):
        reported = record[key]
        explicit = {count_value(v) for v in re.findall(r"\b(\d+(?:[.,]\d+)?)\s+" + kind + r"\b", fold(text))}
        if reported is not None and len(explicit) == 1 and next(iter(explicit)) > reported + 0.01:
            flags.append("conflicto_" + key + "_descripcion")
    if record["half_bathrooms"] is None and re.search(
        r"\bmedio bano\b|\b1[/⁄]2\s+bano\b|\b\d+\s+y\s+(?:1[/⁄]2|medio)\s+banos?", corpus
    ):
        record["half_bathrooms"] = 1
    if (
        record["half_bathrooms"] is None
        and record["bathrooms"] is not None
        and record["bathrooms"] % 1 == 0.5
    ):
        record["half_bathrooms"] = 1
    ref = str(c["scraping"].get("reference_date") or raw["scraped_at_utc"][:10])
    declared_year = raw.get("construction_year")
    if not declared_year:
        found_year = re.search(
            r"\b(?:ano de construccion|construid[oa] en)\s*[:=]?\s*((?:19|20)\d{2})\b", corpus
        )
        declared_year = found_year[1] if found_year else None
    yr, years, ev, condition = age(declared_year, corpus, date.fromisoformat(ref).year)
    record.update(construction_year=yr, age_years=years, age_raw=ev, property_condition=condition)
    declared = number(raw.get("age_years_declared"))
    if declared is not None and declared.is_integer() and declared >= 0:
        record.update(age_years=int(declared), age_raw=str(raw["age_years_declared"]))
    if raw.get("construction_year") and yr is None:
        flags.append("ano_por_verificar")
    floors = re.search(r"\b(?:casa|vivienda)\s+de\s+(\d{1,2})\s+(?:pisos|plantas)\b", corpus)
    record["floors"] = int(floors[1]) if floors else None
    declared_floors = count_value(raw.get("floors_declared"))
    if declared_floors is not None and declared_floors == int(declared_floors) and 0 < declared_floors <= 100:
        record["floors"] = int(declared_floors)
    fee = re.search(r"\balicuota(?:\s+mensual)?\s*[:=]?\s*(?:usd|\$)\s*(\d+(?:[.,]\d+)*)", corpus)
    record["hoa_monthly_usd"] = number(fee[1], money=True) if fee else None
    if raw.get("hoa_fee_raw"):
        record["hoa_monthly_usd"] = price(raw["hoa_fee_raw"], "USD")[0]
    features = raw.get("features") or {}
    record["features_json"] = dump(features)
    # Los atributos se asignan solo con etiquetas explícitas o cláusulas sin ambigüedad.
    for k, label in AMENITIES.items():
        labels = AMENITY_LABELS.get(k, (fold(label),))
        pattern = r"(?:" + "|".join(re.escape(s) for s in labels) + r")\b"
        negation = r"\b(?:sin|no (?:tiene|cuenta con|dispone de|incluye|hay))\s+(?:un[a]?\s+)?" + pattern
        negative = bool(re.search(negation, corpus))
        affirmative = bool(re.search(
            r"\b(?:con|incluye|dispone de|tiene|cuenta con)\s+(?:un[a]?\s+)?" + pattern,
            re.sub(negation, "", corpus),
        )) or any(re.fullmatch(pattern + r"[.!]?", fold(line).strip("•-: ")) for line in text.splitlines())
        for name, value in features.items() if isinstance(features, dict) else ((n, True) for n in features):
            if fold(name).replace("(es)", "") in labels and (isinstance(value, bool) or EXPLICIT_FEATURE.fullmatch(fold(str(value)))):
                if value is True or fold(str(value)) in {"si", "true", "1"}:
                    affirmative = True
                else:
                    negative = True
        if negative and affirmative:
            flags.append("amenidad_contradictoria_" + k)
        record[k] = None if negative == affirmative else affirmative
    if re.search(
        r"\b(?:casa rentera|casa rentable|edificio completo|multifamiliar|varias unidades|proyecto inmobiliario|casas desde|departamentos desde|dos casas|2 casas)\b",
        fold(title),
    ) or re.search(
        r"\b(?:se vende (?:todo )?el edificio|venta del edificio completo|(?:incluye|consta de|distribuid[oa] en) (?:[2-9]|dos|tres|cuatro) departamentos independientes)\b",
        corpus,
    ):
        flags.append("unidad_ambigua")
    if typ == "departamento" and re.match(
        r"(?:venta (?:de )?)?(?:casa|terreno|edificio completo|oficina)\b", fold(title)
    ):
        flags.append("tipo_contradictorio")
    if typ == "casa" and re.match(r"(?:venta (?:de )?)?(?:departamento|terreno|oficina)\b", fold(title)):
        flags.append("tipo_contradictorio")
    if re.search(
        r"\b(?:rentera|bifamiliar|(?:[2-9]|dos|tres|cuatro) (?:departamentos|casas)\b|casa comercial|terreno comercial|casa de uso comercial|derechos y acciones|edificio en venta|terreno con casa para demoler|terreno con construccion para demoler|casa para oficinas|venta de oficinas|remate judicial|participacion indivisa)\b",
        fold(title),
    ):
        flags.append("unidad_ambigua")
    if re.search(r"\bproyecto\b", corpus) and re.search(
        r"\bdepartamentos de [1-9]\s*[,y]\s*[1-9]|\b(?:diversas|distintas|varias) tipologias\b", corpus
    ):
        flags.append("unidad_ambigua")
    record["quality_flags"] = dump(sorted(set(flags)))
    record["validation_errors"] = "[]"
    record["extraction_status"] = (
        "completa"
        if all(
            record.get(k) is not None
            for k in ("title", "property_type_raw", "operation_raw", "price_raw", "bedrooms")
        )
        and any(record[k] is not None for k in RAW_FOR_AREA)
        else "parcial"
    )
    if raw.get("current_url_state") == "gone":
        record["extraction_status"] = "retirada"
    record["missing_fields"] = dump([k for k in CORE if record[k] is None])
    return record


def normalize(db, c):
    updates = {}
    for row in rows(db, "SELECT * FROM corrections JOIN correction_basis USING(listing_id,field)"):
        updates.setdefault((row["listing_id"], row["content_hash"]), {})[row["field"]] = json.loads(
            row["value"]
        )
    captures = list(latest(db))
    points = {}
    for raw in captures:
        raw.update(updates.get((raw["listing_id"], raw["content_hash"]), {}))
        point = pin(raw.get("latitude"), raw.get("longitude"))
        if point:
            points[raw["listing_id"]] = (round(point.y, 5), round(point.x, 5))
    frequency = Counter(points.values())
    with db:
        for raw in captures:
            times = frequency[points[raw["listing_id"]]] if raw["listing_id"] in points else 0
            raw["shared_pin"] = times >= c["validation"]["shared_pin_min_listings"]
            raw["pin_listing_count"] = times
            rec = normalize_one(raw, c)
            db.execute("INSERT OR REPLACE INTO normalized VALUES(?,?)", (rec["listing_id"], dump(rec)))


def checks(r, cfg):
    flags = json.loads(r["quality_flags"])
    yield (
        "identidad",
        bool(r["listing_id"] and r["canonical_url"]) and r["extraction_status"] != "retirada",
        "excluded",
        "identidad o ficha retirada",
        r["canonical_url"],
    )
    yield (
        "evidencia",
        bool(r["title"] or r["description"]),
        "needs_review",
        "sin texto identificable de unidad",
        r["source_listing_id"],
    )
    yield (
        "tipo",
        r["property_type"] in cfg["types"],
        "needs_review" if r["property_type"] == "unknown" else "excluded",
        "tipo de propiedad",
        r["property_type_raw"],
    )
    yield (
        "venta",
        r["operation"] == "venta",
        "excluded" if r["operation"] == "arriendo" else "needs_review",
        "operación",
        r["operation_raw"],
    )
    yield (
        "precio",
        r["price_usd"] is not None and r["price_usd"] > 0,
        "needs_review",
        "precio total USD insuficiente",
        [r["price_raw"], r["price_qualifier"]],
    )
    yield (
        "ubicacion",
        r["location_status"] == "inside",
        "excluded" if r["location_status"] == "outside" else "needs_review",
        "ubicación",
        r["location_evidence"],
    )
    yield (
        "unidad",
        "unidad_ambigua" not in flags,
        "needs_review",
        "unidad individual sin confirmar",
        r["title"],
    )
    warnings = [
        f
        for f in flags
        if f.startswith(("conflicto_", "conteo_fraccionario", "tipo_contradictorio", "terreno_puede"))
    ]
    if r["price_usd"] and not cfg["price_range"][0] <= r["price_usd"] <= cfg["price_range"][1]:
        warnings.append("precio_atipico")
    for key in RAW_FOR_AREA:
        if r[key] is not None and not cfg["area_range"][0] <= r[key] <= cfg["area_range"][1]:
            warnings.append(key + "_atipico")
    if any(r[k] is not None and r[k] < 0 for k in COUNT_FIELDS) or any(
        (r[k] or 0) > cfg["max_" + k] for k in ("bedrooms", "bathrooms", "parking_spaces")
    ):
        warnings.append("conteo_atipico")
    if (
        r["construction_m2"]
        and r["total_m2"]
        and r["construction_m2"] > r["total_m2"] * 1.05
        and r["property_type"] == "departamento"
    ):
        warnings.append("construccion_supera_total")
    yield "consistencia", not warnings, "needs_review", "consistencia", warnings


def validate(db, c):
    with db:
        db.execute("DELETE FROM filter_decisions")
        for row in rows(db, "SELECT * FROM normalized"):
            rec = json.loads(row["payload"])
            rec.update(inclusion_status="included", exclusion_reason=None, validation_errors="[]")
            for stage, ok, status, reason, evidence in checks(rec, c["validation"]):
                db.execute(
                    "INSERT INTO filter_decisions VALUES(?,?,?,?,?,?,?)",
                    (
                        row["listing_id"],
                        stage,
                        "pass" if ok else status,
                        reason,
                        dump(evidence),
                        now(),
                        VERSION,
                    ),
                )
                if not ok:
                    rec.update(
                        inclusion_status=status,
                        exclusion_reason=f"{reason}: {evidence}",
                        validation_errors=dump([stage]),
                    )
                    break
            db.execute("UPDATE normalized SET payload=? WHERE listing_id=?", (dump(rec), row["listing_id"]))
