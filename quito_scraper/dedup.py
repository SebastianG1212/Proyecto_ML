import json
import math
import re
from collections import defaultdict
from itertools import combinations

from rapidfuzz import fuzz

from .common import dump, fold, uid
from .storage import rows

NUMERIC = ("price_usd", "construction_m2", "total_m2", "land_m2", "bedrooms", "bathrooms", "parking_spaces")
CANDIDATE_COLUMNS = [
    "left_id",
    "right_id",
    "source_left",
    "source_right",
    "url_left",
    "url_right",
    "score",
    "evidence",
    "suggestion",
    "review_status",
]


def relative(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1)


def compare(a, b, cfg):
    evidence = {
        k: [a.get(k), b.get(k)]
        for k in (*NUMERIC, "sector_normalized", "parish", "latitude", "longitude", "source_listing_id")
    }
    t = fuzz.token_set_ratio(fold(a["title"]), fold(b["title"])) if a["title"] and b["title"] else 0
    d = (
        fuzz.ratio(fold(a["description"])[:3000], fold(b["description"])[:3000])
        if a["description"] and b["description"]
        else 0
    )
    evidence.update(title_similarity=round(t, 2), description_similarity=round(d, 2))
    area_key = next((k for k in ("construction_m2", "total_m2", "land_m2") if a.get(k) and b.get(k)), None)
    price_delta = relative(a["price_usd"], b["price_usd"])
    area_delta = relative(a[area_key], b[area_key]) if area_key else None
    evidence.update(price_delta=price_delta, area_delta=area_delta, area_compared=area_key)
    bedrooms_match = a["bedrooms"] is not None and a["bedrooms"] == b["bedrooms"]
    values = [(t, 0.28), (d, 0.25), (100 * (1 - price_delta), 0.13)]
    if area_delta is not None:
        values.append((100 * (1 - area_delta), 0.12))
    if a["bedrooms"] is not None and b["bedrooms"] is not None:
        values.append((100 if bedrooms_match else 0, 0.07))
    for field, weight in (("bathrooms", 0.04), ("parking_spaces", 0.03), ("land_m2", 0.04)):
        if a.get(field) is not None and b.get(field) is not None and field != area_key:
            values.append((100 * (1 - relative(a[field], b[field])), weight))
    if all(r.get(k) is not None for r in (a, b) for k in ("latitude", "longitude")):
        distance = 111000 * math.hypot(
            a["latitude"] - b["latitude"],
            (a["longitude"] - b["longitude"]) * math.cos(math.radians((a["latitude"] + b["latitude"]) / 2)),
        )
        evidence["pin_distance_m"] = round(distance)
        values.append((100 * max(0, 1 - distance / 1000), 0.05))
    unit_pattern = (
        r"\b(?:departamento|depto\.?|dpto\.?|unidad|suite)\s*(?:n[.°ºo]+\s*|#\s*)([a-z]?\d+[a-z]?)\b"
    )
    unit_ids = [re.search(unit_pattern, fold(r["title"])) for r in (a, b)]
    unit_conflict = all(unit_ids) and unit_ids[0][1] != unit_ids[1][1]
    if unit_conflict:
        evidence["unidades_distintas"] = [u[1] for u in unit_ids]
    score = round(sum(v * w for v, w in values) / sum(w for _, w in values), 2)
    exact = (
        a["source"] == b["source"]
        and a["source_listing_id"]
        and a["source_listing_id"] == b["source_listing_id"]
    )
    if exact:
        return 100, evidence, "identidad_nativa"
    if unit_conflict:
        return score, evidence, "descartada"
    same_unit = all(unit_ids) and unit_ids[0][1] == unit_ids[1][1]
    addresses = [re.findall(r"\b[a-z]\d{1,3}[- ]\d{1,4}\b", fold(r.get("location_evidence"))) for r in (a, b)]
    if (
        same_unit
        and set(addresses[0]) & set(addresses[1])
        and d == 100
        and len(fold(a.get("description"))) >= cfg["confirmed_min_description_chars"]
        and score >= cfg["confirmed_score"]
        and area_delta is not None
        and area_delta <= 0.01
        and price_delta <= 0.03
        and bedrooms_match
    ):
        evidence["unidad_explicita"] = unit_ids[0][1]
        evidence["direccion_compartida"] = sorted(set(addresses[0]) & set(addresses[1]))
        return score, evidence, "unidad_y_direccion"
    if price_delta > cfg["max_relative_price"] or (
        area_delta is not None and area_delta > cfg["max_relative_area"]
    ):
        return score, evidence, "descartada"
    if score >= cfg["probable_score"] and (t >= 75 or d >= 70):
        return score, evidence, "probable"
    return score, evidence, "ambigua" if score >= cfg["review_score"] else "descartada"


def pairs(records, cfg):
    blocks = defaultdict(list)
    for k, r in records.items():
        for area in {r["sector_normalized"], r["parish"]} - {None, "unknown"}:
            blocks[(r["property_type"], fold(area))].append(k)
        for group in cfg.get("neighbors", []):
            if r["sector_normalized"] in group:
                blocks[(r["property_type"], tuple(group))].append(k)
    seen = set()
    for ids in blocks.values():
        ids.sort(key=lambda k: records[k]["price_usd"])
        for i, a in enumerate(ids):
            for j in range(i + 1, len(ids)):
                b = ids[j]
                if relative(records[a]["price_usd"], records[b]["price_usd"]) > cfg["max_relative_price"]:
                    break
                key = tuple(sorted((a, b)))
                if key not in seen:
                    seen.add(key)
                    yield key
    native = defaultdict(list)
    for k, r in records.items():
        if r["source_listing_id"]:
            native[r["source"], r["source_listing_id"]].append(k)
    for ids in native.values():
        yield from (p for p in combinations(sorted(ids), 2) if p not in seen)


def deduplicate(db, c):
    cfg = c["validation"]["dedup"]
    records = {
        r["listing_id"]: json.loads(r["payload"])
        for r in rows(
            db, """SELECT * FROM normalized WHERE json_extract(payload,'$.inclusion_status')='included'"""
        )
    }
    reviews = {(r["left_id"], r["right_id"]): r["decision"] for r in rows(db, "SELECT * FROM pair_reviews")}
    confirmed = set()
    with db:
        for table in ("duplicate_candidates", "duplicate_groups", "unique_properties"):
            db.execute("DELETE FROM " + table)
        candidates = set(pairs(records, cfg)) | {p for p in reviews if all(k in records for k in p)}
        for left, right in sorted(candidates):
            a, b = records[left], records[right]
            score, evidence, suggestion = compare(a, b, cfg)
            review = reviews.get((left, right))
            if suggestion == "descartada" and not review:
                continue
            state = review or (
                "confirmada" if suggestion in ("identidad_nativa", "unidad_y_direccion") else "pendiente"
            )
            if state == "confirmada":
                confirmed.add((left, right))
            payload = dict(
                zip(
                    CANDIDATE_COLUMNS,
                    (
                        left,
                        right,
                        a["source"],
                        b["source"],
                        a["url"],
                        b["url"],
                        score,
                        dump(evidence),
                        suggestion,
                        state,
                    ),
                )
            )
            db.execute("INSERT INTO duplicate_candidates VALUES(?,?,?)", (left, right, dump(payload)))
        groups = {k: {k} for k in records}
        for left, right in sorted(confirmed):
            a, b = groups[left], groups[right]
            if a is b:
                continue
            # Enlace completo. Una cadena A-B-C por sí sola no confirma A-C.
            if not all(tuple(sorted((x, y))) in confirmed for x in a for y in b):
                continue
            merged = a | b
            for k in merged:
                groups[k] = merged
        visited = set()
        for k in sorted(records):
            if k in visited:
                continue
            members = sorted(groups[k])
            visited.update(members)

            def rank(key):
                r = records[key]
                return (
                    -len(json.loads(r["quality_flags"])),
                    r["location_precision"] == "pin_del_portal",
                    -len(json.loads(r["missing_fields"])),
                    r["classification_confidence"] == "media",
                    r["updated_at"] or r["scraped_at_utc"],
                    key,
                )

            best = max(members, key=rank)
            prop = uid("property", members[0])
            group = uid("group", members) if len(members) > 1 else None
            rep = {
                **records[best],
                "property_id": prop,
                "duplicate_group_id": group,
                "is_representative": True,
                "member_listing_ids": dump(members),
                "source_prices_json": dump({m: records[m]["price_usd"] for m in members}),
            }
            db.execute("INSERT INTO unique_properties VALUES(?,?)", (prop, dump(rep)))
            for m in members:
                db.execute(
                    "INSERT INTO duplicate_groups VALUES(?,?,?,?,?)",
                    (
                        group,
                        m,
                        prop,
                        int(m == best),
                        "identidad o revisión por pares" if group else "individual",
                    ),
                )
