"""Identidad física conservadora y grupos de separación para validación."""

import csv
import math
import re
from collections import Counter, defaultdict
from itertools import combinations

from rapidfuzz import fuzz

from .common import fold, uid
from .training_import import EXTRA

EVIDENCE_FIELDS = (
    "total_m2",
    "construction_m2",
    "land_m2",
    "bedrooms",
    "full_bathrooms",
    "half_bathrooms",
    "parking_spaces",
    "age_years",
)
LEVEL = {"posible": 1, "reservar": 2, "confirmar": 3}
GENERIC = {
    "casa",
    "casas",
    "departamento",
    "departamentos",
    "venta",
    "vendo",
    "hermoso",
    "hermosa",
    "amplio",
    "amplia",
    "lindo",
    "linda",
    "sector",
    "norte",
    "quito",
    "habitaciones",
    "dormitorios",
    "banos",
    "garaje",
    "parqueaderos",
    "estudio",
    "inversion",
    "oportunidad",
    "ubicado",
    "ubicada",
    "precio",
    "nuevo",
    "nueva",
    "estrenar",
    "conjunto",
    "edificio",
    "moderno",
    "excelente",
    "cerca",
    "residencial",
    "independiente",
    "habitacion",
    "metros",
    "construccion",
    "con",
    "por",
    "para",
    "del",
    "las",
    "los",
    "una",
    "sus",
    "mas",
    "urbanizacion",
    "seguridad",
    "patio",
    "terraza",
    "pisos",
    "piso",
    "suite",
}


class Groups:
    def __init__(self, keys):
        self.parent = {k: k for k in keys}

    def find(self, key):
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def title_text(value):
    s = fold(value)
    s = re.sub(r"\bm\s*(?:sup)?\s*2\b", "m2", s)
    s = re.sub(r"\b(?:dptos?|deptos?|depar|departam)\b", "departamento", s)
    s = re.sub(r"\b(?:dorms?|dormitorios?|habitaciones?)\b", "habitaciones", s)
    return " ".join(re.findall(r"[a-z0-9]+", s))


def rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1)


def best_rank(r):
    return (
        sum(r[k] is not None for k in EVIDENCE_FIELDS),
        r["pin_ok"],
        r["price_date"],
        r["from_base"],
        r["key"],
    )


def prepare(records):
    freq = Counter()
    for r in records.values():
        title = title_text(r["title"])
        r["_title"] = title
        r["_words"] = {w for w in title.split() if len(w) >= 4 and w.isalpha() and w not in GENERIC}
        freq.update(r["_words"])
        r["_desc"] = title_text(r.get("description") or "")[:4000]
        r["_floor"] = re.search(r"\bpiso\s+(\d{1,2})\b", title)
        r["_unit"] = re.search(
            r"\b(?:departamento|suite|unidad)\s*(?:nro|numero|no|n|#)\s*([a-z]?\d+[a-z]?)\b", fold(r["title"])
        )
        r["_promo"] = bool(re.search(r"\bestrenar\b|\bproyecto\b|\ben planos\b", title))
    for r in records.values():
        r["_rare"] = {w for w in r["_words"] if freq[w] <= max(5, len(records) * 0.025)}


def compare(a, b):
    price = rel(a["price_usd"], b["price_usd"])
    ta, tb = sorted((a["_title"], b["_title"]), key=len)
    prefix = len(ta) >= 18 and (
        tb.startswith(ta) or (len(ta.split()) >= 6 and tb.startswith(" ".join(ta.split()[:-1]) + " "))
    )
    delta_lat = None if a["latitude"] is None or b["latitude"] is None else abs(a["latitude"] - b["latitude"])
    if price > 0.35 and not prefix and (delta_lat is None or delta_lat > 0.0005):
        return None
    areas = {k: rel(a[k], b[k]) for k in ("total_m2", "construction_m2") if a[k] and b[k]}
    delta = min(areas.values(), default=1)
    cross = min(
        (
            rel(a[k], b[j])
            for k, j in (("total_m2", "construction_m2"), ("construction_m2", "total_m2"))
            if a[k] and b[j]
        ),
        default=1,
    )
    if min(delta, cross) > 0.17 and not prefix:
        return None
    delta_bed = None if a["bedrooms"] is None or b["bedrooms"] is None else abs(a["bedrooms"] - b["bedrooms"])
    if delta_bed is not None and delta_bed > 1 and not prefix:
        return None
    distance = None
    if delta_lat is not None and a["longitude"] is not None and b["longitude"] is not None:
        distance = round(110574 * math.hypot(delta_lat, 1.0067 * (a["longitude"] - b["longitude"])))
    accurate = a["pin_ok"] and b["pin_ok"]
    near = distance is not None and distance <= 75 and accurate
    same_area = (a["parish"] is not None and a["parish"] == b["parish"]) or (
        a["parish"] is not None and b["parish"] is not None and a["sector"] == b["sector"]
    )
    if not prefix and not same_area and not near and (price > 0.04 or min(delta, cross) > 0.03):
        return None
    sim = max(fuzz.ratio(ta, tb), fuzz.ratio(ta, tb[: len(ta)])) if ta else 0
    rare = a["_rare"] & b["_rare"]
    long_prefix = prefix and (len(ta) >= 37 or len(rare) >= 2)
    near_title = sim >= 92 and len(ta.split()) >= 5
    common_beds = delta_bed == 0
    count_keys = ("full_bathrooms", "parking_spaces", "half_bathrooms", "age_years")
    agrees = sum(a[k] == b[k] for k in count_keys if a[k] is not None and b[k] is not None)
    conflicts = sum(a[k] != b[k] for k in count_keys if a[k] is not None and b[k] is not None)
    desc_equal = len(a["_desc"]) >= 180 and a["_desc"] == b["_desc"]
    credible = near or (distance is not None and distance <= 550 and same_area)
    clear_distinct = any(a[k] and b[k] and a[k][1] != b[k][1] for k in ("_floor", "_unit"))
    if clear_distinct:
        return None
    # Una coincidencia numérica en un proyecto puede describir dos unidades de igual planta.
    template = (a["_promo"] or b["_promo"]) and not (a["_unit"] and b["_unit"])
    cross_source = a["source"] != b["source"]
    compatible_areas = not any(v > 0.12 for v in areas.values())
    if {a["source"], b["source"]} == {"geo", "plusvalia"}:
        geo, pv = (a, b) if a["source"] == "geo" else (b, a)
        bath_match = (
            geo["bathrooms"] is not None
            and pv["bathrooms"] is not None
            and (
                geo["bathrooms"] == pv["bathrooms"]
                or (
                    pv["half_bathrooms"] is not None
                    and geo["bathrooms"] == pv["bathrooms"] + pv["half_bathrooms"]
                )
            )
        )
    else:
        bath_match = False
    replica = (
        bath_match
        and distance is not None
        and distance <= 5
        and accurate
        and common_beds
        and price <= 0.005
        and areas.get("total_m2", 1) <= 0.005
        and len(ta) >= 25
        and (prefix or (sim >= 95 and len(ta) >= 35))
        and (rare or len(ta) >= 32)
    )
    reason = level = None
    if replica and (not template or (long_prefix and len(rare) >= 1 and distance <= 2 and price == 0)):
        level, reason = "confirmar", "replica_entre_portales_por_pin_precio_area_titulo_y_distribucion"
    elif (
        not template
        and compatible_areas
        and price <= 0.055
        and common_beds
        and delta <= 0.018
        and conflicts == 0
        and (
            (desc_equal and (long_prefix or near) and agrees >= 1)
            or (
                cross_source
                and near
                and (long_prefix or (prefix and len(rare) >= 1) or (near_title and len(rare) >= 1))
                and agrees >= 1
            )
            or (
                long_prefix
                and len(rare) >= 1
                and price <= 0.012
                and delta <= 0.009
                and agrees >= 1
                and (credible or (cross_source and same_area))
            )
        )
    ):
        level, reason = "confirmar", "titulo_o_descripcion_individual_y_atributos_concordantes"
    elif (
        (long_prefix or (near_title and rare) or desc_equal)
        and price <= 0.25
        and min(delta, cross) <= 0.10
        and (common_beds or delta_bed is None or (desc_equal and delta_bed <= 1))
        and (same_area or credible or (price <= 0.04 and delta <= 0.025))
    ):
        level, reason = "reservar", "texto_compartido_y_superficie_o_distribucion_compatible"
    elif (
        near
        and price <= 0.05
        and delta <= 0.02
        and common_beds
        and (agrees >= 1 or bath_match)
        and conflicts <= 1
    ) or (
        prefix
        and (len(ta) >= 32 or rare or credible)
        and price <= 0.07
        and delta <= 0.04
        and common_beds
        and agrees >= 1
        and same_area
    ):
        level, reason = "reservar", "posible_republicacion_con_atributos_y_ubicacion_coincidentes"
    elif (
        (
            credible
            and price <= 0.16
            and min(delta, cross) <= 0.06
            and common_beds
            and agrees >= 1
            and (sim >= 60 or near)
        )
        or (
            same_area
            and price <= 0.06
            and delta <= 0.035
            and common_beds
            and (near_title or (agrees >= 2 and conflicts == 0))
        )
        or (long_prefix and len(rare) >= 1 and (same_area or credible) and min(delta, cross) <= 0.15)
        or (price <= 0.008 and delta <= 0.01 and common_beds and agrees >= 1 and sim >= 82)
    ):
        level, reason = "posible", "similitud_suficiente_para_compartir_particion"
    if not level:
        return None
    return {
        "decision": level,
        "reason": reason,
        "title_similarity": round(sim, 1),
        "shared_terms": " ".join(sorted(rare)),
        "price_difference_pct": round(100 * price, 2),
        "comparable_area_difference_pct": round(delta * 100, 2) if areas else None,
        "distance_m": distance,
        "independent_pins": accurate,
        "equal_other_attributes": agrees,
        "conflicting_other_attributes": conflicts,
    }


def read_pairs(root, folder, records, members):
    keys = sorted(records)
    prepare(records)
    pairs = {}
    for typ in ("casa", "departamento"):
        same_type = [k for k in keys if records[k]["property_type"] == typ]
        for a, b in combinations(same_type, 2):
            ev = compare(records[a], records[b])
            if ev:
                pairs[a, b] = ev
    by_price_beds = defaultdict(list)
    for key in keys:
        r = records[key]
        if r["pin_ok"] and r["bedrooms"] is not None:
            by_price_beds[r["price_usd"], r["bedrooms"]].append(key)
    for group in by_price_beds.values():
        for a, b in combinations(group, 2):
            x, y = records[a], records[b]
            if x["property_type"] == y["property_type"]:
                continue
            if abs(x["latitude"] - y["latitude"]) > 0.0004 or abs(x["longitude"] - y["longitude"]) > 0.0004:
                continue
            ev = compare(x, y)
            if ev and ev["distance_m"] <= 45:
                ev.update(
                    decision="reservar", reason="tipo_discrepante_con_pin_precio_y_distribucion_coincidentes"
                )
                pairs[a, b] = ev
    lookup = dict(members)
    for k, r in records.items():
        for lid in r["listing_ids"]:
            lookup[lid] = k
    with (root / "reports/duplicate_candidates.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            a, b = lookup.get(row["left_id"]), lookup.get(row["right_id"])
            if a not in records or b not in records or a == b:
                continue
            k = tuple(sorted((a, b)))
            current = pairs.setdefault(k, {})
            reviewed = row["review_status"]
            if reviewed == "rechazada":
                current.update(decision="distintos", reason="revision_previa_rechazo_identidad")
                continue
            if current.get("decision") == "distintos":
                continue
            if reviewed == "confirmada":
                current.update(decision="confirmar", reason="identidad_confirmada_en_base_original")
                continue
            level = "reservar" if row["suggestion"] == "probable" else "posible"
            if LEVEL[level] > LEVEL.get(current.get("decision"), 0):
                current.update(decision=level, reason="candidato_heredado_" + row["suggestion"])
            current["previous_score"] = row["score"]
    manual = folder / "decisiones_pares.csv"
    if manual.exists():
        for r in csv.DictReader(manual.open(encoding="utf-8-sig", newline="")):
            a, b = sorted((r["left"], r["right"]))
            if a not in records or b not in records:
                continue
            if (
                r["decision"] not in {"confirmar", "distintos", "reservar", "posible"}
                or not r["evidence"].strip()
            ):
                raise ValueError("Revisión de par inválida")
            pairs.setdefault((a, b), {}).update(decision=r["decision"], reason=r["evidence"])
    return pairs


def consolidation(records, pairs):
    """Enlace completo para fusionar. Las cadenas dudosas solo bloquean la separación de particiones."""
    confirmation = {k: {k} for k in records}
    confirmed = {p for p, ev in pairs.items() if ev["decision"] == "confirmar"}
    for left, right in sorted(confirmed):
        a, b = confirmation[left], confirmation[right]
        if a is b:
            continue
        if all(tuple(sorted((i, j))) in confirmed for i in a for j in b):
            both = a | b
            for k in both:
                confirmation[k] = both
    group_for = {k: min(v) for k, v in confirmation.items()}
    groups = {g: confirmation[g] for g in set(group_for.values())}
    reserve = defaultdict(set)
    split_links = Groups(groups)
    for (a, b), ev in pairs.items():
        x, y = group_for[a], group_for[b]
        if x == y or ev["decision"] == "distintos":
            continue
        split_links.join(x, y)
        if ev["decision"] in {"reservar", "confirmar"}:
            reserve[x].add(y)
            reserve[y].add(x)
    chosen = {}
    merged = {}
    for g, keys in groups.items():
        # IDs heredados se mantienen aun cuando la mejor ficha procede del nuevo portal.
        preferred = max((records[k] for k in keys), key=best_rank)
        r = {**preferred, "notes": list(preferred["notes"])}
        r["members"] = sorted(keys)
        r["property_id"] = min(
            (records[k]["pid_hint"] for k in keys if records[k]["pid_hint"]), default=uid("training", g)
        )
        latest = max((records[k] for k in keys), key=lambda member: (member["price_date"], best_rank(member)))
        r.update(price_usd=latest["price_usd"], price_date=latest["price_date"], price_key=latest["key"])
        for field in (*EVIDENCE_FIELDS, *EXTRA):
            if r[field] is None:
                values = {records[k][field] for k in keys if records[k][field] is not None}
                if len(values) == 1:
                    r[field] = values.pop()
                    r["notes"].append(field + " completado desde miembro confirmado")
        if r["total_m2"] and r["construction_m2"] and r["construction_m2"] > 1.05 * r["total_m2"]:
            # El representante era coherente al entrar. Quitar la unión de áreas discordantes.
            for field in ("construction_m2", "total_m2"):
                if preferred[field] is None:
                    r[field] = None
            r["notes"].append("no se combinaron superficies incompatibles entre portales")
        merged[g] = r
    for g in sorted(groups, key=lambda x: best_rank(merged[x]), reverse=True):
        conflicts = sorted(reserve[g] & chosen.keys())
        if not conflicts:
            chosen[g] = merged[g]
    # Un vector observable idéntico tampoco debe repetirse entre evaluación y entrenamiento.
    same_vector = {}
    for g, r in chosen.items():
        v = (
            r["property_type"],
            r["sector"],
            r["geo_band"],
            *(r[k] for k in EVIDENCE_FIELDS if k != "land_m2"),
            r["latitude"] if r["pin_ok"] else None,
            r["longitude"] if r["pin_ok"] else None,
        )
        if v in same_vector:
            split_links.join(g, same_vector[v])
        same_vector[v] = g
    for g, r in chosen.items():
        r["split_group"] = uid("particion", split_links.find(g))
    status = {}
    for key, g in group_for.items():
        if g in chosen:
            row = chosen[g]
            status[key] = (
                row["property_id"],
                "representante" if key == row["key"] else "duplicado_confirmado",
            )
        else:
            status[key] = ("", "reserva_duplicado_probable")
    return list(chosen.values()), status, group_for
