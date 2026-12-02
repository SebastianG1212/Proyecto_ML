"""Cribas de identidad, unidad y edificio para el maestro y la partición."""

from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from rapidfuzz.fuzz import token_sort_ratio

from .common import fold, uid
from .remediation_geo import haversine
from .training_import import METRES_PER_DEGREE, original_slug
from .training_links import Groups

HOMOLOGOUS = ("construction_m2", "total_m2", "usable_area_m2", "land_m2")
COUNTS = ("bedrooms", "full_bathrooms", "half_bathrooms", "parking_spaces", "unit_floor")
HIST_AREA = ("construction_m2", "total_m2")


def relative(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1)


def historical_pairs(master, titles):
    """Replica las cribas históricas sin usar ni evaluar matrices de modelado."""
    results = defaultdict(set)

    def add(a, b, rule):
        results[tuple(sorted((a.property_id, b.property_id)))].add(rule)

    for _, subset in master.dropna(subset=["latitude", "longitude", "bedrooms"]).groupby(["property_type", "bedrooms"]):
        records = list(subset.sort_values("latitude").itertuples())
        for i, a in enumerate(records):
            for b in records[i + 1:]:
                dy = (b.latitude - a.latitude) * METRES_PER_DEGREE
                if dy > 50:
                    break
                dx = (b.longitude - a.longitude) * 111319
                if np.hypot(dx, dy) > 50 or relative(a.price_usd, b.price_usd) > .05:
                    continue
                if not historical_area(a, b):
                    continue
                keys = ("unit_floor", "full_bathrooms", "parking_spaces")
                if not any(pd.notna(getattr(a, k)) and pd.notna(getattr(b, k)) and getattr(a, k) != getattr(b, k) for k in keys):
                    add(a, b, "historica_espacial")
    heading = master.canonical_url.map(lambda u: fold(titles.get(u) or original_slug(u)))
    screen = master.assign(heading=heading)
    for _, subset in screen[heading.str.split().str.len().ge(5)].groupby(["property_type", "bedrooms", "parish"]):
        for a, b in combinations(subset.itertuples(), 2):
            if historical_area(a, b) and token_sort_ratio(a.heading, b.heading, score_cutoff=90) >= 90:
                add(a, b, "historica_textual")
    return dict(results)


def historical_area(a, b):
    return any(
        pd.notna(u) and pd.notna(v) and relative(u, v) <= .03
        for k in HIST_AREA for u, v in [(getattr(a, k), getattr(b, k))]
    )


def pair_key(a, b):
    return tuple(sorted((a, b)))


def candidate_pairs(candidates, hints):
    """Busca por metrajes homólogos, pines individuales y huellas textuales."""
    results = defaultdict(set, {p: set(v) for p, v in hints.items()})
    by_type = defaultdict(list)
    for key, row in candidates.items():
        by_type[row["property_type"]].append((key, row))
    for group in by_type.values():
        for field in HOMOLOGOUS:
            ranked = sorted((r[field], k) for k, r in group if r[field] is not None)
            for i, (area, a) in enumerate(ranked):
                for area_b, b in ranked[i + 1:]:
                    if area_b > area / .90:
                        break
                    left, right = candidates[a], candidates[b]
                    same_land = left["parish"] and left["parish"] == right["parish"]
                    title_a, title_b = (r["facts"]["title_tokens"] for r in (left, right))
                    desc_a, desc_b = (r["facts"]["description_tokens"] for r in (left, right))
                    if min(len(title_a), len(title_b)) >= 20 and token_sort_ratio(title_a, title_b, score_cutoff=88) >= 88:
                        # Títulos cortos o genéricos requieren otra señal residencial.
                        distinctive = min(len(title_a.split()), len(title_b.split())) >= 6
                        matching_rooms = left["bedrooms"] is not None and left["bedrooms"] == right["bedrooms"]
                        if (distinctive and (same_land or matching_rooms)) or (same_land and matching_rooms):
                            if relative(area, area_b) <= .05:
                                results[pair_key(a, b)].add("texto_y_metraje")
                    if min(len(desc_a), len(desc_b)) >= 75 and (same_land or left["source"] != right["source"]):
                        if token_sort_ratio(desc_a[:650], desc_b[:650], score_cutoff=93) >= 93:
                            results[pair_key(a, b)].add("descripcion_y_metraje")
        spatial = sorted((r["latitude"], key) for key, r in group if r["latitude"] is not None)
        for i, (latitude, a) in enumerate(spatial):
            left = candidates[a]
            for neighbor, b in spatial[i + 1:]:
                if (neighbor - latitude) * METRES_PER_DEGREE > 55:
                    break
                right = candidates[b]
                deltas = homologous(left, right)
                dist = separation(left, right)
                if dist <= 50 and (min(deltas.values(), default=1) <= .04 or (dist <= 7 and left["property_type"] == "departamento")):
                    results[pair_key(a, b)].add("pin_individual_y_metraje" if min(deltas.values(), default=1) <= .04 else "posible_edificio")
        for field in ("title_digest", "description_digest", "building"):
            matching = defaultdict(list)
            for key, row in group:
                if val := row["facts"].get(field):
                    matching[val].append(key)
            for same in matching.values():
                for a, b in combinations(same, 2):
                    left, right = candidates[a], candidates[b]
                    if field in {"description_digest", "building"} or min(homologous(left, right).values(), default=1) <= .08:
                        results[pair_key(a, b)].add(field)
    return dict(sorted(results.items()))


def homologous(a, b):
    return {k: relative(a[k], b[k]) for k in HOMOLOGOUS if a[k] is not None and b[k] is not None}


def separation(a, b):
    if a["latitude"] is None or b["latitude"] is None:
        return None
    return 1000 * haversine((a["latitude"], a["longitude"]), (b["latitude"], b["longitude"]))


def review_pair(a, b, rules):
    evidence = {"method": "|".join(sorted(rules)), "same_building": False}
    if a is None or b is None:
        return {**evidence, "decision": "reservar", "reason": "al_menos_una_ficha_sin_evidencia_admisible"}
    x, y = a["facts"], b["facts"]
    deltas = homologous(a, b)
    distance = separation(a, b)
    equal = [k for k in COUNTS if a[k] is not None and a[k] == b[k]]
    conflict = [k for k in COUNTS if a[k] is not None and b[k] is not None and a[k] != b[k]]
    has_units = bool(x["unit"] and y["unit"])
    common_parish = a["parish"] and a["parish"] == b["parish"]
    sim = token_sort_ratio(x["title_tokens"], y["title_tokens"]) if x["title_tokens"] and y["title_tokens"] else 0
    same_description = bool(x["description_digest"] and x["description_digest"] == y["description_digest"])
    same_title = bool(x["title_digest"] and x["title_digest"] == y["title_digest"])
    minimum_area = min(deltas.values(), default=1)
    maximum_area = max(deltas.values(), default=1)
    building_name = bool(x.get("building") and x["building"] == y.get("building") and common_parish)
    near = distance is not None and distance <= 25
    same_building = bool(a["property_type"] == b["property_type"] == "departamento" and (
        (building_name and (distance is None or distance <= 50))
        or (distance is not None and distance <= 7 and has_units and min(sim, 100) >= 85 and common_parish)
    ))
    evidence.update(
        distance_m=round(distance, 2) if distance is not None else None,
        min_area_difference_pct=round(100 * minimum_area, 2) if deltas else None,
        homologous_areas="|".join(deltas), equal_fields="|".join(equal), conflict_fields="|".join(conflict),
        title_token_similarity=round(sim, 1), same_description=same_description, same_building=same_building,
        numbered_units=has_units,
    )
    if a["property_type"] != b["property_type"]:
        decision, reason = "distintos", "tipos_individuales_contradictorios_confirmados_en_ficha"
    elif has_units and x["unit"] != y["unit"] and (same_building or near or common_parish):
        decision, reason = "distintos", "numeros_de_unidad_diferentes_en_fichas"
    elif "unit_floor" in conflict and a["property_type"] == "departamento":
        decision, reason = "distintos", "plantas_de_unidad_diferentes_en_fichas"
    elif distance is not None and distance >= 500 and a["parish"] and b["parish"] and not common_parish:
        decision, reason = "distintos", "pines_individuales_en_distintas_parroquias"
    elif same_building and len(conflict) >= 2 and minimum_area > .06:
        decision, reason = "distintos", "distribucion_y_metraje_distintos_en_edificio_corroborado"
    elif same_building and has_units and x["unit"] == y["unit"] and not conflict and maximum_area <= .09:
        decision, reason = "confirmar", "mismo_edificio_y_numero_de_unidad_atributos_compatibles"
    elif same_description and not conflict and len(equal) >= 2 and minimum_area <= .012 and maximum_area <= .10 and (near or same_title and common_parish):
        decision, reason = "confirmar", "descripcion_individual_repetida_y_distribucion_corroborada"
    elif (same_title and near and not conflict and len(equal) >= 2 and maximum_area <= .02
          and relative(a["price_usd"], b["price_usd"]) <= .01 and a["property_type"] == "casa"):
        decision, reason = "confirmar", "casa_titulo_individual_pin_distribucion_metraje_y_precio"
    elif (minimum_area > .12 or len(conflict) >= 2) and not (near or same_title or same_description or same_building):
        decision, reason = "distintos", "metrajes_o_distribuciones_distintos_sin_identificador_compartido"
    else:
        decision, reason = "reservar", "atributos_compatibles_sin_identificacion_inequivoca_de_unidad"
    return {**evidence, "decision": decision, "reason": reason}


def resolve_pairs(candidates, hints, rank):
    pairs = candidate_pairs(candidates, hints)
    reviews = {p: review_pair(candidates.get(p[0]), candidates.get(p[1]), rules) for p, rules in pairs.items()}
    confirmed = Groups(candidates)
    for (a, b), edge in reviews.items():
        if edge["decision"] == "confirmar":
            confirmed.join(a, b)
    entities = defaultdict(list)
    for key in candidates:
        entities[confirmed.find(key)].append(key)
    duplicate_of = {}
    for entity in entities.values():
        if len(entity) < 2:
            continue
        # Solo se consolida un conjunto con prueba directa entre todos sus miembros.
        if any(reviews.get(pair_key(a, b), {}).get("decision") != "confirmar" for a, b in combinations(entity, 2)):
            for a, b in combinations(entity, 2):
                if reviews.get(pair_key(a, b), {}).get("decision") == "confirmar":
                    reviews[pair_key(a, b)].update(decision="reservar", reason="cadena_no_concluyente_sin_prueba_directa")
            continue
        representative = max(entity, key=rank)
        duplicate_of.update({k: representative for k in entity if k != representative})
    neighbors = defaultdict(set)
    for (a, b), edge in reviews.items():
        if edge["decision"] == "reservar" and a in candidates and b in candidates:
            x, y = duplicate_of.get(a, a), duplicate_of.get(b, b)
            if x != y:
                neighbors[x].add(y)
                neighbors[y].add(x)
    keep = set()
    reserved = {}
    for key in sorted(set(candidates) - duplicate_of.keys(), key=rank, reverse=True):
        if conflict := keep & neighbors[key]:
            reserved[key] = sorted(conflict)
        else:
            keep.add(key)
    # Los vínculos de edificio requieren prueba por cada par del grupo. No se
    # conectan vecinos en cadena, aunque compartan coordenadas aproximadas.
    building_groups = []
    related = {
        p for p, edge in reviews.items() if edge["same_building"] and edge["decision"] == "distintos"
        and set(p) <= keep
    }
    for key in sorted(keep):
        group = next((g for g in building_groups if all(pair_key(key, member) in related for member in g)), None)
        if group is None:
            building_groups.append([key])
        else:
            group.append(key)
    split_group = {k: uid("grupo_colab", sorted(group)) for group in building_groups for k in group}
    return keep, duplicate_of, reserved, split_group, reviews
