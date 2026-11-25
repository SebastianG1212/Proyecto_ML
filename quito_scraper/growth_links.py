"""Deduplicación incremental anclada a los inmuebles y particiones publicados."""

import hashlib
import math
from collections import defaultdict
from itertools import combinations

import pandas as pd

from .common import uid
from .training_links import Groups, best_rank, compare, prepare, rel
from .training_split import SEED, transform_features


def residual_risk(a, b):
    """Distribuciones muy parecidas requieren evidencia de unidad para contar como distintas."""
    if any(a[k] and b[k] and a[k][1] != b[k][1] for k in ("_floor", "_unit")):
        return None
    if (
        a.get("unit_floor") is not None
        and b.get("unit_floor") is not None
        and a["unit_floor"] != b["unit_floor"]
    ):
        return None
    if not (a["pin_ok"] and b["pin_ok"] and a["bedrooms"] is not None and a["bedrooms"] == b["bedrooms"]):
        return None
    distance = 110574 * math.hypot(a["latitude"] - b["latitude"], 1.0067 * (a["longitude"] - b["longitude"]))
    if distance >= 30 or rel(a["price_usd"], b["price_usd"]) > 0.10:
        return None
    shared = [rel(a[k], b[k]) for k in ("total_m2", "construction_m2") if a[k] and b[k]]
    conflicts = sum(
        a[k] != b[k] for k in ("full_bathrooms", "half_bathrooms") if a[k] is not None and b[k] is not None
    )
    if not shared or min(shared) > 0.03 or conflicts > 0:
        return None
    return {
        "decision": "reservar",
        "reason": "pin_menor_30m_y_distribucion_parecida",
        "distance_m": round(distance, 2),
        "price_difference_pct": round(100 * rel(a["price_usd"], b["price_usd"]), 2),
        "comparable_area_difference_pct": round(100 * min(shared), 2),
    }


def match(a, b):
    if a["property_type"] != b["property_type"]:
        return residual_risk(a, b)
    if (
        a.get("unit_floor") is not None
        and b.get("unit_floor") is not None
        and a["unit_floor"] != b["unit_floor"]
    ):
        return None
    rule = compare(a, b)
    if rule is None or rule["decision"] == "posible":
        return residual_risk(a, b) or rule
    if rule["decision"] == "confirmar" and rule["independent_pins"] and (rule["distance_m"] or 0) > 30:
        return {**rule, "decision": "reservar", "reason": "pines_independientes_separados_mas_de_30m"}
    if rule["decision"] == "confirmar" and a["property_type"] == "departamento":
        same_unit = any(a[k] and b[k] and a[k][1] == b[k][1] for k in ("_floor", "_unit"))
        exact_marketing = (
            not (a["_promo"] or b["_promo"])
            and a["_desc"] == b["_desc"]
            and len(a["_desc"]) >= 180
            and rule["title_similarity"] >= 92
        )
        if not (same_unit or exact_marketing):
            return {**rule, "decision": "reservar", "reason": "unidad_del_edificio_sin_discriminante"}
    return rule


def edge(left, right, evidence):
    return {
        "left_key": left["key"],
        "right_key": right["key"],
        "left_url": left["url"],
        "right_url": right["url"],
        "anchor": right.get("anchor", ""),
        **evidence,
    }


def anchored_matches(candidates, profiles, indexed, reserves):
    groups = defaultdict(list)
    fresh = {}
    reserved = {}
    links = []
    prepare({**profiles, **{"new:" + k: r for k, r in candidates.items()}})
    for key, r in candidates.items():
        exact = indexed.get(key, set())
        if len(exact) == 1:
            groups[next(iter(exact))].append(r)
            links.append(
                edge(
                    r,
                    {"key": f"base:{next(iter(exact))}", "url": r["url"], "anchor": next(iter(exact))},
                    {"decision": "confirmar", "reason": "misma_identidad_del_portal"},
                )
            )
            continue
        if len(exact) > 1:
            reserved[key] = "identidad_vinculada_a_varias_viviendas_historicas"
            continue
        confirmed = set()
        uncertain = set(reserves.get(r["url"], ()))
        possible = set()
        for profile in profiles.values():
            ev = match(r, profile)
            if not ev:
                continue
            links.append(edge(r, profile, ev))
            match ev["decision"]:
                case "confirmar":
                    confirmed.add(profile["anchor"])
                case "reservar":
                    uncertain.add(profile["anchor"])
                case _:
                    possible.add(profile["anchor"])
        if len(confirmed) == 1 and not (uncertain - confirmed):
            groups[next(iter(confirmed))].append(r)
        elif confirmed or uncertain:
            reserved[key] = "duplicado_o_unidad_similar_al_corte_anterior"
        else:
            fresh[key] = {**r, "possible_anchors": possible}
    return groups, fresh, reserved, links


def cluster_new(fresh, reserved, links):
    grouped = {k: {k} for k in fresh}
    confirmed = set()
    uncertain = []
    possible = []
    for a, b in combinations(sorted(fresh), 2):
        ev = match(fresh[a], fresh[b])
        if not ev:
            continue
        links.append(edge(fresh[a], fresh[b], ev))
        if ev["decision"] == "confirmar":
            confirmed.add((a, b))
        elif ev["decision"] == "reservar":
            uncertain.append((a, b))
        else:
            possible.append((a, b))
    for a, b in sorted(confirmed):
        x, y = grouped[a], grouped[b]
        if x is not y and all(tuple(sorted((i, j))) in confirmed for i in x for j in y):
            members = x | y
            for k in members:
                grouped[k] = members
    unresolved = uncertain + [p for p in confirmed if grouped[p[0]] is not grouped[p[1]]]
    for a, b in unresolved:
        if grouped[a] is not grouped[b]:
            for k in grouped[a] | grouped[b]:
                reserved[k] = "coincidencia_entre_candidatos_sin_discriminante"
    groups = {}
    for key, members in grouped.items():
        if key in reserved or key != min(members):
            continue
        groups[key] = [fresh[k] for k in sorted(members)]
    return groups, possible


def split_for(group_id):
    digest = hashlib.sha256(f"{SEED}:{group_id}".encode()).digest()
    share = int.from_bytes(digest[:8], "big") / 2**64
    return "train" if share < 0.8 else ("validation" if share < 0.9 else "test")


def assign_new_splits(previous, rows, groups, possible, spec, reserved):
    """Mantiene anclas históricas. Una conexión con dos particiones causa reserva."""
    old = previous.set_index("property_id")
    new_group_for = {r["key"]: leader for leader, members in groups.items() for r in members}
    unions = Groups(rows)
    for a, b in possible:
        x = new_group_for.get(a)
        y = new_group_for.get(b)
        if x is not None and y is not None:
            unions.join(x, y)
    anchors = defaultdict(set)
    for g, members in groups.items():
        anchors[g].update(pid for r in members for pid in r["possible_anchors"])
    values = transform_features(pd.DataFrame(list(rows.values())), spec)
    signatures = pd.util.hash_pandas_object(values, index=False).tolist()
    old_hashes = pd.util.hash_pandas_object(transform_features(previous, spec), index=False).tolist()
    old_by_vector = defaultdict(set)
    for pid, v in zip(previous["property_id"], old_hashes, strict=True):
        old_by_vector[v].add(pid)
    new_by_vector = {}
    for g, v in zip(rows, signatures, strict=True):
        anchors[g].update(old_by_vector[v])
        if v in new_by_vector:
            unions.join(g, new_by_vector[v])
        new_by_vector[v] = g
    by_root = defaultdict(set)
    for g in rows:
        by_root[unions.find(g)].update(anchors[g])
    included = {}
    for g, row in rows.items():
        root = unions.find(g)
        related = by_root[root]
        splits = {old.loc[pid, "split"] for pid in related}
        ids = {old.loc[pid, "split_group"] for pid in related}
        if len(splits) > 1:
            for r in groups[g]:
                reserved[r["key"]] = "grupo_conecta_particiones_historicas_distintas"
            continue
        gid = min(ids, default=uid("grupo_ampliacion", root))
        included[g] = {**row, "split_group": gid, "split": next(iter(splits)) if splits else split_for(gid)}
    return included


def preferred_record(members):
    return max(members, key=lambda r: (best_rank(r)[0], r["pin_ok"], r["capture_at"], r["key"]))
