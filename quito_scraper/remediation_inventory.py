"""Reconstrucción de linajes, decisiones de admisión y conciliación de entradas."""

import json
import math
import re
from bisect import bisect_right
from collections import defaultdict
from contextlib import closing
from datetime import datetime
from itertools import combinations
from urllib.parse import urlsplit

import pandas as pd

from .common import uid
from .growth_candidates import identity
from .remediation_evidence import (
    BASE, GEO_JSONL, PHYSICAL, PREVIOUS, RESERVE, ObservationReader, baseline_paths, geo_captures,
    original_inventory, public_url, readonly, snapshots, source_for, url_words,
)
from .remediation_geo import StrictGeography, repeated_pins
from .remediation_pairs import historical_pairs, pair_key, resolve_pairs
from .training_import import csv_rows

STAGES = (
    "identidad", "anexo", "privacidad", "procedencia", "tipo", "venta", "precio", "unidad",
    "consistencia", "superficie", "ubicacion", "deduplicacion",
)
LEDGER_FIELDS = (
    "id_entrada", "origen", "referencia", "source", "canonical_url", "property_id", "snapshot_id",
    "capture_at", "run_id", "evidence_row", "content_hash", "decision", "regla", "motivo",
    "geo_ok", "unidad_venta_ok", "etiqueta_propia_verificada", "http_status", "http_traza", "estado_anterior",
    *(k + "_source" for k in PHYSICAL),
)
ACQUIRED = "captura_actual"
BASE_SNAPSHOT = "sqlite_historico"
JSONL = "jsonl_geo"
VALID_PRICE = (12000, 5000000)
VALID_AREA = (10, 5000)
CENTRO_SUR = re.compile(
    r"\b(?:centro historico|centro de quito|centro quito|quito centro(?! norte\b)|quito sur|sur de quito)\b"
)
REDIRECTS = {301, 302, 303, 307, 308}


def sql_records(path, sql, params=()):
    with closing(readonly(path)) as conn:
        return [dict(row) for row in conn.execute(sql, params)]


def historic_inputs(c):
    root = c["root"]
    previous, _ = baseline_paths(root)
    master = original_inventory(root)
    origins = csv_rows(previous / "auditoria/filas_origen.csv")
    hosts = {urlsplit(v["base"]).hostname: k for k, v in c["sources"].items()}
    previous_rows = {r["property_id"]: r for r in master.to_dict("records")}
    links = defaultdict(set)
    direct = {}
    known = set()
    for r in master.itertuples():
        key = identity(r.source, r.canonical_url)
        direct[key] = r.property_id
        links[key].add(r.property_id)
        known.add(key)
    for row in origins:
        source = source_for(row, hosts)
        if source and row["url"]:
            key = identity(source, row["url"])
            known.add(key)
            if row["property_id"] in previous_rows and row["final_status"] not in RESERVE:
                links[key].add(row["property_id"])
    prior_splits = defaultdict(set)
    explicitly_developed = set()
    for name in (BASE, PREVIOUS):
        folder = root / "data/training" / name
        manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
        explicitly_developed.update(manifest_development_ids(manifest))
        for r in pd.read_parquet(folder / "viviendas_limpias.parquet", columns=["property_id", "split"]).itertuples():
            prior_splits[r.property_id].add(r.split)
    developed = explicitly_developed | {k for k, splits in prior_splits.items() if splits & {"train", "validation"}}
    prior_test = {k for k, splits in prior_splits.items() if "test" in splits} - developed
    return master, previous_rows, origins, hosts, direct, links, known, developed, prior_test


def manifest_development_ids(document):
    identifiers = set()
    for key, value in document.items():
        if key in {"ids_usados_en_desarrollo", "development_ids"} and isinstance(value, list):
            identifiers.update(x for x in value if isinstance(x, str))
        elif isinstance(value, dict):
            identifiers.update(manifest_development_ids(value))
    return identifiers


def capture_http(raw, events, timestamps, direct):
    capture_at = raw["scraped_at_utc"]
    for event in reversed(direct.get((raw["run_id"], raw["url"]), ())):
        if event["ts"] <= capture_at:
            return event["status"], str(event["event_id"])
    run = raw["run_id"]
    position = bisect_right(timestamps.get(run, ()), capture_at) - 1
    if position < 1:
        return None, None
    sequence = events[run]
    final = sequence[position]
    destination = raw.get("http_response_url") or raw["canonical_url"]
    elapsed = (datetime.fromisoformat(capture_at) - datetime.fromisoformat(final["ts"])).total_seconds()
    if (
        final["status"] is None or not 200 <= final["status"] < 300
        or final["url"] != destination or not 0 <= elapsed <= 60
        or urlsplit(destination).hostname != urlsplit(raw["url"]).hostname
    ):
        return None, None
    trail = [final["event_id"]]
    for previous in reversed(sequence[max(0, position - 4):position]):
        if previous["status"] not in REDIRECTS:
            break
        trail.append(previous["event_id"])
        if previous["url"] == raw["url"]:
            return final["status"], "|".join(map(str, reversed(trail)))
    return None, None


def database_observations(path, label, reader):
    events = defaultdict(list)
    direct = defaultdict(list)
    for event in sql_records(
        path, "SELECT rowid AS event_id,run_id,ts,url,status FROM http_events "
        "WHERE kind IN ('detail','audit_detail') ORDER BY ts,rowid",
    ):
        events[event["run_id"]].append(event)
        if event["status"] is not None and 200 <= event["status"] < 300:
            direct[event["run_id"], event["url"]].append(event)
    timestamps = {run: [event["ts"] for event in entries] for run, entries in events.items()}
    for raw in snapshots(path):
        http, trail = capture_http(raw, events, timestamps, direct)
        if label == ACQUIRED and http != raw["captured_http_status"]:
            http, trail = None, None
        if "facts" not in raw:
            raw["facts"] = reader.observations(raw)
        raw.update(
            origin=label, http_status=http, http_traza=trail, acreditada=bool(http and raw["payload_ok"]),
            id_entrada=uid(label, raw["internal_id"]),
        )
        yield raw


def expected_input_rows(c, live):
    """Universo reconstruido de las entradas originales, independiente del ledger."""
    root = c["root"]
    previous, frozen = baseline_paths(root)
    baseline_ids = pd.read_csv(previous / "viviendas_limpias.csv", usecols=["property_id"]).property_id
    inventory = {}
    for identifier in baseline_ids:
        inventory[uid("maestro_previo", identifier)] = "maestro_previo"
    for i, _ in enumerate(csv_rows(previous / "auditoria/filas_origen.csv"), 1):
        inventory[uid("origen_previo", i)] = "origen_previo"
    for label, path in ((BASE_SNAPSHOT, frozen), (ACQUIRED, live)):
        for r in sql_records(path, "SELECT internal_id FROM listing_snapshots"):
            inventory[uid(label, r["internal_id"])] = label
    for raw in geo_captures(root):
        inventory[uid(JSONL, raw["internal_id"])] = JSONL
    for r in sql_records(live, "SELECT source,url FROM remediation_queue"):
        inventory[uid("solicitud_actual", r["source"], r["url"])] = "solicitud_actual"
    for r in sql_records(live, "SELECT DISTINCT source,url FROM discoveries"):
        inventory[uid("descubrimiento_actual", r["source"], r["url"])] = "descubrimiento_actual"
    return inventory


def exact_identity_groups(observations):
    """Une URL canónica, identificador nativo y URL solicitada dentro del portal."""
    from .training_links import Groups

    keys = {identity(r["source"], r["canonical_url"]) for r in observations}
    groups = Groups(keys)
    owner = {}
    for r in observations:
        source = r["source"]
        key = identity(source, r["canonical_url"])
        tokens = [("url", source, identity(source, r["url"]))]
        if native := r["facts"]["native"]:
            tokens.append(("nativo", source, native.casefold()))
        for alias in tokens:
            if alias in owner:
                groups.join(key, owner[alias])
            else:
                owner[alias] = key
    return {key: groups.find(key) for key in keys}


def assess(raw, legacy, geography, shared, validation):
    f = raw["facts"]
    values = f["features"].copy()
    flags = set(f["quality_flags"])
    url = public_url(raw["canonical_url"])
    if not url:
        return None, ("privacidad", "url_canonica_no_apta")
    if not raw["acreditada"]:
        return None, ("procedencia", "captura_sin_evento_HTTP_o_huella_concordante")
    if f["problem"] and f["problem"][0] == "identidad":
        return None, ("identidad", "ficha_retirada_o_sin_identidad")
    if f["property_type"] not in ("casa", "departamento"):
        return None, ("tipo", "tipo_fuera_del_universo_residencial")
    rental_url = any(r["caso_renta"] for r in legacy)
    sale_heading = "venta" in f["title_tokens"].split() or "venta" in f["description_tokens"].split()
    if f["operation"] != "venta" or f["rent_signal"] or (rental_url and not sale_heading):
        return None, ("venta", "arriendo_oferta_mixta_o_venta_individual_no_corroborada")
    amount = f["price_usd"]
    if amount is None or not math.isfinite(amount):
        return None, ("precio", "sin_precio_total_USD")
    if not VALID_PRICE[0] <= amount <= VALID_PRICE[1]:
        return None, ("precio", "precio_total_fuera_de_rango")
    land_url = f["land_signal"] or any(r["caso_terreno"] for r in legacy)
    if land_url and not f["lot_of_house"]:
        return None, ("unidad", "terreno_sin_casa_individual_acreditada")
    if f["problem"] and f["problem"][0] in {"identidad", "evidencia", "tipo", "venta", "precio", "unidad", "consistencia"}:
        stage, reason = f["problem"]
        return None, (stage if stage != "evidencia" else "procedencia", reason)
    if not any(values[k] is not None for k in ("construction_m2", "total_m2")):
        return None, ("superficie", "sin_superficie_construida_o_total")
    for k in ("construction_m2", "total_m2", "land_m2"):
        v = values[k]
        if v is not None and not (math.isfinite(v) and VALID_AREA[0] <= v <= VALID_AREA[1]):
            return None, ("superficie", k + "_fuera_de_rango")
    for k in ("terrace_area_m2", "patio_area_m2", "usable_area_m2"):
        if values[k] is not None and not (math.isfinite(values[k]) and 0 < values[k] <= VALID_AREA[1]):
            values[k] = None
            flags.add(k + "_ambiguo")
    if values["construction_m2"] and values["total_m2"] and values["construction_m2"] > 1.05 * values["total_m2"]:
        return None, ("consistencia", "construccion_supera_total")
    for key, maximum in {
        "bedrooms": validation["max_bedrooms"], "full_bathrooms": validation["max_bathrooms"],
        "half_bathrooms": validation["max_bathrooms"], "parking_spaces": validation["max_parking_spaces"],
        "age_years": 150, "floors": 100, "unit_floor": 100,
    }.items():
        value = values[key]
        low = -10 if key == "unit_floor" else 0
        if value is not None and not (math.isfinite(value) and low <= value <= maximum and value == int(value)):
            values[key] = None
            flags.add(key + "_ambiguo")
    if values["hoa_monthly_usd"] is not None and not (math.isfinite(values["hoa_monthly_usd"]) and values["hoa_monthly_usd"] >= 0):
        values["hoa_monthly_usd"] = None
        flags.add("alicuota_ambigua")
    if CENTRO_SUR.search(url_words(url)):
        return None, ("ubicacion", "referencia_canonica_a_centro_o_sur")
    geo, why = geography.locate(f, shared)
    if why:
        return None, ("ubicacion", why)
    origins = {
        k: f["origins"].get(k) or ("text_parsed" if k in {"terrace_area_m2", "patio_area_m2"} else None)
        for k, val in values.items() if val is not None
    }
    if any(v is None for v in origins.values()):
        for field in [k for k, v in origins.items() if v is None]:
            values[field] = None
            del origins[field]
    return {
        **geo, **values, "source": raw["source"], "canonical_url": url, "facts": f, "observed": raw,
        "property_type": f["property_type"], "price_usd": amount, "price_currency": "USD",
        "capture_date": raw["scraped_at_utc"][:10], "capture_at": raw["scraped_at_utc"],
        "snapshot_id": raw["internal_id"], "quality_flags": json.dumps(sorted(flags)),
        "source_listing_id": f["native"], "origins": origins,
    }, None


def make_inventory(c, live):
    root = c["root"]
    master, old, origins, hosts, direct, links, known, developed, prior_test = historic_inputs(c)
    previous, frozen = baseline_paths(root)
    reader = ObservationReader(c)
    historic = list(database_observations(frozen, BASE_SNAPSHOT, reader))
    geo = []
    for raw in geo_captures(root):
        geo.append({
            **raw, "facts": reader.observations(raw), "origin": JSONL, "acreditada": True,
            "http_status": None, "id_entrada": uid(JSONL, raw["internal_id"]),
        })
    current = list(database_observations(live, ACQUIRED, reader))
    all_observations = historic + geo + current
    shared = repeated_pins(c, all_observations)
    geography = StrictGeography(c)
    aliases = exact_identity_groups(all_observations)
    subjects = defaultdict(list)
    for raw in all_observations:
        key = identity(raw["source"], raw["canonical_url"])
        representative = aliases[key]
        request = identity(raw["source"], raw["url"])
        links[representative].update(links[key] | links[request])
        if key in known or request in known or raw["origin"] != ACQUIRED:
            known.add(representative)
        if key in direct:
            direct.setdefault(representative, direct[key])
        subjects[representative].append(raw)
    # Mantiene también las anomalías y objetivos sin una sola ficha acreditable.
    queue = sql_records(live, "SELECT * FROM remediation_queue ORDER BY source,rowid")
    requested = {}
    for r in queue:
        key = identity(r["source"], r["url"])
        rep = aliases.get(key, key)
        subjects.setdefault(rep, [])
        if r["phase"] != "catalogo":
            requested.setdefault(rep, r)
    for r in master.itertuples():
        key = identity(r.source, r.canonical_url)
        subjects.setdefault(aliases.get(key, key), [])

    old_by_pid = {}
    for key, pid in direct.items():
        old_by_pid[pid] = aliases.get(key, key)
    excluded = {}
    candidates = {}
    assessments = {}
    exact_pairs = []
    for key, records in sorted(subjects.items()):
        lineage = sorted(links[key])
        legacy = [old[u] for u in lineage]
        req = requested.get(key, {})
        north = [u for u in legacy if u["geo_band"] == "norte"]
        only_south = bool(legacy and not north)
        require_live = any(r["evidencia_precio_anterior"] == "csv_plusvalia" for r in north)
        best = max(
            records,
            key=lambda r: (r["origin"] == ACQUIRED, r["acreditada"], r["scraped_at_utc"], r["internal_id"]),
            default=None,
        )
        for raw in records:
            found, problem = assess(raw, legacy, geography, shared, c["validation"])
            assessments[raw["id_entrada"]] = (found, problem)
            if best is not raw and (raw["canonical_url"] != best["canonical_url"] or raw["origin"] != best["origin"]):
                exact_pairs.append((key, raw, best))
        if only_south:
            excluded[key] = ("anexo", "franja_sur_historica")
        elif len(lineage) > 1:
            excluded[key] = ("identidad", "identidad_nativa_asociada_a_varias_viviendas_previas")
        elif req.get("status") in {"retirada", "bloqueada", "error_http", "error_red", "error_ficha", "privacidad"}:
            excluded[key] = ("procedencia", req["status"] + ":" + (req["reason"] or "recaptura_sin_evidencia"))
        elif best is None or (require_live and best["origin"] != ACQUIRED):
            excluded[key] = ("procedencia", (req.get("reason") or "precio_historico_sin_recaptura_acreditada"))
        else:
            row, problem = assessments[best["id_entrada"]]
            if problem:
                excluded[key] = problem
            else:
                row["lineage"] = lineage
                row["historical_unit"] = bool(legacy)
                row["explored"] = key in known
                row["property_id"] = direct.get(key) or (
                    lineage[0] if lineage else uid("vivienda_norte", row["source"], row["source_listing_id"] or row["canonical_url"])
                )
                candidates[key] = row
    # Un ID histórico puede figurar en varias URLs previamente fusionadas.
    # Conserva la relación para volver a comprobar la unidad física.
    hints = defaultdict(set)
    representations = defaultdict(list)
    for key, row in candidates.items():
        representations[row["property_id"]].append(key)
    for peers in representations.values():
        for a, b in combinations(peers, 2):
            hints[pair_key(a, b)].add("linaje_previo_comun")

    for folder in (root / "data/training" / BASE, previous):
        for pair in csv_rows(folder / "auditoria/pares.csv"):
            keys = []
            for side in ("left", "right"):
                url = pair[f"{side}_url"]
                source = hosts.get(urlsplit(url).hostname)
                key = identity(source, url) if source and url else None
                keys.append(aliases.get(key, key))
            a, b = keys
            if a and b and a != b and (a in candidates or b in candidates):
                hints[pair_key(a, b)].add("auditoria_previa_" + pair["decision"])
    titles = {r["canonical_url"]: r["title"] for r in historic if r.get("title")}
    historic_screen = historical_pairs(master, titles)
    for (lp, rp), methods in historic_screen.items():
        a, b = old_by_pid[lp], old_by_pid[rp]
        if a != b:
            hints[pair_key(a, b)].update(methods)

    def rank(key):
        r = candidates[key]
        return (
            bool(r["historical_unit"]), direct.get(key) == r["property_id"],
            r["observed"]["origin"] == ACQUIRED, len(r["origins"]), r["latitude"] is not None,
            key,
        )

    keep, duplicated, reserved, groups, reviews = resolve_pairs(candidates, hints, rank)
    for key, rep in duplicated.items():
        if rep not in keep:
            excluded[key] = ("deduplicacion", "representante_en_reserva")
        else:
            candidates[rep]["lineage"] = sorted(set(candidates[rep]["lineage"]) | set(candidates[key]["lineage"]))
            candidates[rep]["explored"] |= candidates[key]["explored"]
    for key in reserved:
        excluded[key] = ("deduplicacion", "par_sin_identificacion_inequivoca")
    # Una reserva directa frente a desarrollo previo invalida el candidato para test
    # aunque el anuncio explorado se haya excluido del maestro actual.
    for key in candidates:
        candidates[key]["development_overlap"] = sorted(set(candidates[key]["lineage"]) & developed)
    for (a, b), pair in reviews.items():
        if pair["decision"] not in {"reservar", "confirmar"}:
            continue
        for left, right in ((a, b), (b, a)):
            if left not in candidates:
                continue
            c_left = candidates[left]
            prev = set(links[right]) | set(candidates.get(right, {}).get("lineage", []))
            c_left["development_overlap"] = sorted(set(c_left["development_overlap"]) | (prev & developed))
            if right in known and right in candidates and not (prev & prior_test):
                c_left["explored"] = True
    # Un vínculo de linaje puede sobrevivir bajo anuncios incompatibles. Nunca duplica un ID publicado.
    by_pid = defaultdict(list)
    for key in keep:
        by_pid[candidates[key]["property_id"]].append(key)
    for same_id in by_pid.values():
        if len(same_id) > 1:
            chosen = max(same_id, key=rank)
            for key in set(same_id) - {chosen}:
                excluded[key] = ("deduplicacion", "colision_de_linaje_historico")
                keep.remove(key)
    for key in keep:
        candidates[key]["split_group"] = groups[key]
    return {
        "master": master, "old": old, "origins": origins, "hosts": hosts, "links": links, "direct": direct,
        "developed": developed, "prior_test": prior_test, "aliases": aliases, "subjects": subjects,
        "candidates": candidates, "excluded": excluded, "keep": keep, "duplicated": duplicated,
        "reviews": reviews, "exact_pairs": exact_pairs, "historic_screen": historic_screen,
        "old_by_pid": old_by_pid, "queue": queue, "shared": shared, "assessments": assessments,
        "known": known, "reserved": reserved,
    }
