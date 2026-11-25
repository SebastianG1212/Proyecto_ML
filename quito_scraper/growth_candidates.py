"""Inventario reproducible de fichas y referencias del corte congelado."""

import re
from collections import Counter, defaultdict
from urllib.parse import urlsplit

import pandas as pd

from .common import canonical
from .geography import pin
from .growth_fields import property_from_snapshot
from .growth_review import BASE_CUT
from .storage import latest, rows
from .training_import import PLUS_FILE, Territory, csv_rows, load_inputs


def identity(source, url):
    u = canonical(url)
    if source == "plusvalia":
        m = re.search(r"-(\d+)\.html$", urlsplit(u).path)
        if m:
            return source + ":" + m[1]
    return source + ":" + u


def previous_cut(c):
    root = c["root"]
    folder = root / "data/training" / BASE_CUT
    master = pd.read_parquet(folder / "viviendas_limpias.parquet")
    original = csv_rows(folder / "auditoria/filas_origen.csv")
    records, _, _, _ = load_inputs(root, root / "data/imports" / BASE_CUT, c)
    accepted = {r["key"]: r["property_id"] for r in original if r["property_id"]}
    anchors = {}
    for k, pid in accepted.items():
        r = records[k]
        anchors[k] = {**r, "anchor": pid}
    source_for = {r["url"]: r["source"] for r in records.values()}
    indexed = defaultdict(set)
    price_rows = {}
    for row in original:
        pid = row["property_id"]
        if not pid:
            continue
        source = source_for.get(row["url"], records[row["key"]]["source"])
        if row["input_file"] == PLUS_FILE:
            source = "plusvalia"
        indexed[identity(source, row["url"])].add(pid)
        if row["provides_price"] == "True":
            price_rows[pid] = row
    reserves = defaultdict(set)
    for r in csv_rows(folder / "auditoria/pares.csv"):
        if r["decision"] not in {"confirmar", "reservar"}:
            continue
        if r["left_property_id"] and not r["right_property_id"]:
            reserves[canonical(r["right_url"])].add(r["left_property_id"])
        if r["right_property_id"] and not r["left_property_id"]:
            reserves[canonical(r["left_url"])].add(r["right_property_id"])
    return master, anchors, indexed, price_rows, reserves


def captured_candidates(db, c, indexed):
    """Prioriza la última captura real por identidad. Revisa también las fichas históricas antes excluidas."""
    run_ids = {
        r["run_id"]
        for r in rows(db, "SELECT run_id FROM search_runs WHERE command IN ('pilot','growth','review')")
    }
    all_by_identity = {}
    traces = []
    for raw in latest(db):
        key = identity(raw["source"], raw["canonical_url"])
        previous = all_by_identity.get(key)
        if previous is not None:

            def rank(r):
                return r["scraped_at_utc"], r["internal_id"]

            rejected = previous if rank(raw) > rank(previous) else raw
            traces.append(audit_row(rejected, key, "identidad", "misma_identidad_publicada", "duplicada"))
            raw = max((raw, previous), key=rank)
        all_by_identity[key] = raw

    pins = Counter()
    pin_by_identity = {}
    ref_file = c["root"] / "data/imports" / BASE_CUT / PLUS_FILE
    for row in csv_rows(ref_file):
        pos = pin(row["latitud"], row["longitud"])
        if pos is not None:
            pin_by_identity[identity("plusvalia", row["url"])] = (
                "plusvalia",
                round(pos.y, 5),
                round(pos.x, 5),
            )
    for key, raw in all_by_identity.items():
        pos = pin(raw.get("latitude"), raw.get("longitude"))
        if pos is not None:
            pin_by_identity[key] = (raw["source"], round(pos.y, 5), round(pos.x, 5))
    pins.update(pin_by_identity.values())

    territory = Territory(c)
    candidates = {}
    for key, raw in sorted(all_by_identity.items()):
        observed = raw["run_id"] in run_ids
        rec, why = property_from_snapshot(raw, c)
        if why is None:
            why = location_reason(territory, rec, pins)
        rec.update(key=key, observed=observed)
        state = "excluida" if why else "elegible"
        stage, reason = why or ("elegibilidad", "valido")
        trace = audit_row(raw, key, stage, reason, state)
        trace.update(
            capture_kind="recaptura_o_ficha_nueva"
            if observed
            else ("contraste_de_atributos_historicos" if key in indexed else "recuperacion_de_archivo"),
            geo_basis=rec.get("geo_basis"),
            construction_observed=rec["construction_m2"] is not None,
            age_observed=rec["age_years"] is not None,
            pin_observed=bool(rec.get("pin_ok")),
        )
        traces.append(trace)
        if not why:
            candidates[key] = rec
    return candidates, traces


def location_reason(territory, record, pins):
    why = territory.locate(record, pins)
    if why:
        return "ubicacion", why
    if record["geo_basis"] == "dos_parroquias_integramente_al_norte":
        return "ubicacion", "parroquias_discordantes_sin_corroboracion"
    # El título puede mencionar un valle como punto cercano. Un topónimo en la dirección o sector sí prevalece.
    if territory.excluded_text(record["zone"], record.get("address", "")):
        return "ubicacion", "sector_excluido_o_valle"
    return None


def audit_row(raw, key, stage, reason, status):
    return {
        "key": key,
        "source": raw["source"],
        "url": raw["canonical_url"],
        "source_id": raw.get("source_listing_id"),
        "capture_date": raw["scraped_at_utc"][:10],
        "capture_at": raw["scraped_at_utc"],
        "snapshot_id": raw["internal_id"],
        "run_id": raw["run_id"],
        "stage": stage,
        "reason": reason,
        "final_status": status,
        "property_id": "",
    }
