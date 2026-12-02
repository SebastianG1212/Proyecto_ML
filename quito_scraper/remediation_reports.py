"""Artefactos de rendición de cuentas sin títulos, contactos ni HTML."""

import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from .common import uid
from .growth_candidates import identity
from .remediation_geo import pin_cell
from .remediation_evidence import CONTACT_VALUE, PREVIOUS, public_url, source_for
from .remediation_inventory import ACQUIRED, LEDGER_FIELDS, STAGES, sql_records


def make_frame(rows, columns=None):
    return pd.DataFrame(rows, columns=columns)


def disposition(key, state):
    if key in state["keep"]:
        return "maestro", "", "ficha_propia_admisible"
    if key in state["excluded"]:
        stage, reason = state["excluded"][key]
        return (
            "anexo" if stage == "anexo" else "excluida" if stage in {"tipo", "ubicacion"} else "cuarentena",
            stage, reason,
        )
    if key in state["duplicated"]:
        return "duplicada", "deduplicacion", "republicacion_confirmada"
    return "excluida", "procedencia", "registro_sin_ficha_propia_admisible"


def key_for(state, source, url):
    if source and url:
        key = identity(source, url)
        return state["aliases"].get(key, key)
    return None


def current_id(state, key):
    if key in state["keep"]:
        return state["candidates"][key]["property_id"]
    if key in state["duplicated"] and (rep := state["duplicated"][key]) in state["keep"]:
        return state["candidates"][rep]["property_id"]
    return None


def input_reports(c, live, state, roles):
    root = c["root"]
    current = {}
    ledger = []
    evidence = []
    for key, captures in state["subjects"].items():
        accepted = key in state["keep"]
        row = state["candidates"].get(key)
        disposition_key = disposition(key, state)
        for raw in captures:
            selected = accepted and raw["internal_id"] == row["snapshot_id"]
            assessed, problem = state["assessments"][raw["id_entrada"]]
            decision, rule, reason = disposition_key
            if accepted and not selected:
                decision, rule, reason = (
                    ("captura_previa", "identidad", "otra_captura_acreditada_de_la_misma_identidad")
                    if assessed else ("captura_previa_excluida", *problem)
                )
            info = {
                "id_entrada": raw["id_entrada"], "origen": raw["origin"], "referencia": raw["internal_id"],
                "source": raw["source"], "canonical_url": public_url(raw["canonical_url"]),
                "property_id": current_id(state, key), "snapshot_id": raw["internal_id"],
                "capture_at": raw["scraped_at_utc"], "run_id": raw["run_id"], "evidence_row": raw.get("evidence_row"),
                "content_hash": raw["content_hash"], "decision": decision, "regla": rule, "motivo": reason,
                "geo_ok": bool(assessed), "unidad_venta_ok": bool(assessed),
                "etiqueta_propia_verificada": bool(assessed and raw["acreditada"]), "http_status": raw["http_status"],
                "http_traza": raw.get("http_traza"),
            }
            info.update({k + "_source": v for k, v in (assessed["origins"] if assessed else {}).items()})
            ledger.append(info)
            if selected:
                evidence.append({
                    **info, "capture_date": row["capture_date"], "price_usd": row["price_usd"],
                    "price_currency": row["price_currency"], "geo_basis": row["geo_basis"],
                    "split_group": row["split_group"], "grupo_elegibilidad": roles[row["split_group"]],
                    "linaje": json.dumps(row["lineage"]), "usos_previo_desarrollo": json.dumps(row["development_overlap"]),
                    "previamente_explorado": row["explored"], "pin_individual": row["latitude"] is not None,
                })
            if raw["origin"] == ACQUIRED:
                current[(raw["source"], raw["url"])] = (key, raw)
    for old in state["master"].itertuples():
        key = key_for(state, old.source, old.canonical_url)
        decision, rule, reason = disposition(key, state)
        if old.geo_band == "franja_sur":
            decision, rule, reason = "anexo", "anexo", "franja_sur_historica"
        ledger.append({
            "id_entrada": uid("maestro_previo", old.property_id), "origen": "maestro_previo",
            "referencia": old.property_id, "source": old.source, "canonical_url": public_url(old.canonical_url),
            "property_id": current_id(state, key) if old.geo_band == "norte" else None,
            "decision": decision, "regla": rule, "motivo": reason, "estado_anterior": old.evidencia_precio_anterior,
        })
    for i, old in enumerate(state["origins"], 1):
        source = source_for(old, state["hosts"])
        key = key_for(state, source, old["url"])
        decision, rule, reason = disposition(key, state)
        ledger.append({
            "id_entrada": uid("origen_previo", i), "origen": "origen_previo", "referencia": f"filas_origen.csv#{i}",
            "source": source, "canonical_url": public_url(old["url"]), "property_id": current_id(state, key),
            "decision": decision, "regla": rule, "motivo": reason, "estado_anterior": old["final_status"],
        })
    for row in state["queue"]:
        source, url = row["source"], row["url"]
        hit = current.get((source, url))
        key = hit[0] if hit else key_for(state, source, url)
        decision, rule, reason = disposition(key, state)
        if row["status"] == "pendiente":
            decision, rule, reason = "no_leida", "procedencia", row["reason"] or "limite_de_catalogo_o_corrida_en_progreso"
        ledger.append({
            "id_entrada": uid("solicitud_actual", source, url), "origen": "solicitud_actual",
            "referencia": row["phase"], "source": source, "canonical_url": public_url(url),
            "property_id": current_id(state, key), "decision": decision, "regla": rule, "motivo": reason,
            "estado_anterior": row["status"], "run_id": row["run_id"], "http_status": row["http_status"],
        })
    for d in sql_records(live, "SELECT source,url,MAX(candidate) AS candidate FROM discoveries GROUP BY source,url ORDER BY source,url"):
        source, url = d["source"], d["url"]
        key = key_for(state, source, url)
        decision, rule, reason = disposition(key, state)
        if not d["candidate"] and key not in state["subjects"]:
            decision, rule, reason = "excluida", "ubicacion", "criba_de_tarjeta"
        if d["candidate"] and key not in state["subjects"]:
            decision, rule, reason = "no_leida", "procedencia", "URL_previamente_visitada_o_fuera_del_limite"
        ledger.append({
            "id_entrada": uid("descubrimiento_actual", source, url), "origen": "descubrimiento_actual",
            "referencia": "catalogo", "source": source, "canonical_url": public_url(url),
            "property_id": current_id(state, key), "decision": decision, "regla": rule, "motivo": reason,
        })

    cases = []
    historical_price = pd.read_csv(root / "data/training" / PREVIOUS / "price_history.csv", keep_default_na=False)
    prices = historical_price.assign(
        canonical_url=historical_price.url.map(public_url),
        evidencia_propia=historical_price.evidence.isin(["listing_snapshots", "verificacion_geo.jsonl"]),
        version="historico", source_listado=historical_price.url.map(lambda u: source_for({"url": u}, state["hosts"])),
    ).drop(columns=["url"])
    new_prices = []
    requested = {(r["source"], r["url"]): r for r in state["queue"]}
    for old in state["master"].itertuples():
        key = key_for(state, old.source, old.canonical_url)
        decision, rule, reason = disposition(key, state)
        match = current.get((old.source, old.canonical_url))
        if old.geo_band == "franja_sur":
            decision, rule, reason = "anexo", "anexo", "franja_sur_historica"
        three_areas = [old.construction_m2, old.total_m2, old.land_m2]
        recaptured = match[1] if match else None
        latest = recaptured or max(
            (r for r in state["subjects"].get(key, []) if r["canonical_url"] == old.canonical_url),
            key=lambda r: (r["acreditada"], r["scraped_at_utc"]),
            default=None,
        )
        viewed = latest["facts"] if latest else {}
        fact = viewed.get("features", {})
        req = requested.get((old.source, old.canonical_url), {})
        vigente = (
            recaptured["facts"]["price_usd"] if recaptured and recaptured["acreditada"]
            and (not viewed.get("problem") or viewed["problem"][0] != "identidad") else None
        )
        model = state["candidates"].get(key) if key in state["keep"] else None
        labels = (
            old.evidencia_precio_anterior == "csv_plusvalia" and old.geo_band == "norte",
            old.geo_band == "franja_sur", old.geo_basis == "dos_parroquias_integramente_al_norte",
            old.caso_renta, old.caso_terreno, old.price_usd < 12000,
            any(pd.notna(a) and a > 5000 for a in three_areas),
        )
        cases.append({
            "property_id_previo": old.property_id, "source": old.source, "canonical_url": public_url(old.canonical_url),
            **dict(zip(("plusvalia_990", "franja_sur", "parroquia_47", "renta", "terreno", "precio_bajo", "area_extrema"), labels, strict=True)),
            "decision": decision, "regla": rule, "motivo": reason,
            "property_id_maestro": current_id(state, key) if old.geo_band == "norte" else None,
            "parish_verificada": model["parish"] if model else None,
            "precio_historico": old.price_usd, "precio_recapturado": vigente,
            "precio_cambio": (old.price_usd != vigente) if vigente is not None else None,
            "capture_at": recaptured["scraped_at_utc"] if recaptured else None,
            "snapshot_id": recaptured["internal_id"] if recaptured else None,
            "http_traza_revision": latest.get("http_traza") if latest else None,
            "estado_solicitud": req.get("status"), "http_solicitud": req.get("http_status"),
            "snapshot_id_revision": latest["internal_id"] if latest else None,
            "capture_at_revision": latest["scraped_at_utc"] if latest else None,
            "operacion_observada": viewed.get("operation"), "oferta_renta_observada": viewed.get("rent_signal"),
            "lote_casa_observado": viewed.get("lot_of_house"), "precio_observado_revision": viewed.get("price_usd"),
            "area_construida_historica": old.construction_m2, "area_total_historica": old.total_m2,
            "area_construida_observada": fact.get("construction_m2"), "area_total_observada": fact.get("total_m2"),
            "area_terreno_observada": fact.get("land_m2"),
        })
    for key, captures in state["subjects"].items():
        pid = current_id(state, key) or next(iter(sorted(state["links"][key])), uid("identidad_en_auditoria", key))
        for raw in captures:
            f = raw["facts"]
            if raw["origin"] == ACQUIRED and raw["acreditada"] and f["price_usd"] is not None and f["operation"] == "venta":
                new_prices.append({
                    "property_id": pid, "canonical_url": public_url(raw["canonical_url"]), "capture_at": raw["scraped_at_utc"],
                    "price_usd": f["price_usd"], "snapshot_id": raw["internal_id"], "evidence": "listing_snapshots",
                    "evidencia_propia": True, "version": "recaptura_2026_11_30", "source_listado": raw["source"],
                })
    prices = pd.concat([prices, make_frame(new_prices, list(prices.columns))], ignore_index=True)
    prices = prices.sort_values(["property_id", "capture_at", "canonical_url"], kind="stable")
    evidence_columns = (
        *LEDGER_FIELDS, "capture_date", "price_usd", "price_currency", "geo_basis", "split_group",
        "grupo_elegibilidad", "linaje", "usos_previo_desarrollo", "previamente_explorado", "pin_individual",
    )
    return make_frame(ledger, LEDGER_FIELDS).sort_values("id_entrada"), make_frame(evidence, evidence_columns), make_frame(cases), prices


def reviewed_pairs(state):
    baseline = defaultdict(set)
    for (old_left, old_right), rules in state["historic_screen"].items():
        pair = tuple(sorted((state["old_by_pid"][old_left], state["old_by_pid"][old_right])))
        baseline[pair].update((old_left, old_right))

    def endpoint(key):
        if key in state["keep"]:
            return state["candidates"][key]["property_id"]
        return uid("identidad_en_auditoria", key)

    results = []
    for (a, b), review in state["reviews"].items():
        row_a, row_b = state["candidates"].get(a), state["candidates"].get(b)
        results.append({
            "left_property_id": endpoint(a), "right_property_id": endpoint(b),
            "left_snapshot_id": row_a["snapshot_id"] if row_a else None,
            "right_snapshot_id": row_b["snapshot_id"] if row_b else None,
            "left_source": row_a["source"] if row_a else a.split(":", 1)[0],
            "right_source": row_b["source"] if row_b else b.split(":", 1)[0],
            "left_disposition": disposition(a, state)[0], "right_disposition": disposition(b, state)[0],
            "historical_properties": "|".join(sorted(baseline.get((a, b), []))), **review,
        })
    # Las capturas de una misma identidad se ven como relaciones separadas de los pares entre viviendas.
    for key, a, b in state["exact_pairs"]:
        pid = endpoint(key)
        results.append({
            "left_property_id": pid, "right_property_id": pid, "left_snapshot_id": a["internal_id"],
            "right_snapshot_id": b["internal_id"], "left_source": a["source"], "right_source": b["source"],
            "left_disposition": "misma_identidad", "right_disposition": disposition(key, state)[0],
            "method": "url_canonica_url_solicitada_o_identidad_nativa", "same_building": False,
            "decision": "confirmar", "reason": "recapturas_del_mismo_anuncio",
        })
    return make_frame(results)


def acquisition_reports(c, live, state, frame):
    requests = make_frame(sql_records(
        live, "SELECT r.source,e.kind,e.status,COUNT(*) AS count FROM http_events e JOIN search_runs r USING(run_id) "
        "GROUP BY r.source,e.kind,e.status ORDER BY r.source,e.kind,e.status",
    ), ["source", "kind", "status", "count"])
    runs = make_frame(sql_records(live, "SELECT run_id,source,started,finished,status,settings FROM search_runs ORDER BY source,started"))
    pages = Counter(r["source"] for r in sql_records(live, "SELECT DISTINCT source,url FROM discoveries"))
    counts = Counter((r["source"], r["status"]) for r in state["queue"])
    failed_pages = Counter(r["source"] for r in sql_records(
        live, "SELECT r.source FROM extraction_errors e JOIN search_runs r USING(run_id) WHERE e.kind='page'",
    ))
    observed_errors = Counter()
    for r in requests.itertuples():
        if r.kind in {"detail", "page", "robots"} and (pd.isna(r.status) or 400 <= r.status < 600 and r.status not in (404, 410, 401, 403, 429)):
            observed_errors[r.source] += r.count
    pauses = {p["source"]: p["reason"] for p in sql_records(live, "SELECT source,reason FROM pauses")}
    stops = {
        r["source"]: r["detail"] for r in sql_records(
            live, "SELECT r.source,e.detail FROM http_events e JOIN search_runs r USING(run_id) WHERE e.kind='access_stop'",
        )
    }
    queue_source = {key_for(state, r["source"], r["url"]): r["source"] for r in state["queue"]}
    old_source = {key_for(state, r.source, r.canonical_url): r.source for r in state["master"].itertuples()}
    class_counts = Counter()
    source_inputs = Counter()
    net_new = Counter()
    net_current = Counter()
    eligible = Counter()
    for key, obs in state["subjects"].items():
        source = obs[0]["source"] if obs else queue_source.get(key, old_source.get(key))
        source_inputs[source] += 1
        if key in state["keep"]:
            r = state["candidates"][key]
            eligible[source] += 1
            if not r["lineage"]:
                net_new[source] += 1
                if r["observed"]["origin"] == ACQUIRED:
                    net_current[source] += 1
        else:
            class_counts[(source, disposition(key, state)[1])] += 1
    out = []
    rules = []
    for s, source in sorted(c["sources"].items()):
        if not source.get("enabled"):
            continue
        scoped = {k: counts[s, k] for k in ("pendiente", "leida", "retirada", "bloqueada", "error_ficha", "error_red", "error_http", "privacidad")}
        out.append({
            "source": s, "urls_descubiertas": pages[s], "urls_detalle_solicitadas": sum(scoped.values()) - scoped["pendiente"],
            "fichas_leidas": scoped["leida"], "retiradas_404_410": scoped["retirada"],
            "bloqueos": int(s in stops or s in pauses), "causa_pausa": stops.get(s, pauses.get(s, "")),
            "errores_ficha": scoped["error_ficha"] + scoped["privacidad"],
            "errores_http_o_red": scoped["error_red"] + scoped["error_http"], "errores_catalogo": failed_pages[s],
            "errores_http_o_red_observados": observed_errors[s],
            "urls_cola_no_leidas": scoped["pendiente"], "identidades_inventario": source_inputs[s],
            "descartes_por_regla": source_inputs[s] - eligible[s], "verificadas": eligible[s],
            "netas_nuevas_verificadas": net_new[s], "netas_nuevas_de_adquisicion": net_current[s],
        })
        left = source_inputs[s]
        for rule in STAGES:
            removed = class_counts[s, rule]
            rules.append({"source": s, "regla": rule, "antes": left, "retiradas": removed, "despues": left - removed})
            left -= removed
        assert left == eligible[s], "El embudo no concilia por fuente"
    assert sum(eligible.values()) == len(frame), "El embudo no suma el maestro"
    return make_frame(out), make_frame(rules), requests, runs


def prior_group_review(state, frame):
    counts = state["master"].split_group.value_counts()
    largest = sorted(counts[counts.eq(counts.max())].index)[0]
    assignments = frame.set_index("property_id")["split_group"].to_dict()
    group_sizes = frame["split_group"].value_counts().to_dict()
    return make_frame([
        {
            "property_id_previo": r.property_id, "split_group_previo": largest, "tamano_previo": counts[largest],
            "geo_basis_previa": r.geo_basis,
            "pin_previo_masivamente_compartido": (
                pin_cell((r.latitude, r.longitude)) in state["shared"] if pd.notna(r.latitude) and pd.notna(r.longitude)
                else None
            ),
            "decision": disposition(key, state)[0], "property_id_maestro": (pid := current_id(state, key)),
            "split_group_nuevo": (group := assignments.get(pid)), "tamano_grupo_nuevo": group_sizes.get(group),
        }
        for r in state["master"].loc[state["master"].split_group.eq(largest)].itertuples()
        for key in [key_for(state, r.source, r.canonical_url)]
    ])


def git_report(root):
    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, check=True).stdout.decode("utf-8", errors="replace")

    tracked = git("ls-files", "-z").rstrip("\0").split("\0")
    images = [p for p in tracked if Path(p).suffix.casefold() in {".jpg", ".jpeg", ".png", ".gif", ".webp", ".avif", ".bmp", ".svg", ".tiff", ".ico", ".heic"}]
    html = [p for p in tracked if Path(p).suffix.casefold() in {".htm", ".html", ".mhtml"}]
    findings = []
    for path in html:
        data = git("show", ":" + path)
        if CONTACT_VALUE.search(data) or "<img" in data.casefold() or "og:image" in data.casefold():
            findings.append(path)
    return {
        "imagenes_rastreadas": images, "html_revisado": html, "html_con_indicadores_privacidad": findings,
        "remoto_privado": "sin_remoto_configurado" if not git("remote").strip() else "privacidad_no_acreditada",
    }


def metrics(state, frame):
    columns = ("construction_m2", "land_m2", "parking_spaces", "age_years", "property_condition", "hoa_monthly_usd")
    def describe(df):
        missing = {}
        for k in columns:
            pop = df.loc[df.property_type.eq("casa")] if k == "land_m2" else df
            missing[k] = {"nulos": int(pop[k].isna().sum()), "total": len(pop),
                          "pct": round(100 * float(pop[k].isna().mean()), 2) if len(pop) else None}
        return {
            "filas": len(df), "tipos": df.property_type.value_counts().to_dict(),
            "fuentes": df.source.value_counts().to_dict(), "split": df.split.value_counts().to_dict(),
            "grupos": df.split_group.nunique(), "grupo_maximo": int(df.groupby("split_group").size().max()) if len(df) else 0,
            "nulos": missing,
            "geo_construccion_pct_nulo": round(100 * float(df.loc[df.source.eq("geo"), "construction_m2"].isna().mean()), 2)
            if df.source.eq("geo").any() else None,
        }
    old_own = state["master"].geo_band.eq("norte") & state["master"].evidencia_precio_anterior.isin(["sqlite", "jsonl"])
    return {"previo": describe(state["master"]), "previo_norte_precio_acreditado": int(old_own.sum()), "nuevo": describe(frame)}
