"""Exporta métricas, embudos, procedencia y diccionario del corte ampliado."""

import json
from collections import Counter
from urllib.parse import urlsplit

import pandas as pd

from .common import canonical
from .growth_candidates import identity
from .growth_fields import FIELD_ORIGINS
from .growth_review import recovery_rows
from .parsers import classify, price
from .schema import FIELDS
from .storage import rows
from .training_split import MODEL_NUMBERS

RUN_FILTER = "r.command IN ('pilot','growth','review','probe')"


def labeled_rows(traces, matched, reserved, base_ledger):
    for r in traces:
        k = r["key"]
        if r["final_status"] != "elegible":
            continue
        if k in matched:
            pid, state, reason = matched[k]
            r.update(property_id=pid, final_status=state, reason=reason, stage="deduplicacion")
        elif k in reserved:
            r.update(final_status="reserva", reason=reserved[k], stage="deduplicacion")
        else:
            raise ValueError(f"Falta decisión para candidato {k}.")
    previous = [{**r, "capture_kind": "linea_base"} for r in base_ledger]
    return pd.concat((pd.DataFrame(previous), pd.DataFrame(traces)), ignore_index=True)


def recovery_audit(c, db, base, master, price_rows, traces):
    result = recovery_rows(c["root"])
    # En alias de la misma ficha interesa la evaluación de la captura vigente.
    evaluated = {canonical(r["url"]): r for r in traces if r["reason"] != "misma_identidad_publicada"}
    by_identity = {r["key"]: r for r in evaluated.values()}
    attempts = {
        canonical(r["url"]): r
        for r in rows(
            db,
            "SELECT e.url,e.ts,e.status FROM http_events e JOIN search_runs r USING(run_id) WHERE "
            + RUN_FILTER
            + " AND e.kind='detail' ORDER BY e.ts",
        )
    }
    final_by_id = master.set_index("property_id").to_dict("index")
    for row in result:
        url = canonical(row["url"])
        r = evaluated.get(url)
        if r is None and urlsplit(url).hostname == "www.plusvalia.com":
            r = by_identity.get(identity("plusvalia", url))
        attempt = attempts.get(url)
        if attempt:
            row.update(reconsulta_utc=attempt["ts"], http_reconsulta=attempt["status"])
        if attempt and attempt["status"] in (404, 410):
            row.update(decision="excluida_del_corte", evidencia=f"Ficha retirada. HTTP {attempt['status']}")
            continue
        if r:
            state = r["final_status"]
            row.update(
                decision=(
                    "vivienda_distinta_recuperada"
                    if state == "nueva"
                    else (
                        "duplicado_confirmado"
                        if state in {"enlace_base", "duplicada"}
                        else "excluida_del_corte"
                    )
                ),
                property_id=r["property_id"],
                evidencia=r["reason"],
                snapshot_id=r["snapshot_id"],
                capture_date=r["capture_date"],
            )
        elif row["decision"] == "excluida_pendiente_de_evidencia":
            row["evidencia"] += " | sin ficha adicional verificable en este corte"
    for r in base[base["geo_basis"].eq("dos_parroquias_integramente_al_norte")].itertuples():
        final = final_by_id[r.property_id]
        result.append(
            {
                "input_file": "viviendas_limpias.parquet",
                "input_row": int(r.matrix_row),
                "url": price_rows[r.property_id]["url"],
                "decision_anterior": "dos_parroquias_integramente_al_norte",
                "sector_declarado": r.sector,
                "decision": "evidencia_geografica_actualizada"
                if final["geo_basis"] != r.geo_basis
                else "ubicacion_historica_sin_reclasificar",
                "property_id": r.property_id,
                "evidencia": final["geo_basis"],
                "snapshot_id": final["snapshot_id"],
                "capture_date": final["capture_date"],
            }
        )
    return pd.DataFrame(result)


def event_metrics(db, c, traces):
    captures = Counter(
        (r["source"], r["command"])
        for r in rows(
            db,
            "SELECT l.source,r.command FROM listing_snapshots s JOIN search_runs r USING(run_id) JOIN listings l USING(listing_id) WHERE "
            + RUN_FILTER,
        )
    )
    routes = rows(
        db,
        "SELECT r.source,r.command,r.status,r.settings,r.run_id,r.started,r.finished FROM search_runs r WHERE "
        + RUN_FILTER
        + " ORDER BY r.started",
    )
    requests = rows(
        db,
        "SELECT r.source,e.kind,e.status,e.detail,e.ts FROM http_events e JOIN search_runs r USING(run_id) WHERE "
        + RUN_FILTER
        + " ORDER BY e.ts",
    )
    discovery = rows(
        db,
        "SELECT d.source,d.url,d.candidate FROM discoveries d JOIN search_runs r USING(run_id) WHERE "
        + RUN_FILTER,
    )
    page_counts = Counter(
        r["source"]
        for r in rows(
            db,
            "SELECT r.source FROM pages p JOIN search_runs r USING(run_id) WHERE "
            + RUN_FILTER
            + " AND p.state='done'",
        )
    )
    cards = Counter(r["source"] for r in discovery)
    queue = Counter(
        {
            (r["source"], r["state"]): r["n"]
            for r in rows(db, "SELECT source,state,count(*) n FROM discovered_urls GROUP BY source,state")
        }
    )
    unique = {s: {r["url"] for r in discovery if r["source"] == s} for s in c["sources"]}
    out = []
    meta = []
    for key, spec in c["sources"].items():
        items = [r for r in traces if r["source"] == key]
        eligible = [r for r in items if r["stage"] == "deduplicacion"]
        new = Counter(r.get("capture_kind", "") for r in eligible if r["final_status"] == "nueva")
        stops = [r["detail"] for r in requests if r["source"] == key and r["kind"] == "access_stop"]
        technical = [r["status"] for r in requests if r["source"] == key and r["status"] in (401, 403, 429)]
        robots = [r for r in requests if r["source"] == key and r["kind"] == "robots_summary"]
        disallowed = sum(r["source"] == key and r["kind"] == "robots_disallowed" for r in requests)
        last = robots[-1] if robots else {}
        robots_data = json.loads(last.get("detail") or "{}")
        selections = [r for r in routes if r["source"] == key]
        label = selections[-1]["status"] if selections else "sin_corrida_de_captura"
        out.append(
            {
                "source": key,
                "name": spec["name"],
                "status": label,
                "pages_recent": page_counts[key],
                "cards": cards[key],
                "unique_urls_discovered": len(unique[key]),
                "pending_urls": queue[key, "pending"],
                "failed_urls": queue[key, "failed"],
                "gone_urls": queue[key, "gone"],
                "new_capture_snapshots": sum(n for (source, _), n in captures.items() if source == key),
                "pilot_snapshots": captures[key, "pilot"],
                "review_snapshots": captures[key, "review"],
                "different_listings_audited": len(items),
                "eligible": len(eligible),
                "links_to_baseline": sum(r["final_status"] == "enlace_base" for r in eligible),
                "reserve": sum(r["final_status"] == "reserva" for r in eligible),
                "new_net": sum(new.values()),
                "new_net_from_live": new["recaptura_o_ficha_nueva"],
                "new_net_from_archive": new["recuperacion_de_archivo"],
                **{
                    v + "_pct": round(100 * sum(bool(r.get(v)) for r in eligible) / len(eligible), 2)
                    if eligible
                    else None
                    for v in ("construction_observed", "age_observed", "pin_observed")
                },
                "exclusion_reasons": json.dumps(
                    Counter(r["reason"] for r in items if r["final_status"] == "excluida"),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
        )
        meta.append(
            {
                "source": key,
                "name": spec["name"],
                "base": spec["base"],
                "enabled": bool(spec["enabled"]),
                "terms": spec.get("terms", ""),
                "method": spec["status"],
                "run_status": label,
                "robots_policy": c["scraping"]["robots_policy"],
                "robots_http": last.get("status"),
                "robots_checked_at": last.get("ts"),
                "robots_available": robots_data.get("available"),
                "disallowed_requests": disallowed if robots else None,
                "sitemaps": "|".join(robots_data.get("sitemaps", [])),
                "technical_access_denials": "|".join(map(str, technical)),
                "stops": "|".join(stops),
            }
        )
    return pd.DataFrame(out), pd.DataFrame(meta), pd.DataFrame(routes)


def precision_history(db, baseline_prices, ledger, master):
    active = {r["canonical_url"]: r["property_id"] for r in master.to_dict("records")}
    for r in ledger:
        if r["property_id"]:
            active[canonical(r["url"])] = r["property_id"]
    result = {}
    for pid, r in baseline_prices.items():
        at = r["observed_price_date"]
        p = float(r["observed_price_usd"])
        result[pid, r["url"], at, p] = {
            "property_id": pid,
            "url": r["url"],
            "capture_at": at,
            "price_usd": p,
            "snapshot_id": "",
            "evidence": r["price_evidence"],
        }
    for r in rows(
        db,
        "SELECT l.canonical_url,s.scraped_at_utc,s.internal_id,s.payload FROM listing_snapshots s JOIN listings l USING(listing_id) ORDER BY s.scraped_at_utc,s.internal_id",
    ):
        url = canonical(r["canonical_url"])
        if url not in active:
            continue
        raw = json.loads(r["payload"])
        kind, operation = classify(
            raw.get("property_type_raw"), raw.get("operation_raw"), raw.get("title"), raw.get("description")
        )
        if operation != "venta" or kind not in ("casa", "departamento"):
            continue
        val, _ = price(raw.get("price_raw"), raw.get("price_currency"))
        if val is None or val <= 0 or raw.get("multiple_offers") or raw.get("retired"):
            continue
        pid = active[url]
        at = r["scraped_at_utc"]
        result[pid, url, at, val] = {
            "property_id": pid,
            "url": url,
            "capture_at": at,
            "price_usd": val,
            "snapshot_id": r["internal_id"],
            "evidence": "listing_snapshots",
        }
    return pd.DataFrame(result.values()).sort_values(["property_id", "capture_at", "url"])


def dictionary(master, features):
    known = {
        "capture_date": ("día UTC", "Fecha de la observación seleccionada para el precio"),
        "capture_at": ("ISO 8601", "Instante en SQLite cuando se conoce"),
        "snapshot_id": ("", "Identificador de la captura seleccionada en SQLite"),
        "price_changed": ("", "El precio difiere del corte anterior o cambia entre observaciones integradas"),
        "unit_floor": ("pisos", "Piso explícito de la unidad. Planta baja corresponde a cero"),
        "unit_type": ("", "Suite, penthouse o dúplex cuando se identifica explícitamente"),
        "view": ("", "Vista de la unidad indicada expresamente en la ficha"),
        "is_preventa": ("", "Preventa identificada con importe y unidad individual"),
        "geo_band": ("", "Norte desde La Y o franja urbana de hasta 1.000 m al sur"),
        "geo_basis": ("", "Evidencia geográfica, como pin observado o parroquia"),
        "distance_south_m": ("m", "Distancia meridional firmada desde La Y"),
        "full_bathrooms": ("baños", "Baños completos con desglose publicado"),
        "price_usd": ("USD", "Importe total anunciado para venta de una unidad"),
        "sector": ("", "Sector del anuncio o parroquia corroborada"),
        "split": ("", "Partición fijada por grupo de separación"),
        "quality_flags": ("JSON", "Alertas de consistencia y valores atípicos para revisión"),
    }
    sensitive = {
        "property_id",
        "split",
        "split_group",
        "matrix_row",
        "snapshot_id",
        "member_count",
        "sources",
        "source",
        "price_source",
        "price_date",
        "price_currency",
        "capture_date",
        "capture_at",
        "price_changed",
        "price_usd",
        "canonical_url",
        "quality_flags",
    }
    records = []
    for k in master:
        field = FIELDS.get(k, ("", "", ""))
        unit, definition = known.get(k, (field[1], field[2]))
        origin = "observado"
        if k.endswith("_source") and k.removesuffix("_source") in FIELD_ORIGINS:
            definition = "Detalle de origen de " + k.removesuffix("_source") + ": structured o text_parsed"
            origin = "metadato"
        elif k in sensitive or k in {"geo_band", "geo_basis", "distance_south_m", "age_years"}:
            origin = "derivado_o_metadato"
        records.append(
            {
                "file": "viviendas_limpias",
                "column": k,
                "unit": unit,
                "definition": definition or f"Metadato {k}",
                "origin": origin,
                "leaky": k in sensitive,
                "predictor_allowed": k in features or k in {"property_type", "sector", "geo_band"},
            }
        )
    for k in features:
        definition = (
            "Indicador de valor ausente en la observación"
            if k.endswith("__faltante")
            else "Categoría codificada o predictor preprocesado según preprocesamiento.json"
        )
        records.append(
            {
                "file": "train/validation/test",
                "column": k,
                "unit": "",
                "definition": definition,
                "origin": "derivado",
                "leaky": False,
                "predictor_allowed": True,
            }
        )
    records.append(
        {
            "file": "train/validation/test",
            "column": "price_usd",
            "unit": "USD",
            "definition": "Objetivo de regresión",
            "origin": "observado",
            "leaky": True,
            "predictor_allowed": False,
        }
    )
    return pd.DataFrame(records)


def summarize(base, master, traces):
    before = {field: int(base[field].isna().sum()) for field in MODEL_NUMBERS}
    after = {field: int(master[field].isna().sum()) for field in MODEL_NUMBERS}

    def transforms(v):
        return {str(k): int(n) for k, n in v.items()}

    return {
        "baseline": len(base),
        "properties": len(master),
        "net_added": len(master) - len(base),
        "splits": transforms(master["split"].value_counts()),
        "price_source": transforms(master["price_source"].value_counts()),
        "old_price_source": transforms(base["price_source"].value_counts()),
        "types": transforms(master["property_type"].value_counts()),
        "geo_band": transforms(master["geo_band"].value_counts()),
        "missing_before": before,
        "missing_after": after,
        "price_changed": int(master["price_changed"].sum()),
        "candidate_disposition": dict(Counter(r["final_status"] for r in traces)),
        "candidate_first_failure": dict(
            Counter(r["stage"] for r in traces if r["final_status"] == "excluida")
        ),
        "coordinates_from_new_evidence": int(
            master["latitude"].notna().sum() - base["latitude"].notna().sum()
        ),
    }


def report_text(summary, source_yield, sources, review, cut):
    n, old = summary["properties"], summary["baseline"]

    def numeric(value):
        return f"{value:,}".replace(",", ".")

    result = [
        f"# Ampliación de viviendas en venta en Quito · {cut}",
        f"El maestro pasa de **{numeric(old)}** a **{numeric(n)} viviendas**. El aporte neto es **{numeric(n - old)}**. "
        f"La diferencia frente a 2.000 es **{numeric(max(0, 2000 - n))}**. "
        f"Tipos conservados. {summary['types'].get('casa', 0)} casas y {summary['types'].get('departamento', 0)} departamentos.",
        "## Fuentes y rendimiento",
        "Cada cifra de ficha corresponde a una captura. Las candidatas auditadas también incluyen fichas antiguas reexaminadas. "
        "Las viviendas nuevas se atribuyen a la ficha representativa. El reparto por precio se calcula por separado.",
    ]
    for row in source_yield.itertuples():
        if row.different_listings_audited or row.new_capture_snapshots:
            result.append(
                f"- **{row.name}**. {row.cards} observaciones de catálogo, {row.unique_urls_discovered} URLs, "
                f"{row.new_capture_snapshots} capturas de la ampliación, {row.eligible} identidades elegibles, "
                f"{row.new_net} viviendas nuevas ({row.new_net_from_live} con captura reciente y {row.new_net_from_archive} recuperadas del archivo), "
                f"{row.links_to_baseline} enlaces con el maestro anterior y {row.pending_urls} URLs pendientes en cola."
            )
    stopped = sources.loc[sources["run_status"].isin({"blocked", "stopped"})]
    if len(stopped):
        result.append("### Acceso detenido")
        for row in stopped.itertuples():
            result.append(
                f"- {row.name}. Estado {row.run_status}. {row.stops or row.technical_access_denials or row.method}."
            )
    result.extend(
        (
            "### Cuota del precio publicado",
            "\n".join(
                f"- {k} · {v} viviendas ({100 * v / n:.2f} %), antes {100 * summary['old_price_source'].get(k, 0) / old:.2f} %."
                for k, v in sorted(summary["price_source"].items(), key=lambda x: -x[1])
            ),
            "La procedencia del CSV histórico de Plusvalía sigue pendiente. Las capturas nuevas del adaptador quedan identificadas por URL, corrida y evidencia. "
            "Las fuentes y sus límites se documentan en reports/sources.csv, reports/source_yield.csv y docs/source_audit.md.",
            "## Embudo y calidad",
            f"Se revisaron {sum(summary['candidate_disposition'].values())} registros candidatos, con el siguiente resultado.",
            "\n".join(
                f"- {state.replace('_', ' ')} · {value}"
                for state, value in sorted(summary["candidate_disposition"].items())
            ),
            "Las primeras reglas que impidieron inclusión se desglosan en auditoria/embudo.csv y la evidencia individual en excluded_records.csv.",
            f"La revisión dirigida conserva {len(review)} filas de auditoría, incluidas las 55 de discordancia parroquial. "
            + ", ".join(
                f"{k.replace('_', ' ')} ({v})" for k, v in sorted(review["decision"].value_counts().items())
            )
            + ".",
            "Se mantiene la cartografía de las 32 parroquias urbanas y la franja de hasta 1 km al sur de La Y. "
            "La ubicación genérica heredada queda indicada en el maestro. Los casos nuevos de parroquias discordantes se reservaron.",
            "### Faltantes observados",
            "\n".join(
                f"- {k} · {summary['missing_before'][k]} ({100 * summary['missing_before'][k] / old:.2f} %) → "
                f"{v} ({100 * v / n:.2f} %)."
                for k, v in summary["missing_after"].items()
            ),
            "Se marcan extremos con mediana y MAD por tipo y parroquia, con respaldo por tipo si el estrato es pequeño. "
            "El precio medio por superficie solo se usa para auditoría. Las observaciones antiguas y nuevas del precio quedan en price_history.csv.",
            "## Archivos para entrenamiento y reproducción",
            f"Entrenamiento contiene {summary['splits']['train']} filas, validación {summary['splits']['validation']} y prueba {summary['splits']['test']}. "
            "Las 41 columnas predictoras mantienen su orden y el objetivo es price_usd. El preprocesamiento conserva las reglas publicadas del corte anterior. "
            "Los atributos añadidos y su procedencia están en el maestro y en data_dictionary.csv.",
            "Las viviendas previas conservan ID y partición. Las nuevas heredan el grupo relacionado cuando corresponde y los grupos nuevos se asignan por hash. "
            "Si existe evidencia que conecta distintas particiones históricas, los candidatos relacionados se reservan.",
            "~~~powershell\n.\\.venv\\Scripts\\python -m quito_scraper all\n.\\.venv\\Scripts\\python -m quito_scraper.training\n~~~",
            "Los dos comandos reconstruyen este corte con la instantánea de SQLite indicada en el manifiesto y las referencias versionadas del corte anterior.",
        )
    )
    return "\n\n".join(result) + "\n"
