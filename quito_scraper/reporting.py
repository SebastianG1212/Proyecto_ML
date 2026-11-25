import csv
import hashlib
import json
from collections import Counter

import pandas as pd

from . import VERSION
from .dedup import CANDIDATE_COLUMNS
from .exports import (
    csvfile,
    datasets,
    dictionary,
    markdown,
    payloads,
    publish,
    review_sample,
)
from .processing import STAGES
from .schema import FIELDS, FINAL_ONLY
from .storage import rows


def report(db, c):
    normal, final = datasets(db, c)
    out = c["report_dir"]

    def save(name, records, keys):
        csvfile(out / (name + ".csv"), records, keys.split() if isinstance(keys, str) else keys)

    def query(name, sql):
        cur = db.execute(sql)
        save(name, [dict(x) for x in cur], [x[0] for x in cur.description])

    nu = lambda sql: db.execute(sql).fetchone()[0]
    query("scraping_runs", "SELECT * FROM search_runs ORDER BY started")
    query(
        "search_queries",
        "SELECT q.*,p.url,p.state,p.processed_at,p.cards,p.run_id FROM pages p JOIN search_queries q USING(query_id) ORDER BY q.source,q.seed,p.rowid",
    )
    query("extraction_errors", "SELECT * FROM extraction_errors ORDER BY ts")
    query("screening_overrides", "SELECT * FROM screening_overrides ORDER BY ts")
    query(
        "http_status_by_source",
        "SELECT r.source,h.kind,h.status,count(*) requests FROM http_events h JOIN search_runs r USING(run_id) GROUP BY r.source,h.kind,h.status",
    )
    query("discovery_evidence", "SELECT * FROM discoveries ORDER BY rowid")
    query(
        "duplicate_groups",
        "SELECT g.*,l.source,l.canonical_url FROM duplicate_groups g JOIN listings l USING(listing_id) ORDER BY property_id,l.source",
    )
    query("filter_decisions", "SELECT * FROM filter_decisions ORDER BY listing_id,rowid")
    query("review_history", "SELECT * FROM review_history ORDER BY id")
    candidates = payloads(db, "duplicate_candidates")
    save("duplicate_candidates", candidates, CANDIDATE_COLUMNS)
    dup_types = Counter(
        (
            "dentro_fuente" if x["source_left"] == x["source_right"] else "entre_fuentes",
            x["suggestion"],
            x["review_status"],
        )
        for x in candidates
    )
    save(
        "duplicate_summary",
        [
            {"scope": k[0], "suggestion": k[1], "review_status": k[2], "pairs": v}
            for k, v in sorted(dup_types.items())
        ],
        "scope suggestion review_status pairs",
    )
    exc = [r for r in normal if r["inclusion_status"] != "included"]
    excluded = [dict(r) for r in exc]
    excluded.extend(
        rows(
            db,
            """SELECT u.source,u.url,json_extract(d.card,'$.title') title,
                      'screened' inclusion_status,d.reason exclusion_reason,d.card location_evidence
               FROM discovered_urls u JOIN discoveries d ON d.rowid=(
                   SELECT max(s.rowid) FROM discoveries s WHERE s.source=u.source AND s.url=u.url
               ) WHERE u.state='screened' ORDER BY u.source,u.url""",
        )
    )
    for r in rows(
        db,
        """SELECT u.* FROM discovered_urls u WHERE u.state IN ('failed','gone')
                  AND NOT EXISTS(SELECT 1 FROM listing_snapshots s JOIN listings l USING(listing_id)
                  WHERE s.url=u.url AND l.source=u.source)""",
    ):
        excluded.append(
            {**r, "inclusion_status": "extraction_failed", "exclusion_reason": "Ver extraction_errors.csv"}
        )
    save(
        "excluded_records",
        excluded,
        "listing_id source url title inclusion_status exclusion_reason location_evidence quality_flags",
    )
    passed = {
        r["stage"]: r["n"]
        for r in rows(db, "SELECT stage,count(*) n FROM filter_decisions WHERE outcome='pass' GROUP BY stage")
    }
    step = [
        ("tarjetas_observadas", nu("SELECT count(*) FROM discoveries")),
        ("urls_unicas", nu("SELECT count(*) FROM discovered_urls")),
        ("urls_candidatas", nu("SELECT count(*) FROM discovered_urls WHERE state!='screened'")),
        (
            "urls_procesadas",
            nu(
                "SELECT count(*) FROM (SELECT DISTINCT l.source,s.url FROM listing_snapshots s JOIN listings l USING(listing_id))"
            ),
        ),
        ("anuncios_normalizados", len(normal)),
    ]
    step.extend((k, passed.get(k, 0)) for k in STAGES)
    step.append(("inmuebles_finales", len(final)))
    counts = [
        {"stage": k, "remaining": n, "removed": step[i - 1][1] - n if i else 0}
        for i, (k, n) in enumerate(step)
    ]
    save("filter_summary", counts, "stage remaining removed")
    sc = []
    for source, spec in c["sources"].items():

        def scalar(sql, source=source):
            return db.execute(sql, (source,)).fetchone()[0]

        regs = [r for r in normal if r["source"] == source]
        infos = rows(
            db, "SELECT min(started) first,max(finished) last FROM search_runs WHERE source=?", (source,)
        )[0]
        sc.append(
            dict(
                source=source,
                name=spec["name"],
                base=spec["base"],
                enabled=spec["enabled"],
                audit=spec["status"],
                seeds=json.dumps(spec.get("seeds", []), ensure_ascii=False),
                **infos,
                pages=scalar(
                    "SELECT count(*) FROM http_events h JOIN search_runs r USING(run_id) WHERE r.source=? AND kind='page' AND h.status=200"
                ),
                cards=scalar("SELECT count(*) FROM discoveries WHERE source=?"),
                urls=scalar("SELECT count(*) FROM discovered_urls WHERE source=?"),
                http_ok=scalar(
                    "SELECT count(*) FROM http_events h JOIN search_runs r USING(run_id) WHERE r.source=? AND h.status BETWEEN 200 AND 299"
                ),
                http_errors=scalar(
                    "SELECT count(*) FROM http_events h JOIN search_runs r USING(run_id) WHERE r.source=? AND (h.status>=400 OR h.status IS NULL)"
                ),
                complete=sum(r["extraction_status"] == "completa" for r in regs),
                partial=sum(r["extraction_status"] == "parcial" for r in regs),
                listings=len(regs),
                included=sum(r["inclusion_status"] == "included" for r in regs),
                excluded=sum(r["inclusion_status"] == "excluded" for r in regs),
                review=sum(r["inclusion_status"] == "needs_review" for r in regs),
                verified=bool(regs),
                representatives=sum(r["source"] == source for r in final),
                unique_with_source=scalar(
                    "SELECT count(DISTINCT property_id) FROM duplicate_groups JOIN listings USING(listing_id) WHERE source=?"
                ),
            )
        )
    save("sources", sc, sc[0].keys())
    save(
        "coverage_by_source",
        sc,
        "source listings included excluded review representatives unique_with_source",
    )
    frame = pd.DataFrame(final, columns=FIELDS)
    listings = pd.DataFrame(normal, columns=FIELDS)
    target_sectors = c["sectors"]["secondary" if c["sectors"]["study_area"] == "secondary" else "included"]
    sectors = sorted(set(target_sectors) | {r["sector_normalized"] for r in final})
    cov = [{"sector": s, "properties": sum(r["sector_normalized"] == s for r in final)} for s in sectors]
    save("coverage_by_sector", cov, "sector properties")
    valid = listings[listings["inclusion_status"] == "included"]
    for name, df, dims in [
        ("source_by_sector", valid, ["source", "sector_normalized"]),
        ("sector_by_type", frame, ["sector_normalized", "property_type"]),
        ("property_types", frame, ["property_type"]),
    ]:
        data = df.groupby(dims, dropna=False).size().reset_index(name="n").to_dict("records")
        save(name, data, dims + ["n"])
    miss = []
    for scope, groups in [
        ("final", [("todos", frame)]),
        ("fuente_anuncios", listings.groupby("source")),
        ("sector_final", frame.groupby("sector_normalized")),
    ]:
        for key, grp in groups:
            for name in FIELDS:
                if scope == "fuente_anuncios" and name in FINAL_ONLY:
                    continue
                n = int(grp[name].isna().sum())
                miss.append(
                    {
                        "scope": scope,
                        "group": key,
                        "variable": name,
                        "n": len(grp),
                        "missing": n,
                        "percent": round(100 * n / len(grp), 2) if len(grp) else None,
                    }
                )
    save("missing_values", miss, "scope group variable n missing percent")
    distributions = []
    for field in ("price_usd", "construction_m2", "total_m2", "bedrooms"):
        vals = pd.to_numeric(frame[field].dropna())
        distributions.append(
            dict(
                variable=field,
                n=len(vals),
                **{
                    k: float(vals.quantile(q)) if len(vals) else None
                    for k, q in (("min", 0), ("p25", 0.25), ("median", 0.5), ("p75", 0.75), ("max", 1))
                },
            )
        )
    save("distributions", distributions, "variable n min p25 median p75 max")
    group_sizes = Counter(
        r["n"] for r in rows(db, "SELECT count(*) n FROM duplicate_groups GROUP BY property_id")
    )
    save(
        "duplicate_group_sizes",
        [{"size": n, "groups": v} for n, v in sorted(group_sizes.items())],
        "size groups",
    )
    dictionary(c, final or normal)
    sample_ids = review_sample(db, c, normal)
    audited_ids = set()
    comparisons = Counter()
    field_audit = out / "field_audit.csv"
    if field_audit.is_file():
        with field_audit.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row["internal_id"] in sample_ids:
                    audited_ids.add(row["internal_id"])
                    comparisons[row["result"]] += 1
    if final:
        chart(out, frame)
    missing_core = {
        k: round(100 * frame[k].isna().mean(), 1) if len(frame) else None
        for k in ("price_usd", "construction_m2", "total_m2", "bedrooms", "age_years")
    }
    stats = {
        "normalized": len(normal),
        "accepted": passed.get("consistencia", 0),
        "final": len(final),
        "pending_pairs": sum(x["review_status"] == "pendiente" for x in candidates),
        "confirmed_groups": sum(v for k, v in group_sizes.items() if k > 1),
        "area_conflicts": sum(
            "conflicto_" in r["quality_flags"] and "_m2" in r["quality_flags"] for r in normal
        ),
        "ambiguous_prices": sum(r["price_qualifier"] not in ("total", "negociable") for r in normal),
        "price_valid_pct": round(100 * sum((r["price_usd"] or 0) > 0 for r in normal) / len(normal), 2)
        if normal
        else None,
        "specific_location_pct": round(100 * sum(r["parish"] is not None for r in normal) / len(normal), 2)
        if normal
        else None,
        "construction_available_pct": round(
            100 * sum(r["construction_m2"] is not None for r in normal) / len(normal), 2
        )
        if normal
        else None,
        "location_review": sum(r["location_status"] == "review" for r in normal),
        "shared_pins": sum("pin_compartido" in r["quality_flags"] for r in normal),
        "review_listings": sum(r["inclusion_status"] == "needs_review" for r in normal),
        "repeated_discoveries": step[0][1] - step[1][1],
        "repeated_cards_same_page": nu(
            "SELECT coalesce(sum(n-u),0) FROM (SELECT count(*) n,count(DISTINCT url) u FROM discoveries GROUP BY run_id,query_id,page)"
        ),
        "urls_multiple_queries": nu(
            "SELECT count(*) FROM (SELECT 1 FROM discoveries GROUP BY source,url HAVING count(DISTINCT query_id)>1)"
        ),
        "listings_multiple_runs": nu(
            "SELECT count(*) FROM (SELECT 1 FROM listing_snapshots GROUP BY listing_id HAVING count(DISTINCT run_id)>1)"
        ),
        "exact_native_pairs": sum(r["suggestion"] == "identidad_nativa" for r in candidates),
        "probable_pairs": sum(r["suggestion"] == "probable" for r in candidates),
        "duplicate_members_removed": passed.get("consistencia", 0) - len(final),
        "historical_snapshots": nu("SELECT count(*) FROM listing_snapshots"),
        "human_reviews": nu("SELECT count(*) FROM review_history"),
        "audit_sample_size": len(sample_ids),
        "audit_listings_checked": len(audited_ids),
        "audit_field_matches": comparisons["coincide"],
        "audit_field_differences": comparisons["difiere"],
    }
    save("quality_summary", [stats], stats.keys())
    by_type = Counter(r["property_type"] for r in final)
    interval = rows(
        db, "SELECT min(scraped_at_local) first,max(scraped_at_local) last FROM listing_snapshots"
    )[0]
    top = sorted((r for r in cov if r["properties"]), key=lambda r: -r["properties"])[:6]
    enabled_coverage = ", ".join(
        f"{r['name']} ({r['listings']} fichas, {r['representatives']} representantes)"
        for r in sc
        if r["listings"]
    )
    no_observations = ", ".join(r["sector"] for r in cov if not r["properties"]) or "ninguno"
    sample_size_text = (
        "La muestra queda por debajo de la meta orientativa de 2.000 viviendas."
        if len(final) < 2000
        else "La muestra alcanza al menos 2.000 viviendas."
    )
    sections = [
        (
            "Objetivo",
            "Construir una muestra de anuncios individuales con precio total de venta en USD para una fase posterior de regresión.",
        ),
        (
            "Delimitación geográfica",
            "Quito urbano al norte de la línea este–oeste por La Y. Se cruza el pin con la cartografía parroquial municipal. Los valles y Calderón quedan fuera del universo principal. Una franja de incertidumbre retiene casos para revisión.",
        ),
        (
            "Fuentes consultadas",
            "\\n".join(f"- {r['name']}. {r['audit']}. Fichas procesadas: {r['listings']}." for r in sc),
        ),
        (
            "Metodología de scraping",
            "Descubrimiento en catálogos públicos, paginación observada y extracción HTML de fichas con registro de hora local y UTC. Cada tarjeta y su consulta quedan en discovery_evidence.csv.",
        ),
        (
            "Arquitectura",
            "Cliente HTTP con ritmo limitado → cola y capturas SQLite → normalización → reglas → comparación por pares → CSV y Parquet.",
        ),
        (
            "Estrategia de extracción",
            "En Geo se recorren las dos búsquedas municipales y los sectores enlazados. Un pin claramente exterior permite descartar la tarjeta amplia. Las tarjetas sin pin pasan a extracción. Virtux y AC se recorren por sus catálogos paginados de venta.",
        ),
        (
            "Variables recopiladas",
            "Precio, superficies con significado diferenciado, dormitorios, baños, parqueos, antigüedad, amenidades, ubicación y procedencia. Consultar data_dictionary.csv.",
        ),
        (
            "Normalización",
            "Se distinguen importes totales, cuotas y precios ambiguos. Las áreas sin categoría constructiva conservan el significado genérico del portal. Los nulos identifican datos desconocidos.",
        ),
        (
            "Filtros y exclusiones",
            "\\n".join(
                f"- {x['stage']}: {x['remaining']} restantes, {x['removed']} salidas." for x in counts
            ),
        ),
        (
            "Deduplicación",
            f"De {stats['accepted']} anuncios elegibles quedaron {len(final)} representantes. Hay {stats['confirmed_groups']} grupos confirmados de tamaño mayor a uno y {stats['pending_pairs']} pares pendientes. El detalle por par incluye procedencia y evidencia. Los pares pendientes pueden inflar el total.",
        ),
        (
            "Resultados reales de extracción",
            f"Primera y última captura en hora de Quito: {interval['first']} a {interval['last']}. {stats['historical_snapshots']} capturas históricas, {len(normal)} anuncios procesados y {len(final)} inmuebles operativos. {stats['review_listings']} anuncios requieren revisión. Las filas screened son decisiones previas a ficha. Los errores, reintentos, cambios de precio y tiempos figuran en SQLite y en los anexos.",
        ),
        (
            "Cobertura",
            f"{by_type.get('casa', 0)} casas y {by_type.get('departamento', 0)} departamentos en {sum(r['properties'] > 0 for r in cov)} sectores o parroquias con observaciones. Sectores con mayor cobertura: "
            + ", ".join(f"{r['sector']} ({r['properties']})" for r in top)
            + f". Sectores configurados sin representantes en este corte: {no_observations}. "
            + f"Cobertura por fuente: {enabled_coverage}. Los representantes por fuente suman el total. "
            + "Un inmueble puede tener presencia en varios portales.",
        ),
        (
            "Datos faltantes",
            "Porcentaje de nulos entre representantes: "
            + ", ".join(f"{k} {v}%" for k, v in missing_core.items())
            + ". missing_values.csv desglosa por variable, fuente y sector.",
        ),
        (
            "Limitaciones y sesgos",
            (
                "Los precios corresponden a ofertas publicadas. La selección de portales y los pines aproximados afectan la cobertura. "
                f"Se intentó una segunda lectura de {len(audited_ids)} de las {len(sample_ids)} fichas muestreadas. "
                f"En los campos numéricos comparables hubo {comparisons['coincide']} coincidencias y {comparisons['difiere']} diferencias. "
                f"Además hubo {comparisons['sin_contraste']} valores sin contraste, {comparisons['ambos_ausentes']} campos ausentes en ambas lecturas, "
                f"{comparisons['solo_segunda_lectura']} valores presentes únicamente en la segunda lectura y {comparisons['lectura_fallida']} fichas con error de lectura. "
                "El archivo field_audit.csv identifica la evidencia y la hora de cada contraste realizado. "
                f"Las revisiones de fichas importadas suman {stats['human_reviews']}. Estas cifras no estiman precisión poblacional."
            ),
        ),
        (
            "Reproducibilidad",
            "Reinstalar las dependencias del README y ejecutar build con la base suministrada reproduce los derivados. Una nueva visita puede observar cambios. Los HTML recortados de tests se procesan en directorios temporales.",
        ),
        (
            "Suficiencia para ML",
            (
                f"{sample_size_text} Con {len(final)} representantes el uso inmediato es descriptivo y exploratorio. "
                f"La superficie construida falta en el {missing_core['construction_m2']} % y quedan {stats['pending_pairs']} pares de posible duplicación. "
                "Antes de evaluar una regresión por barrio, conviene resolver los pares dudosos y separar entrenamiento y evaluación por inmueble y fecha."
            ),
        ),
    ]
    heading = "Oferta de vivienda al norte de La Y, Quito"
    if c["sectors"]["study_area"] == "secondary":
        heading = "Estudio secundario de vivienda en Calderón"
        sections[1] = (
            "Delimitación geográfica",
            "Estudio independiente de la parroquia Calderón, con Carapungo y Llano Grande. La evidencia espacial se evalúa sobre el polígono municipal 170155.",
        )
    markdown(
        out / "scraping_report.md",
        "# "
        + heading
        + "\n\n"
        + "\n\n".join(
            f"## {i}. {name}\n\n" + body.replace("\\n", "\n") for i, (name, body) in enumerate(sections, 1)
        )
        + "\n",
    )
    files = [
        c["data_dir"] / p
        for p in (
            "raw/raw_listings.parquet",
            "normalized/normalized_listings.parquet",
            "final/unique_properties.parquet",
            "final/unique_properties.csv",
        )
    ]
    files.extend(sorted((c["root"] / "config").glob("*.*")))
    hashes = {}
    for path in files:
        with path.open("rb") as stream:
            key = (
                path.relative_to(c["root"])
                if path.is_relative_to(c["root"])
                else path.relative_to(c["data_dir"])
            )
            hashes[key.as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {
        "pipeline_version": VERSION,
        "study_area": c["sectors"]["study_area"],
        "capture_interval": interval,
        "runs": [r[0] for r in db.execute("SELECT run_id FROM search_runs ORDER BY started")],
        "remaining_urls": nu("SELECT count(*) FROM discovered_urls WHERE state='pending'"),
        "remaining_pages": nu("SELECT count(*) FROM pages WHERE state='pending'"),
        "quality": stats,
        "sha256": hashes,
    }
    markdown(out / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return stats


def chart(out, frame):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from numpy import geomspace

    fig, ((a, b), (area, beds)) = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    counts = frame.groupby("property_type").size()
    a.bar(counts.index, counts.values, color="#087567")
    a.set(title="Oferta por tipo", ylabel="Inmuebles")
    for ax, key, scale, title, unit in (
        (b, "price_usd", 1000, "Precio de oferta", "Miles de USD"),
        (area, "total_m2", 1, "Superficie total publicada", "m²"),
    ):
        values = pd.to_numeric(frame[key].dropna()) / scale
        values = values[values > 0]
        ax.set(
            title=f"{title} · n = {len(values)}", xlabel=f"{unit} (escala logarítmica)", ylabel="Inmuebles"
        )
        if len(values):
            lo, hi = values.min() * 0.95, values.max() * 1.05
            ax.hist(
                values, bins=geomspace(lo, hi, min(32, max(4, int(len(values) ** 0.5) + 1))), color="#225d84"
            )
            ax.set_xscale("log")
            ticks = [t for t in (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000) if lo <= t <= hi]
            if ticks:
                ax.set_xticks(ticks, labels=[f"{t:,}".replace(",", ".") for t in ticks])
    rooms = frame["bedrooms"].dropna().astype(int).value_counts().sort_index()
    beds.bar(rooms.index, rooms.values, color="#087567")
    beds.set(title=f"Dormitorios publicados · n = {rooms.sum()}", xlabel="Dormitorios", ylabel="Inmuebles")
    beds.xaxis.set_major_locator(MaxNLocator(integer=True))
    publish(out / "distributions.png", lambda p: fig.savefig(p, format="png", dpi=140))
    plt.close(fig)
