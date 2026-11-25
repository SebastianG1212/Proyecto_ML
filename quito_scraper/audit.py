"""Segunda lectura independiente para la muestra estratificada ya materializada."""

import csv
import json
import re
from collections import Counter
from uuid import uuid4

import requests
from filelock import FileLock

from .adapters import soup
from .common import dump, fold, now
from .crawl import Client, SourceStop
from .exports import csvfile
from .parsers import area_value, number, price

FIELDS = ["price_usd", "total_m2", "bedrooms", "bathrooms", "parking_spaces"]
KEYS = [
    "listing_id",
    "internal_id",
    "source",
    "url",
    "observed_at_utc",
    "variable",
    "saved",
    "observed",
    "evidence",
    "result",
    "method",
]


def visible_geo(doc):
    main = doc.select_one("main")
    if not main or not main.h1:
        raise ValueError("Sin encabezado visible de ficha")
    vals = {}
    for field, label in [
        ("price_usd", "Precio"),
        ("bedrooms", "Habitaciones"),
        ("bathrooms", "Baños"),
        ("parking_spaces", "Parqueos"),
        ("total_m2", "Superficie"),
    ]:
        tag = main.find(string=lambda t, label=label: t and t.strip() == label)
        if tag is None:
            continue
        card = tag.parent.parent
        tokens = [s for s in card.stripped_strings if s != label]
        if not tokens:
            continue
        evidence = " ".join(tokens)
        if field == "price_usd":
            m = re.search(r"\$\s*[\d., ]+", evidence)
            val = price(m[0], "USD")[0] if m else None
        elif field == "total_m2":
            val = area_value(evidence)
        else:
            val = number(evidence)
        if val is not None:
            vals[field] = (val, label + " " + evidence[:65])
    return vals


def schema_virtux(doc):
    for s in doc.select('script[type="application/ld+json"]'):
        try:
            j = json.loads(s.string or "")
        except ValueError:
            continue
        if not isinstance(j, dict) or j.get("@type") != "RealEstateListing":
            continue
        fields = {
            "price_usd": ("offers.price", (j.get("offers") or {}).get("price")),
            "total_m2": ("floorSize.value", (j.get("floorSize") or {}).get("value")),
            "bedrooms": ("numberOfBedrooms", j.get("numberOfBedrooms")),
            "bathrooms": ("numberOfBathroomsTotal", j.get("numberOfBathroomsTotal")),
        }
        return {k: (number(v), f"{label} = {v}") for k, (label, v) in fields.items() if number(v) is not None}
    raise ValueError("Sin ficha JSON-LD independiente")


def visible_ac(doc):
    fields = {}
    for part in doc.select(".wdk-field-value.NUMBER"):
        evidence = part.get_text(" ", strip=True)
        if "$" in evidence:
            val = price(evidence, "USD")[0]
            if val is not None:
                fields["price_usd"] = (val, evidence)
        else:
            val = area_value(evidence)
            previous = part.find_previous(
                string=lambda s: (
                    s
                    and fold(s).strip(": ")
                    in {"area total", "area habitable", "area de terreno", "area de construccion"}
                )
            )
            if val is not None and previous and fold(previous).strip(": ") == "area total":
                fields["total_m2"] = (val, "Área total " + evidence)
    return fields


def run_audit(c, db, limit):
    sample = c["report_dir"] / "manual_review_sample.csv"
    if not sample.is_file():
        raise ValueError("Ejecuta build para crear la muestra")
    with sample.open(encoding="utf-8-sig", newline="") as f:
        selected = list(csv.DictReader(f))[:limit]
    result = []
    for source in sorted({r["source"] for r in selected}):
        with FileLock(str(c["data_dir"] / (source + ".lock")), timeout=0):
            pause = db.execute(
                "SELECT reason FROM pauses WHERE source=? AND until_utc>?", (source, now())
            ).fetchone()
            if pause:
                raise SourceStop(pause[0])
            run = uuid4().hex
            with db:
                db.execute(
                    "INSERT INTO search_runs VALUES(?,?,?,?,?,?,?)",
                    (run, source, "audit", now(), None, "running", dump({"limit": limit})),
                )
            client = Client(c, source, run)
            state = "completed"
            try:
                client.prepare()
                for ref in [r for r in selected if r["source"] == source]:
                    r = db.execute(
                        "SELECT payload FROM normalized WHERE listing_id=?", (ref["listing_id"],)
                    ).fetchone()
                    if not r:
                        continue
                    saved = json.loads(r[0])
                    method = {
                        "geo": "rótulos HTML visibles",
                        "ac": "resumen visible de precio y área",
                        "virtux": "JSON-LD independiente de la tabla HTML",
                    }[source]
                    base = {k: ref[k] for k in ("internal_id", "listing_id", "source", "url")}
                    base.update(observed_at_utc=now(), method=method)
                    try:
                        response = client.fetch(ref["url"], "audit")
                        doc = soup(response.content)
                        values = {"geo": visible_geo, "virtux": schema_virtux, "ac": visible_ac}[source](doc)
                    except (ValueError, requests.RequestException) as exc:
                        result.append({**base, "result": "lectura_fallida", "evidence": str(exc)[:260]})
                        with db:
                            db.execute(
                                "INSERT INTO extraction_errors VALUES(?,?,?,?,?)",
                                (run, now(), ref["url"], "audit", str(exc)[:500]),
                            )
                        state = "with_errors"
                        continue
                    for k in FIELDS:
                        val, evidence = values.get(k, (None, None))
                        old = saved.get(k)
                        if val is None:
                            outcome = "sin_contraste" if old is not None else "ambos_ausentes"
                        elif old is None:
                            outcome = "solo_segunda_lectura"
                        else:
                            outcome = "coincide" if abs(old - val) < 0.011 else "difiere"
                        result.append(
                            dict(
                                **base, variable=k, saved=old, observed=val, evidence=evidence, result=outcome
                            )
                        )
            except BaseException:
                state = "stopped"
                raise
            finally:
                client.close()
                with db:
                    db.execute(
                        "UPDATE search_runs SET status=?,finished=? WHERE run_id=?", (state, now(), run)
                    )
                csvfile(c["report_dir"] / "field_audit.csv", result, KEYS)
    return {
        "fichas": len({r["listing_id"] for r in result}),
        "comparaciones": dict(Counter(r["result"] for r in result)),
    }
