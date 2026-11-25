import csv
import hashlib
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq

from .schema import ARROW, FIELDS, FINAL_ONLY
from .storage import rows


def publish(path, writer):
    """Reemplazo atómico y conservación de la versión anterior según su hash."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".", suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        writer(tmp)
        if path.exists():
            with path.open("rb") as f:
                old = hashlib.file_digest(f, "sha256").hexdigest()
            with tmp.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() == old:
                    return
            backup = path.parent / "history" / (old[:16] + "_" + path.name)
            backup.parent.mkdir(exist_ok=True)
            if not backup.exists():
                shutil.copy2(path, backup)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def csvfile(path, data, keys):
    def write(tmp):
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            out = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            out.writeheader()
            for row in data:
                # Evita que textos externos se interpreten como fórmulas al abrir en Excel.
                out.writerow(
                    {
                        k: (
                            "'" + v
                            if isinstance(v, str) and v.lstrip().startswith(("=", "+", "@", "-"))
                            else v
                        )
                        for k, v in row.items()
                    }
                )

    publish(path, write)


def markdown(path, text):
    publish(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))


def payloads(db, table):
    return [json.loads(r["payload"]) for r in rows(db, "SELECT payload FROM " + table + " ORDER BY 1")]


def datasets(db, c, stage="final"):
    raw = rows(
        db,
        """SELECT s.*,l.source,l.source_listing_id,l.canonical_url FROM listing_snapshots s
                      JOIN listings l USING(listing_id) ORDER BY scraped_at_utc""",
    )
    normal = payloads(db, "normalized")
    final = payloads(db, "unique_properties")
    d = c["data_dir"]
    raw_names = [
        "internal_id",
        "listing_id",
        "source",
        "source_listing_id",
        "url",
        "canonical_url",
        "run_id",
        "search_query_id",
        "scraped_at_utc",
        "scraped_at_local",
        "extractor_version",
        "content_hash",
        "payload",
    ]
    for dest, records, schema in [
        (d / "raw/raw_listings.parquet", raw, pa.schema([(k, pa.string()) for k in raw_names])),
        (
            d / "normalized/normalized_listings.parquet",
            normal,
            pa.schema([f for f in ARROW if f.name not in FINAL_ONLY]),
        ),
        (d / "final/unique_properties.parquet", final, ARROW),
    ]:
        if stage == "final" or dest.parent.name != "final":
            publish(
                dest,
                lambda tmp, records=records, schema=schema: pq.write_table(
                    pa.Table.from_pylist(records, schema=schema), tmp, compression="zstd"
                ),
            )
    if stage == "final":
        csvfile(d / "final/unique_properties.csv", final, list(FIELDS))
    return normal, final


def dictionary(c, records):
    output = []
    enums = {
        "property_type": "casa, departamento, otro, unknown",
        "operation": "venta, arriendo, mixta, unknown",
        "location_status": "inside, outside, review",
        "location_confidence": "media, baja",
        "location_precision": "pin_del_portal, pin_compartido, parroquia, unknown",
        "price_currency": "USD en el conjunto final",
        "property_condition": "nueva, a estrenar, en construcción",
        "price_qualifier": "total, negociable, desde, desde_o_anticipo, por_m2, alicuota, mensual, anticipo, arriendo, anterior, ambiguo, moneda_desconocida, varias_ofertas, otra_moneda",
        "inclusion_status": "included, excluded, needs_review",
        "extraction_status": "completa, parcial, retirada",
        "classification_confidence": "media, baja",
    }
    for k, (typ, unit, definition) in FIELDS.items():
        example = next((r[k] for r in records if r.get(k) is not None), None)
        observed = example is not None
        if not observed:
            example = {
                "duplicate_group_id": "<clave hexadecimal del grupo>",
                "exclusion_reason": "ubicación fuera del área",
                "construction_area_raw": "73 m² de construcción",
                "land_area_raw": "120 m² de terreno",
                "age_raw": "10 años de antigüedad",
                "property_condition": "a estrenar",
                "price_currency": "USD",
                "published_at": "2026-01-15T12:00:00Z",
                "updated_at": "2026-01-20T12:00:00Z",
                "construction_year": 2010,
            }.get(k, {"int": 2, "float": 12.5, "bool": True, "str": "texto de ejemplo"}[typ])
        native = k.endswith("_raw") or k in {
            "title",
            "description",
            "source_listing_id",
            "published_at",
            "updated_at",
            "latitude",
            "longitude",
            "city",
            "province",
        }
        provenance = "Ficha pública del portal" if native else "Ficha y reglas del pipeline"
        if k in FINAL_ONLY:
            provenance = "Consolidación de anuncios elegibles"
        transform = (
            definition
            if not native
            else "Selección de la ficha, saneamiento de contacto y conversión al tipo declarado"
        )
        valid = enums.get(
            k, {"int": "Entero", "float": "Número finito", "bool": "true, false", "str": "Texto Unicode"}[typ]
        )
        possible = (
            "Pin aproximado o centroide del anunciante"
            if k in {"latitude", "longitude", "parish", "sector_normalized"}
            else "Superficies genéricas y distintos criterios de medición"
            if "area" in k or k.endswith("_m2")
            else "Moneda, vigencia o alcance del importe"
            if "price" in k
            else "Depende de la evidencia disponible en la ficha"
        )
        if k in FINAL_ONLY or k.endswith("_id") or k in ("url", "canonical_url", "content_hash"):
            possible = "Una republicación puede cambiar de ID o URL. La identidad física requiere evidencia adicional."
        elif k in ("age_raw", "age_years", "construction_year", "property_condition"):
            possible = "La antigüedad publicada puede referirse a remodelación, entrega o año calendario."
        elif "bathroom" in k:
            possible = (
                "El conteo publicado puede incluir baños sociales. Una fracción se conserva según la fuente."
            )
        elif k in ("bedrooms", "floors", "parking_spaces"):
            possible = "El texto puede describir un ambiente, una plaza de visitas o una planta del edificio."
        elif typ == "bool":
            possible = (
                "Una mención puede corresponder a un espacio comunal. Una amenidad omitida es desconocida."
            )
        elif k.endswith("_at") or k.startswith("scraped_at"):
            possible = "La hora de publicación proviene del portal y puede diferir del instante de captura."
        null_meaning = {
            "duplicate_group_id": "Anuncio sin otro miembro confirmado",
            "exclusion_reason": "Sin exclusión en esta etapa",
            "land_m2": "Terreno no declarado o sin interpretación inequívoca",
            "construction_m2": "Superficie construida no identificada explícitamente",
        }.get(k, "Desconocido, no publicado o no aplicable")
        output.append(
            {
                "name": k,
                "definition": definition,
                "type": typ,
                "unit": unit,
                "source": provenance,
                "transformation": transform,
                "valid_values": valid,
                "null_meaning": null_meaning,
                "possible_inconsistency": possible,
                "example_kind": "observado" if observed else "ilustrativo",
                "example": str(example)[:95],
            }
        )
    csvfile(c["report_dir"] / "data_dictionary.csv", output, list(output[0]))
    lines = [
        "# Diccionario del dataset",
        "",
        "El CSV del diccionario incluye procedencia, regla, dominio y ejemplos observados. Los campos del grupo aparecen en la exportación final. Los indicadores de amenidades admiten un tercer estado desconocido.",
        "",
    ]
    lines += [
        f"- **{r['name']}** ({r['type']}{', ' + r['unit'] if r['unit'] else ''}). {r['definition']}."
        for r in output
    ]
    lines += [
        "",
        "RAW conserva todas las capturas en una tabla de metadatos y una columna payload con JSON de los valores de ficha saneados. El valor cero publicado es distinto de un nulo.",
    ]
    target = (
        c["root"] / "docs/data_dictionary.md"
        if c["sectors"]["study_area"] == "main"
        else c["report_dir"] / "data_dictionary.md"
    )
    markdown(target, "\n".join(lines) + "\n")


SAMPLE_KEYS = [
    "listing_id",
    "internal_id",
    "url",
    "source",
    "price_usd",
    "construction_m2",
    "total_m2",
    "bedrooms",
    "bathrooms",
    "property_type",
    "sector_normalized",
    "inclusion_status",
    "review_status",
    "corrected_fields",
    "observations",
]


def review_sample(db, c, records):
    cfg = c["scraping"]
    # Estratos por anuncio, incluyendo casos fuera del conjunto final para auditar falsos rechazos.
    rng = random.Random(cfg["review_seed"])
    groups = defaultdict(list)
    for r in sorted(records, key=lambda x: x["listing_id"]):
        groups[(r["source"], r["property_type"], r["sector_normalized"])].append(r)
    for group in groups.values():
        rng.shuffle(group)
    keys = sorted(groups)
    rng.shuffle(keys)
    out = []
    reviews = {r["internal_id"]: r for r in rows(db, "SELECT * FROM review_history ORDER BY id")}
    while keys and len(out) < cfg["review_sample"]:
        for key in keys[:]:
            r = groups[key].pop()
            rev = reviews.get(r["internal_id"], {})
            out.append(
                {
                    **r,
                    "review_status": rev.get("status", "pendiente"),
                    "corrected_fields": rev.get("fields", "{}"),
                    "observations": rev.get("note", ""),
                }
            )
            if not groups[key]:
                keys.remove(key)
            if len(out) >= cfg["review_sample"]:
                break
    csvfile(c["report_dir"] / "manual_review_sample.csv", out, SAMPLE_KEYS)
    return {r["internal_id"] for r in out}
