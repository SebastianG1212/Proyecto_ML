"""Consolida observaciones y prepara las particiones sin reajustar el esquema publicado."""

import json

import pandas as pd
from shapely import Point

from .common import fold, uid
from .growth_fields import EXTRA_OBSERVED, FIELD_ORIGINS
from .growth_links import assign_new_splits, preferred_record
from .training_import import METRES_PER_DEGREE, SOUTH_M
from .training_split import SPLITS, transform_features

MARKED_FIELDS = tuple(k + "_source" for k in FIELD_ORIGINS)
APPENDED = (
    "canonical_url",
    "source",
    "capture_date",
    "capture_at",
    "snapshot_id",
    "price_currency",
    "price_changed",
    *EXTRA_OBSERVED,
    *MARKED_FIELDS,
    "quality_flags",
)


def archived_rows(master, price_rows):
    result = {}
    for row in master.to_dict("records"):
        selected = price_rows[row["property_id"]]
        row.update(
            canonical_url=selected["url"],
            source=row["price_source"],
            capture_date=row["price_date"],
            capture_at=None,
            snapshot_id=None,
            price_currency="USD",
            price_changed=False,
            quality_flags="[]",
        )
        result[row["property_id"]] = row
    return result


def with_observations(old, members):
    row = dict(old)
    reference = preferred_record(members)
    for key in (
        *FIELD_ORIGINS,
        "usable_area_m2",
        "patio_area_m2",
        "terrace_area_m2",
        "parking_area_m2",
        "storage_area_m2",
    ):
        vals = {r[key] for r in members if r.get(key) is not None}
        if row.get(key) is None and len(vals) == 1:
            row[key] = next(iter(vals))
        source_key = key + "_source"
        if row.get(key) is not None and row.get(source_key) is None:
            sources = {r[source_key] for r in members if r.get(source_key) and r.get(key) == row[key]}
            if sources:
                row[source_key] = "structured" if "structured" in sources else "text_parsed"
    if row.get("construction_m2") and row.get("total_m2") and row["construction_m2"] > row["total_m2"] * 1.05:
        # Devuelve a nulo el atributo añadido que contradice el metraje representativo.
        for key in ("construction_m2", "total_m2"):
            if old.get(key) is None:
                row[key] = None
                row[key + "_source"] = None
    pins = [r for r in members if r["pin_ok"]]
    aligned = [
        r
        for r in pins
        if r["geo_band"] == row["geo_band"] and (row["parish"] == r["parish"] or row["parish"] is None)
    ]
    if row.get("latitude") is None and aligned:
        p = max(aligned, key=lambda r: (r["capture_at"], r["key"]))
        for key in ("latitude", "longitude", "distance_south_m", "geo_basis", "parish", "sector"):
            row[key] = p[key]
    # Solo recapturas válidas de la misma residencia podrían cambiar su precio.
    newest = max(members, key=lambda r: (r["capture_at"], r["key"]))
    if newest["capture_date"] > row["capture_date"] or (
        newest["observed"] and newest["capture_at"] > (row.get("capture_at") or row["capture_date"])
    ):
        row.update(
            price_changed=row["price_changed"] or row["price_usd"] != newest["price_usd"],
            price_usd=newest["price_usd"],
            price_date=newest["capture_date"],
            source=newest["source"],
            price_source=newest["source"],
            canonical_url=newest["url"],
            capture_date=newest["capture_date"],
            capture_at=newest["capture_at"],
            snapshot_id=newest["snapshot_id"],
        )
    flags = set(json.loads(row["quality_flags"])) | reference["quality_flags"]
    row["quality_flags"] = json.dumps(sorted(flags), ensure_ascii=False)
    row["sources"] = "|".join(sorted(set(row["sources"].split("|")) | {r["source"] for r in members}))
    return row


def new_property(key, members, columns):
    r = preferred_record(members)
    row = {k: r.get(k) for k in columns if k not in {"property_id", "split", "split_group", "matrix_row"}}
    flags = set().union(*(m["quality_flags"] for m in members))
    row.update(
        property_id=uid("vivienda_ampliada", key),
        sources="|".join(sorted({m["source"] for m in members})),
        price_source=r["source"],
        member_count=len(members),
        canonical_url=r["url"],
        source=r["source"],
        capture_date=r["capture_date"],
        capture_at=r["capture_at"],
        snapshot_id=r["snapshot_id"],
        price_currency="USD",
        price_changed=False,
        quality_flags=json.dumps(sorted(flags), ensure_ascii=False),
    )
    if not r["pin_ok"]:
        row.update(latitude=None, longitude=None, distance_south_m=None)
    return with_observations(row, members)


def vector_partitions(master, spec):
    hashes = pd.util.hash_pandas_object(transform_features(master, spec), index=False)
    return pd.DataFrame({"hash": hashes, "split": master["split"], "pid": master["property_id"]})


def protect_prior_splits(frame, prior, spec, columns):
    signatures = vector_partitions(pd.DataFrame(frame.values()), spec)
    conflicts = signatures.groupby("hash")["split"].nunique()
    unsafe = set(signatures.loc[signatures["hash"].isin(conflicts[conflicts > 1].index), "pid"])
    for key in unsafe:
        row = frame[key]
        for field in columns:
            if field not in ("price_usd", "price_source", "price_date"):
                row[field] = prior[key].get(field)
        for field in MARKED_FIELDS:
            row[field] = prior[key].get(field)
        row["quality_flags"] = json.dumps(
            sorted(set(json.loads(row["quality_flags"])) | {"enriquecimiento_en_reserva_por_particion"})
        )
    if vector_partitions(pd.DataFrame(frame.values()), spec).groupby("hash")["split"].nunique().max() > 1:
        raise ValueError("El enriquecimiento produjo solapamiento de predictores históricos.")
    return unsafe


def price_flags(master):
    basis = master["construction_m2"].fillna(master["total_m2"])
    unit = master["price_usd"].div(basis)
    stratum = master["parish"].fillna(master["sector"])
    for label, values in (("precio", master["price_usd"]), ("precio_por_m2", unit)):

        def stats(g):
            median = g.median()
            mad = (g - median).abs().median()
            return median, mad

        lookup = {}
        for key, group in values.groupby([master["property_type"], stratum]):
            if group.notna().sum() >= 10:
                lookup[key] = stats(group)
        fallback = {key: stats(group) for key, group in values.groupby(master["property_type"])}
        for ix, value in values.items():
            if pd.isna(value):
                continue
            key = (master.at[ix, "property_type"], stratum[ix])
            middle, mad = lookup.get(key, fallback[key[0]])
            spread = max(float(mad) * 1.4826, float(middle) * 0.10)
            if abs(value - middle) > 6 * spread:
                flags = set(json.loads(master.at[ix, "quality_flags"])) | {f"{label}_atipico_MAD"}
                master.at[ix, "quality_flags"] = json.dumps(sorted(flags), ensure_ascii=False)


def assemble(base, price_rows, updates, clusters, possible, spec, reserved, territory):
    columns = tuple(base.columns)
    original = archived_rows(base, price_rows)
    anchored = {
        pid: with_observations(row, updates[pid]) if pid in updates else row.copy()
        for pid, row in original.items()
    }
    held = protect_prior_splits(anchored, original, spec, columns)
    proposed = {key: new_property(key, members, columns) for key, members in clusters.items()}
    assigned = (
        assign_new_splits(pd.DataFrame(anchored.values()), proposed, clusters, possible, spec, reserved)
        if proposed
        else {}
    )
    frame = pd.DataFrame([*anchored.values(), *assigned.values()], columns=[*columns, *APPENDED])
    frame = frame.sort_values(["split", "matrix_row", "property_id"], na_position="last").reset_index(
        drop=True
    )
    frame["matrix_row"] = (frame.groupby("split").cumcount() + 1).astype("Int64")
    for k in (
        "member_count",
        "bedrooms",
        "full_bathrooms",
        "half_bathrooms",
        "parking_spaces",
        "age_years",
        "floors",
        "construction_year",
        "unit_floor",
    ):
        frame[k] = frame[k].astype("Int64")
    for k in (*[x for x in base if str(base[x].dtype) == "boolean"], "price_changed", "view", "is_preventa"):
        frame[k] = frame[k].astype("boolean")
    price_flags(frame)
    verify_master(frame, base, spec, territory)
    matched = {}
    for pid, members in updates.items():
        for r in members:
            matched[r["key"]] = (
                pid,
                "enlace_base",
                "atributo_en_reserva_por_particion" if pid in held else "evidencia_de_la_misma_vivienda",
            )
    for key, row in assigned.items():
        leader = preferred_record(clusters[key])["key"]
        for r in clusters[key]:
            matched[r["key"]] = (
                row["property_id"],
                "nueva" if r["key"] == leader else "duplicada",
                "vivienda_independiente" if r["key"] == leader else "fusiones_confirmadas_del_corte",
            )
    return frame, matched


def verify_master(master, base, spec, territory):
    for field in ("property_id", "canonical_url"):
        if master[field].duplicated().any() or master[field].isna().any():
            raise ValueError(f"Identidad faltante o repetida en {field}")
    old = master.set_index("property_id").loc[base["property_id"], "split"].tolist()
    if old != base["split"].tolist():
        raise ValueError("Se modificó una partición publicada")
    if (
        master["price_usd"].isna().any()
        or master["price_usd"].le(0).any()
        or not master["price_currency"].eq("USD").all()
    ):
        raise ValueError("Precio publicado inválido")
    if master["capture_date"].isna().any() or master["source"].isna().any():
        raise ValueError("Evidencia de captura incompleta")
    if master.groupby("split_group")["split"].nunique().max() > 1:
        raise ValueError("Un grupo cruza particiones")
    if vector_partitions(master, spec).groupby("hash")["split"].nunique().max() > 1:
        raise ValueError("Un vector idéntico cruza particiones")
    if set(master["split"]) != set(SPLITS):
        raise ValueError("Faltan particiones")
    old_ids = set(base["property_id"])
    for row in master.itertuples():
        if pd.isna(row.latitude):
            if pd.notna(row.longitude) or row.geo_band != "norte":
                raise ValueError("Ubicación incompleta o franja sin coordenadas")
            if row.property_id not in old_ids:
                parish = territory.by_name.get(fold(row.parish))
                if row.geo_basis != "parroquia" or parish is None or parish.bounds[1] <= territory.cut:
                    raise ValueError("Vivienda nueva sin pin ni respaldo de parroquia al norte")
            continue
        distance = (territory.cut - row.latitude) * METRES_PER_DEGREE
        if (
            not territory.urban.covers(Point(row.longitude, row.latitude))
            or distance > SOUTH_M
            or ((distance > 0) != (row.geo_band == "franja_sur"))
        ):
            raise ValueError("Vivienda fuera del área o franja contradictoria")
