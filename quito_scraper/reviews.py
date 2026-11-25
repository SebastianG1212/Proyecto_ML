import csv
import json
from pathlib import Path

from .common import clean_text, dump, now

EDITABLE = {
    "price_raw",
    "price_currency",
    "property_type_raw",
    "operation_raw",
    "sector_raw",
    "city",
    "province",
    "construction_area_raw",
    "land_area_raw",
    "total_area_raw",
    "bedrooms",
    "bathrooms",
    "parking_spaces",
    "construction_year",
    "latitude",
    "longitude",
}


def import_reviews(db, path, pairs=False):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    count = 0
    with db:
        for row in data:
            status = row.get("review_status", "").strip()
            if status in ("", "pendiente"):
                continue
            note = clean_text(row.get("observations")) or ""
            if pairs:
                if status not in {"confirmada", "rechazada"}:
                    raise ValueError("Estado de par no válido")
                left, right = sorted((row["left_id"], row["right_id"]))
                if left == right:
                    raise ValueError("Identificadores de par iguales")
                previous = db.execute(
                    "SELECT decision,note FROM pair_reviews WHERE left_id=? AND right_id=?", (left, right)
                ).fetchone()
                if previous and tuple(previous) == (status, note):
                    continue
                db.execute(
                    "INSERT OR REPLACE INTO pair_reviews VALUES(?,?,?,?,?)",
                    (left, right, status, note, now()),
                )
            else:
                if status not in {"verificado", "corregido"}:
                    raise ValueError("Estado de ficha no válido")
                values = json.loads(row.get("corrected_fields") or "{}")
                if (
                    not isinstance(values, dict)
                    or not set(values) <= EDITABLE
                    or (status == "corregido" and not values)
                ):
                    raise ValueError("Corrección inválida")
                internal = row["internal_id"]
                basis = db.execute(
                    "SELECT content_hash FROM listing_snapshots WHERE internal_id=? AND listing_id=?",
                    (internal, row["listing_id"]),
                ).fetchone()
                if not basis:
                    raise ValueError("La captura no coincide con el anuncio")
                last = db.execute(
                    "SELECT status,fields,note FROM review_history WHERE internal_id=? ORDER BY id DESC LIMIT 1",
                    (internal,),
                ).fetchone()
                if last and tuple(last) == (status, dump(values), note):
                    continue
                for field, val in values.items():
                    if isinstance(val, (dict, list, bool)) or (
                        isinstance(val, str) and clean_text(val) != val
                    ):
                        raise ValueError("Valor de corrección no válido")
                    if field in {"latitude", "longitude"} and val is not None:
                        limit = 90 if field == "latitude" else 180
                        if not isinstance(val, (int, float)) or not -limit <= val <= limit:
                            raise ValueError("Coordenada de revisión inválida")
                    db.execute(
                        "INSERT OR REPLACE INTO corrections VALUES(?,?,?,?,?)",
                        (row["listing_id"], field, dump(val), note, now()),
                    )
                    db.execute(
                        "INSERT OR REPLACE INTO correction_basis VALUES(?,?,?)",
                        (row["listing_id"], field, basis[0]),
                    )
                db.execute(
                    "INSERT INTO review_history(listing_id,internal_id,status,fields,note,ts) VALUES(?,?,?,?,?,?)",
                    (row["listing_id"], internal, status, dump(values), note, now()),
                )
            count += 1
    return count
