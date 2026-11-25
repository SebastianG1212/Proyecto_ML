"""Aplicar las mismas reglas de minimización también a capturas de versiones anteriores."""

import json

from .common import CONTACT, SIGNATURE, clean_text, dump, uid

TEXT_FIELDS = ("title", "description", "sector_raw", "address_hint", "city")


def redact_payload(raw):
    for field in TEXT_FIELDS:
        value = raw.get(field)
        if isinstance(value, str) and (SIGNATURE.search(value) or CONTACT.search(value)):
            raw[field] = clean_text(value)
    if "type_basis" in raw:
        raw["type_basis"] = [
            clean_text(v) if isinstance(v, str) and (SIGNATURE.search(v) or CONTACT.search(v)) else v
            for v in raw["type_basis"]
        ]
    return raw


def redact_snapshots(db):
    changed = 0
    with db:
        for row in db.execute(
            "SELECT internal_id,listing_id,content_hash,payload FROM listing_snapshots"
        ).fetchall():
            raw = redact_payload(json.loads(row["payload"]))
            serialized = dump(raw)
            if serialized == row["payload"]:
                continue
            digest = uid(raw)
            db.execute(
                "UPDATE listing_snapshots SET payload=?,content_hash=? WHERE internal_id=?",
                (serialized, digest, row["internal_id"]),
            )
            db.execute(
                "UPDATE correction_basis SET content_hash=? WHERE listing_id=? AND content_hash=?",
                (digest, row["listing_id"], row["content_hash"]),
            )
            changed += 1
        for row in db.execute("SELECT rowid,card FROM discoveries").fetchall():
            card = json.loads(row["card"])
            title = card.get("title")
            if title and (SIGNATURE.search(title) or CONTACT.search(title)):
                card["title"] = clean_text(title)
                db.execute("UPDATE discoveries SET card=? WHERE rowid=?", (dump(card), row["rowid"]))
    return changed
