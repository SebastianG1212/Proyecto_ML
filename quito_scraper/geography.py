import json
import math
from functools import lru_cache
from pathlib import Path

from shapely.geometry import Point, shape

from .common import fold, sectors_in, terms_in


@lru_cache(maxsize=8)
def boundaries(folder):
    folder = Path(folder)
    features = json.loads((folder / "urban_parishes.geojson").read_text("utf-8"))["features"]
    parishes = {f["properties"]["dpa_despar"]: shape(f["geometry"]) for f in features}
    line = shape(json.loads((folder / "la_y.geojson").read_text("utf-8"))["geometry"]).centroid.y
    return parishes, line


def pin(lat, lon):
    try:
        lat, lon = float(lat), float(lon)
    except (ValueError, TypeError):
        return None
    if math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180 and (lat or lon):
        return Point(lon, lat)
    return None


def northern_claim(text, geo):
    shapes, line = boundaries(geo["_folder"])
    entire = {fold(p) for p, g in shapes.items() if g.bounds[1] > line + geo["border_m"] / 110574}
    return any(fold(name) in entire for name in sectors_in(text, geo))


@lru_cache(maxsize=4)
def secondary_polygon(folder):
    features = json.loads((Path(folder) / "secondary_parish.geojson").read_text("utf-8"))["features"]
    return shape(features[0]["geometry"])


def secondary_location(raw, geo):
    point = pin(raw.get("latitude"), raw.get("longitude"))
    area = secondary_polygon(geo["_folder"])
    text = " | ".join(str(raw[k]) for k in ("city", "sector_raw", "address_hint") if raw.get(k))
    names = terms_in(text, geo["secondary"])
    status = "review"
    if terms_in(text, geo["excluded"]) or (point and not area.covers(point)):
        status = "outside"
    elif point and area.boundary.distance(point) > geo["border_m"] / 110574:
        status = "inside"
    name = next((s for s in names if fold(s) != "calderon"), names[0] if names else "Calderón")
    return {
        "location_status": status,
        "sector_normalized": name if status == "inside" else "unknown",
        "parish": "Calderón" if status == "inside" else None,
        "location_confidence": "media" if status == "inside" else "baja",
        "location_precision": "pin_del_portal" if point else "unknown",
        "location_evidence": "Estudio secundario; polígono de Calderón | " + text,
    }


def locate(raw, geo):
    if geo["study_area"] == "secondary":
        return secondary_location(raw, geo)
    parishes, line = boundaries(geo["_folder"])
    buffer = geo["border_m"] / 110574
    city = raw.get("city") or ""
    sector = raw.get("sector_raw") or ""
    address = raw.get("address_hint") or ""
    title = raw.get("title") or ""
    evidence = " | ".join(filter(None, [city, sector, address]))
    blocked = geo["excluded"] + geo["secondary"]
    outside = terms_in(evidence, blocked)
    names = sectors_in(sector, geo) or sectors_in(address, geo)
    point = pin(raw.get("latitude"), raw.get("longitude"))

    def result(status, reason, parish=None, certainty="baja", precision="unknown"):
        name = names[0] if len(names) == 1 else parish or "unknown"
        return {
            "location_status": status,
            "sector_normalized": name,
            "parish": parish,
            "location_confidence": certainty,
            "location_precision": precision,
            "location_evidence": f"{reason} | {evidence}".strip(" |"),
        }

    if outside:
        return result("outside", "Zona excluida: " + ", ".join(outside))
    if point:
        parish = next((p for p, g in parishes.items() if g.covers(point)), None)
        if not parish:
            if fold(city) == "quito" and northern_claim(sector or address, geo):
                return result(
                    "review", "La parroquia textual está al norte pero el pin cae fuera del Quito urbano"
                )
            return result("outside", "Pin fuera de las 32 parroquias urbanas")
        parish_display = next((x for x in geo["included"] if fold(x) == fold(parish)), parish.title())
        if point.y < line - buffer:
            if fold(city) == "quito" and northern_claim(sector or address, geo):
                return result(
                    "review",
                    "La parroquia textual está al norte pero el pin cae al sur de La Y",
                    parish_display,
                )
            return result("outside", "Pin al sur de La Y", parish_display)
        if point.y <= line + buffer or parishes[parish].boundary.distance(point) < buffer:
            return result("review", "Pin en franja de incertidumbre de La Y o de parroquia", parish_display)
        if city and fold(city) not in {"quito", "distrito metropolitano de quito", fold(parish)}:
            return result("review", "Ciudad publicada distinta de Quito; comprobar pin", parish_display)
        if terms_in(title, blocked) or len(names) > 1:
            return result("review", "Conflicto entre texto y pin", parish_display)
        landmarks = terms_in(f"{title} | {sector} | {address}", geo.get("southern_landmarks", []))
        if landmarks:
            return result(
                "review",
                "Pin norte y referencia a un hito al sur de La Y: " + ", ".join(landmarks),
                parish_display,
            )
        ambiguous = terms_in(title, geo.get("ambiguous_sector_names", []))
        if ambiguous and not names:
            return result(
                "review",
                "Topónimo sin otra referencia barrial que corrobore el pin: " + ", ".join(ambiguous),
                parish_display,
            )
        stated_parish = next((p for p in parishes if names and fold(p) == fold(names[0])), None)
        if stated_parish and stated_parish != parish:
            return result("review", "Parroquia textual y pin incompatibles", parish_display)
        if raw.get("shared_pin"):
            count = raw.get("pin_listing_count", 0)
            if stated_parish == parish and parishes[parish].bounds[1] > line + buffer:
                return result(
                    "inside",
                    f"Pin repetido en {count} anuncios; parroquia textual enteramente al norte",
                    parish_display,
                    "media",
                    "parroquia",
                )
            return result(
                "review",
                f"Pin repetido en {count} anuncios sin respaldo parroquial suficiente",
                parish_display,
                "baja",
                "pin_compartido",
            )
        return result(
            "inside",
            "Pin publicado dentro del polígono y al norte de La Y",
            parish_display,
            "media",
            "pin_del_portal",
        )
    if terms_in(title, blocked):
        return result("review", "Título con referencia a zona excluida")
    if len(names) == 1 and fold(city) == "quito":
        parish = next((p for p in parishes if fold(p) == fold(names[0])), None)
        if parish and parishes[parish].bounds[1] > line + buffer:
            return result(
                "inside", "Parroquia publicada íntegramente al norte de La Y", names[0], "media", "parroquia"
            )
    return result("review", "Ubicación insuficiente para resolver el límite")
