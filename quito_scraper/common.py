import hashlib
import json
import os
import re
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import unquote_plus, urljoin, urlsplit, urlunsplit
from zoneinfo import ZoneInfo

import yaml

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ZoneInfo("America/Guayaquil")


def now():
    return datetime.now(UTC).isoformat(timespec="microseconds")


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def uid(*parts):
    return hashlib.sha256(dump(parts).encode()).hexdigest()[:32]


def fold(value):
    text = unicodedata.normalize("NFKD", str(value or "").casefold())
    return " ".join("".join(c for c in text if not unicodedata.combining(c)).split())


def canonical(url, base=None):
    u = urlsplit(urljoin(base or "", url))
    if u.scheme not in {"http", "https"} or not u.hostname or u.username or u.password:
        raise ValueError("URL pública no válida")
    if base and u.netloc.lower() != urlsplit(base).netloc.lower():
        raise ValueError("Enlace fuera del portal")
    # Preserva orden, repeticiones y codificación de parámetros de identidad.
    query = "&".join(
        x
        for x in u.query.split("&")
        if not re.match(r"^(utm_\w*|fbclid|gclid)$", unquote_plus(x.partition("=")[0]), re.IGNORECASE)
    )
    return urlunsplit((u.scheme.lower(), u.netloc.lower(), u.path or "/", query, ""))


CONTACT = re.compile(
    r"whats?app|cont[aá]ct|informes|informaci[oó]n al|mayor informaci[oó]n|informaci[oó]n y visitas|"
    r"ver\s*datos|gerente comercial|(?:informaci[oó]n|citas(?: privadas)?|visitas)\s*[:=]|"
    r"ll[aá]m|tel[eé]fono|celular|agend|asesor[a]?\s|corredor[a]?\s|propietari[oa]\s*:|@|https?://|www\.|"
    r"(?<!\d)(?:\+?593|0[29])(?:[ \t().-]*\d){7,10}\b|(?<!\d)\d{9,13}(?!\d)",
    re.IGNORECASE,
)
SIGNATURE = re.compile(
    r"\b(?:c\.?b\.?r\.?|agente inmobiliari[oa]|asesor[a]? inmobiliari[oa]|corredor[a]? inmobiliari[oa]|br[oó]ker|"
    r"nombre del (?:vendedor|propietario)|(?:m[aá]s informaci[oó]n|informaci[oó]n y (?:ventas|visitas)|agente|asesor[a]?|vendedor[a]?|propietari[oa])(?=\s*[:=]))"
    r"(?!\w)[ \t.:=–-]*(?:\r?\n[ \t]*)?[^\r\n|]*",
    re.IGNORECASE,
)


def clean_text(value):
    if not isinstance(value, str):
        return None
    # Descarta la cláusula completa para evitar guardar el nombre junto al contacto.
    parts = re.split(r"[\n\r|]+|(?<=[.!?])\s+", SIGNATURE.sub("", value))
    return "\n".join(" ".join(p.split()) for p in parts if p.strip() and not CONTACT.search(p)) or None


def config(root=None):
    root = Path(root or os.environ.get("QUITO_ROOT", ROOT)).resolve()
    c = {"root": root}
    for name in ("scraping", "sectors", "sources", "validation"):
        c[name] = yaml.safe_load((root / "config" / f"{name}.yaml").read_text("utf-8"))
    cfg = c["scraping"]
    area = os.environ.get("QUITO_AREA", c["sectors"]["study_area"])
    if area not in {"main", "secondary"}:
        raise ValueError("QUITO_AREA debe ser main o secondary")
    c["sectors"]["study_area"] = area
    for key in ("data_dir", "report_dir", "log_dir"):
        c[key] = root / cfg[key]
        if area == "secondary":
            c[key] = c[key] / "secondary"
        c[key].mkdir(parents=True, exist_ok=True)
    if cfg["renderer"] != "static" or cfg["concurrency"] < 1 or cfg["request_interval"] <= 0:
        raise ValueError("Revisa renderer, concurrencia e intervalo")
    if cfg.get("robots_policy", "enforce") not in {"enforce", "ignore"}:
        raise ValueError("robots_policy debe ser enforce o ignore")
    c["db"] = c["data_dir"] / "quito.sqlite3"
    c["sectors"]["_folder"] = str(root / "config")
    return c


def terms_in(text, terms):
    value = fold(text).replace("-", " ")
    return [s for s in terms if re.search(r"(?<!\w)" + re.escape(fold(s)) + r"(?!\w)", value)]


def sectors_in(text, geo, names=None):
    found = []
    for sector in names or geo["included"]:
        if terms_in(text, [sector, *geo["aliases"].get(sector, [])]):
            found.append(sector)
    if "Ponceano Alto" in found and "Ponceano" in found:
        found.remove("Ponceano")
    return found
