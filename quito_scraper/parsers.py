"""Lecturas conservadoras de importes, unidades y señales textuales."""

import math
import re

from .common import fold

NUMBER = r"-?\d+(?:[.,]\d+)*"
M2 = r"(?:m\s*(?:2|²)|mt(?:s)?\s*(?:2|²)|metros?\s+cuadrados?)\b"
AREA = {
    "construction_m2": r"(?:superficie\s+(?:de\s+construccion|construida|cubierta)|construccion(?:\s+cubierta)?|construid[oa]s?|cubiert[oa]s?|const\.)",
    "land_m2": r"(?:terreno|lote)",
    "total_m2": r"(?:totales?|global)",
    "usable_area_m2": r"(?:util(?:es)?|habitables?)",
    "terrace_area_m2": r"terrazas?",
    "patio_area_m2": r"patios?",
    "storage_area_m2": r"bodegas?",
    "parking_area_m2": r"(?:parqueadero|estacionamiento|garaje)s?",
}
WORDS = {
    "un": 1,
    "una": 1,
    "uno": 1,
    "dos": 2,
    "tres": 3,
    "cuatro": 4,
    "cinco": 5,
    "seis": 6,
    "siete": 7,
    "ocho": 8,
    "nueve": 9,
    "diez": 10,
}
COUNT = r"(?:\d+(?:[.,]\d+)?|" + "|".join(WORDS) + ")"


def number(text, money=False):
    if isinstance(text, bool) or text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text) if math.isfinite(text) else None
    s = str(text).strip().replace(" ", "")
    if not re.fullmatch(NUMBER, s):
        return None
    if "," in s and "." in s:
        dec = max(s.rfind(","), s.rfind("."))
        if not re.fullmatch(r"-?\d{1,3}(?:[.,]\d{3})+", s[:dec]) or not s[dec + 1 :].isdigit():
            return None
        s = s[:dec].replace(",", "").replace(".", "") + "." + s[dec + 1 :]
    elif "," in s or "." in s:
        pieces = re.split(r"[.,]", s)
        if all(len(x) == 3 for x in pieces[1:]) and (money or len(pieces) > 2 or pieces[0] != "0"):
            s = "".join(pieces)
        elif len(pieces) == 2:
            s = ".".join(pieces)
        else:
            return None
    return float(s)


def price(raw, currency=None):
    text = fold(raw)
    # Un importe rotulado vigente se puede aislar de financiación, alícuota o precio histórico.
    current = re.search(
        r"\b(?:ahora|precio (?:actual|vigente)|(?:precio de )?venta)\s*[:=]?\s*((?:us\$|usd|\$)\s*-?\d+(?:[.,]\d+| \d{3}\b)*)",
        text,
    )
    auxiliary = re.search(r"\b(?:antes|anterior|alicuota|anticipo|cuota mensual)\b", text)
    if current and auxiliary and not re.search(r"\bdesde\b|(?:/|por)\s*m2", text):
        return price(current[1], currency)
    qualifiers = [
        (r"\bdesde\b", "desde"),
        (r"(?:por|/)\s*(?:m2|metro)", "por_m2"),
        (r"alicuota|condominio", "alicuota"),
        (r"mensual|/mes|cuota", "mensual"),
        (r"anticipo|entrada|enganche", "anticipo"),
        (r"arriendo|alquiler|renta\b", "arriendo"),
        (r"\bantes\b|anterior|tachado", "anterior"),
    ]
    for pattern, q in qualifiers:
        if re.search(pattern, text):
            return None, q
    if (currency and fold(currency) != "usd") or re.search(r"\beur\b|€|\bcop\b", text):
        return None, "otra_moneda"
    if not currency and not re.search(r"\$|\busd\b|dolar", text):
        return None, "moneda_desconocida"
    values = re.findall(r"-?\d+(?:[.,]\d+| \d{3}\b)*", text)
    if len(values) != 1:
        return None, "ambiguo"
    val = number(values[0], True)
    return val, ("negociable" if "negociabl" in text else "total") if val is not None else "ambiguo"


def area_value(raw):
    m = re.fullmatch(r"\s*(" + NUMBER + r")\s*" + M2 + r"\s*", fold(raw))
    return number(m[1]) if m else None


def area_evidence(description):
    text = fold(description)
    out = {}
    conflicts = []
    for key, kind in AREA.items():
        prefix = r"(?<![\w.,])(?P<val>" + NUMBER + r")\s*" + M2
        patterns = (
            prefix + r"\s+(?:(?:de|de area de|de superficie)\s+)?" + kind + r"(?!\w)",
            r"\b(?:(?:area|superficie)\s+(?:(?:de|del)\s+)?)?"
            + kind
            + (r"(?:\s+(?:semi)?cubiert[oa]s?)?" if key not in ("construction_m2", "total_m2") else "")
            + r"(?:\s*[:=]\s*|\s+de\s+)"
            + prefix,
        )
        matches = []
        for p in patterns:
            for m in re.finditer(p, text):
                if key == "construction_m2" and re.search(
                    r"\b(?:patio|terraza|bodega|parqueadero|garaje|estacionamiento)s?\s*$",
                    text[max(0, m.start() - 24) : m.start()],
                ):
                    continue
                matches.append((number(m["val"]), m[0]))
        if len({x[0] for x in matches}) == 1:
            out[key] = matches[0]
        elif matches:
            conflicts.append("conflicto_" + key)
    return out, conflicts


def count_value(raw):
    if fold(raw) in WORDS:
        return WORDS[fold(raw)]
    return number(raw)


def count_from(text, kind):
    vals = set()
    label = r"(?:" + kind + r")\b(?!\s+(?:para|de)\s+visitas?\b)"
    for line in (fold(s) for s in (text or "").splitlines()):
        if re.search(r"\bsin\s+" + label, line):
            vals.add(0)
        for m in re.finditer(r"(?<![\w.,$/⁄])(" + COUNT + r")\s+" + label, line):
            if not re.search(r"(?:\$|usd)\s*$", line[max(0, m.start() - 8) : m.start()]):
                vals.add(count_value(m[1]))
        for m in re.finditer(r"\b" + label + r"\s*[:=]\s*(" + COUNT + r")(?![\w.,/⁄])", line):
            vals.add(count_value(m[1]))
    return next(iter(vals)) if len(vals) == 1 else None


def classify(raw_type, raw_op, title, description=""):
    typ, op, title = fold(raw_type), fold(raw_op), fold(title)
    if re.fullmatch(r"(?:casas?|singlefamilyresidence|house)", typ):
        typ = "casa"
    elif re.fullmatch(r"departamentos?|apartamentos?|apartment|suite", typ):
        typ = "departamento"
    elif not typ:
        typ = "unknown"
    else:
        typ = "otro"
    sale = bool(re.search(r"\bventa\b|for.sale", op))
    rent = bool(re.search(r"arriendo|alquiler|renta|for.rent", op))
    if sale:
        rental_offer = re.search(
            r"\b(?:venta\s+(?:y|o)\s+(?:arriendo|renta|alquiler)|(?:arriendo|alquiler)\s+(?:y|o)\s+venta)\b"
            r"|\b(?:precio|valor|canon)\s+(?:(?:de|en)\s+)?(?:arriendo|renta|alquiler)\s*[:=]?\s*(?:\$|usd|\d)",
            fold(description),
        )
        if rental_offer or re.search(r"\b(?:arriendo|alquilo|en renta|en alquiler|venta o renta)\b", title):
            rent = True
    return typ, ("mixta" if sale and rent else "venta" if sale else "arriendo" if rent else "unknown")


def age(raw, desc, ref_year):
    text = fold(desc)
    condition = None
    if re.search(r"\ben construccion\b|\ben planos\b", text):
        condition = "en construcción"
    elif re.search(r"\b(?:a|por) estrenar\b", text):
        condition = "a estrenar"
    elif re.search(r"\b(?:casa|vivienda|propiedad) nueva\b|\bdepartamento nuevo\b", text):
        condition = "nueva"
    elif re.search(r"\b(?:requiere|necesita|para)\s+(?:ser )?remodela", text):
        condition = "para remodelar"
    elif re.search(r"\b(?:recien remodelad[oa]|totalmente remodelad[oa]|(?:casa|vivienda|departamento) remodelad[oa])\b", text):
        condition = "remodelada"
    elif re.search(r"\b(?:en (?:muy )?buen estado|en excelente estado|excelente estado de conservacion)\b", text):
        condition = "buen estado"
    year = number(raw)
    if year is not None and year.is_integer() and 1600 <= year <= ref_year:
        return int(year), ref_year - int(year), str(raw), condition
    m = re.search(r"\b(\d{1,3})\s+anos?\s+de\s+(?:antiguedad|construccion)\b", text)
    if not m:
        m = re.search(r"\bantiguedad\s*[:=]?\s*(\d{1,3})\s+anos?\b", text)
    if m:
        return None, int(m[1]), m[0], condition
    if condition:
        return None, None, condition, condition
    return None, None, str(raw) if raw else None, None
