"""Persona 1 — Validación, limpieza y deduplicación del dataset maestro.

Entrada : data/training/2026-11-30-remediado/viviendas_limpias.csv  (corte maestro sellado
          del 30-nov-2026; SHA-256 7b8b197d..., idéntico byte a byte al CSV que adjuntó Pamela)
          data/training/2026-11-30-remediado/auditoria/pares_decisiones.csv (dictámenes previos)
Salidas : data/training/2026-12-07-pame/viviendas_norte_quito_v20261207.csv
          persona1_2/resultados/tablas/p1_*.csv  (conteos por filtro, correcciones, duplicados)

Uso (desde la raíz del repositorio):  python persona1_2/src/persona1_validacion.py

El maestro original NO se modifica: esta versión deriva un archivo nuevo.

Todas las reglas son deterministas, se aplican fila por fila y NO usan el precio
para decidir (salvo la comparación de igualdad de precio en la deduplicación,
que es un criterio de identidad del anuncio, no un ajuste del modelo).
Ninguna regla elimina viviendas por tener residuos altos.

# Nota sobre uso de IA (guía del curso): este script fue redactado con ayuda de
# Claude (Anthropic). Prompt: "Valida el CSV maestro de viviendas del Norte de
# Quito: admisión, valores imposibles, duplicados entre portales con URL distinta
# y fuga entre entrenamiento y prueba; documenta cada regla y su efecto".
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import sqlite3
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]   # raíz del repositorio
P12 = ROOT / "persona1_2"
RAW = ROOT / "data/training/2026-11-30-remediado/viviendas_limpias.csv"
DIC_EQUIPO = ROOT / "data/training/2026-11-30-remediado/data_dictionary.csv"
PARES_EQUIPO = ROOT / "data/training/2026-11-30-remediado/auditoria/pares_decisiones.csv"
OUT = ROOT / "data/training/2026-12-07-pame/viviendas_norte_quito_v20261207.csv"
TAB = P12 / "resultados/tablas"
VERSION = "v20261207"

# Zona de estudio: parroquias urbanas del norte de Quito presentes en el maestro.
PARROQUIAS_NORTE = {
    "Carcelén", "Cochapamba", "Comité del Pueblo", "Cotocollao", "El Condado",
    "Iñaquito", "Jipijapa", "Kennedy", "La Concepción", "Ponceano", "Rumipamba",
    "San Isidro del Inca",
}
TIPOS = {"casa", "departamento"}
BOOL_COLS = ["elevator", "gated", "security_24h", "terrace", "balcony", "patio",
             "storage", "pool", "gym"]


# ---------------------------------------------------------------- texto de anuncios
# Feature extraction desde datos no estructurados: el texto (título/descripción) de las
# capturas propias del equipo. NUNCA se guarda el texto; solo indicadores binarios de un
# vocabulario fijo definido a priori y, si falta, el área construida mencionada en el texto.
CAPTURAS_REM = ROOT / "data/training/2026-11-30-remediado/auditoria/capturas_remediacion.sqlite3"
CAPTURAS_HIST = ROOT / "data/quito.sqlite3"
NORMALIZADO = ROOT / "data/normalized/normalized_listings.parquet"
VOCAB = {   # columna -> expresión regular sobre texto en minúsculas y sin tildes
    "txt_estudio": r"\bestudio\b", "txt_terraza": r"terraza", "txt_jardin": r"jardin",
    "txt_piscina": r"piscina", "txt_gimnasio": r"gimnasio|\bgym\b", "txt_bbq": r"\bbbq\b|parrill",
    "txt_vista": r"\bvista", "txt_remodelado": r"remodelad", "txt_estrenar": r"estrenar|\bnuev[oa]\b",
    "txt_lujo": r"lujo|exclusiv", "txt_suite": r"\bsuite\b|master", "txt_chimenea": r"chimenea",
    "txt_duplex": r"duplex|penthouse|\bph\b", "txt_ascensor": r"ascensor", "txt_guardiania": r"guardian|seguridad",
    "txt_conjunto": r"conjunto|urbanizacion", "txt_bodega": r"bodega", "txt_balcon": r"balcon",
    "txt_patio": r"\bpatio", "txt_amoblado": r"amoblad|amueblad", "txt_credito": r"credito|biess|hipotecari",
    "txt_oportunidad": r"oportunidad|remate|urgente|negociable", "txt_para_remodelar": r"para remodelar|necesita arreglo",
    "txt_comunal": r"comunal|salon de uso", "txt_sauna": r"sauna|turco|jacuzzi|hidromasaje",
    "txt_acabados": r"porcelanato|granito|marmol|madera|acabados de primera", "txt_servicio": r"cuarto de servicio|habitacion de servicio",
    "txt_family": r"family|sala de tv|sala de estar", "txt_walkin": r"walk.?in|vestidor", "txt_parqueo_visitas": r"visitas",
    "txt_independiente": r"independiente", "txt_esquinera": r"esquiner",
}
PATRON_AREA = re.compile(
    r"(?:construccion|construidos?|habitables?|\butil(?:es)?\b)[^0-9]{0,25}(\d{2,4}(?:[\.,]\d{1,2})?)\s*(?:m2|m²|mts2?|mt2|metros)"
    r"|(\d{2,4}(?:[\.,]\d{1,2})?)\s*(?:m2|m²|mts2?|mt2|metros(?: cuadrados)?)\s*(?:de\s+)?(?:construccion|construidos?|habitables?|utiles?)")


def _norm(t: str) -> str:
    return unicodedata.normalize("NFKD", str(t).lower()).encode("ascii", "ignore").decode()


def textos_por_vivienda(df: pd.DataFrame) -> pd.Series:
    """Concatena el texto disponible por vivienda (capturas propias del equipo)."""
    partes = {pid: [] for pid in df.property_id}
    con = sqlite3.connect(CAPTURAS_REM)
    cap = pd.read_sql("select internal_id, payload from listing_snapshots", con).set_index("internal_id")
    for pid, sid in zip(df.property_id, df.snapshot_id):
        if sid in cap.index:
            f = json.loads(cap.payload[sid])["facts"]
            partes[pid].append(f.get("title_tokens") or "")
            partes[pid].append(f.get("description_tokens") or "")
    con = sqlite3.connect(CAPTURAS_HIST)
    h = pd.read_sql("select s.payload, s.scraped_at_utc, l.canonical_url from listing_snapshots s "
                    "join listings l using(listing_id)", con)
    h["t"] = h.payload.map(lambda p: f"{json.loads(p).get('title') or ''} . {json.loads(p).get('description') or ''}")
    h = h.sort_values("scraped_at_utc").drop_duplicates("canonical_url", keep="last").set_index("canonical_url")
    n = pd.read_parquet(NORMALIZADO, columns=["canonical_url", "title", "description"]).dropna(subset=["description"])
    n = n.drop_duplicates("canonical_url", keep="last").set_index("canonical_url")
    for pid, url in zip(df.property_id, df.canonical_url):
        if url in h.index:
            partes[pid].append(h.t[url])
        elif url in n.index:
            partes[pid].append(f"{n.title[url] or ''} . {n.description[url]}")
    return pd.Series({k: _norm(" . ".join(v)) for k, v in partes.items()})


def area_desde_texto(t: str):
    vals = []
    for a, b in PATRON_AREA.findall(t):
        v = float((a or b).replace(",", "."))
        if 25 <= v <= 1500:
            vals.append(v)
    return max(vals) if vals else np.nan


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def conteo(df: pd.DataFrame, paso: str, log: list) -> None:
    fila = {"paso": paso, "total": len(df)}
    fila.update(df["source"].value_counts().to_dict())
    log.append(fila)


def main() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW)
    huella = sha256(RAW)
    log: list[dict] = []
    conteo(df, "0. Archivo maestro recibido", log)

    # ------------------------------------------------------------------ admisión
    adm = (
        (df["price_currency"] == "USD") & (df["price_usd"] > 0)
        & df["property_type"].isin(TIPOS)
        & (df["geo_band"] == "norte")
        & (df["parish"].isin(PARROQUIAS_NORTE) | df["parish"].isna())
    )
    df = df[adm].copy()
    conteo(df, "1. Admisión: venta en USD, casa/departamento, banda norte", log)

    # Duplicados exactos de identidad (URL canónica / id del portal)
    df = df.drop_duplicates("canonical_url").drop_duplicates(["source", "source_listing_id"])
    conteo(df, "2. Sin duplicados exactos de URL o id de portal", log)

    # ------------------------------------------------- valores físicamente imposibles
    # Se anula el campo (NaN), no la vivienda. El precio no interviene.
    corr = []

    def anular(mask, col, motivo):
        for pid in df.loc[mask, "property_id"]:
            corr.append({"property_id": pid, "campo": col,
                         "valor_original": df.loc[df.property_id == pid, col].iloc[0],
                         "motivo": motivo})
        df.loc[mask, col] = np.nan

    for col in ["construction_m2", "total_m2"]:
        anular((df[col] < 30) & (df["bedrooms"] >= 2), col,
               "Superficie < 30 m2 con 2 o más dormitorios: físicamente imposible")
    anular((df["property_type"] == "departamento") & (df["bedrooms"] > 10), "bedrooms",
           "Departamento con más de 10 dormitorios: error de captura")
    anular((df["property_type"] == "departamento") & df["construction_m2"].isna()
           & (df["total_m2"] / df["bedrooms"] > 300), "total_m2",
           "Departamento sin área construida y > 300 m2 de área total por dormitorio: "
           "el campo probablemente es terreno del conjunto")
    corr = pd.DataFrame(corr)
    corr.to_csv(TAB / "p1_correcciones_campos.csv", index=False)

    # Texto de los anuncios -> indicadores de vocabulario y área construida mencionada
    textos = textos_por_vivienda(df).reindex(df.property_id).values
    df["texto_disponible"] = [float(len(t) > 20) for t in textos]
    for col, pat in VOCAB.items():
        rx = re.compile(pat)
        df[col] = [float(bool(rx.search(t))) if len(t) > 20 else np.nan for t in textos]
    df["construction_m2_texto"] = [area_desde_texto(t) for t in textos]
    recuperada = df["construction_m2"].isna() & df["construction_m2_texto"].notna()
    # Coherencia mínima: el área del texto no puede superar 1,5 veces el área total publicada
    recuperada &= ~(df["construction_m2_texto"] > 1.5 * df["total_m2"])
    log_texto = {"con_texto": int(df.texto_disponible.sum()),
                 "construccion_recuperada_desde_texto": int(recuperada.sum())}

    # Superficie principal: construida (ficha), luego construida (texto), luego 'total'
    constr = df["construction_m2"].where(df["construction_m2"].notna(),
                                         df["construction_m2_texto"].where(recuperada))
    df["area_principal_m2"] = constr.fillna(df["total_m2"])
    df["area_principal_origen"] = np.select(
        [df["construction_m2"].notna(), recuperada, df["total_m2"].notna()],
        ["construida", "construida_texto", "total_portal"], default="sin_dato")
    df = df.drop(columns=["construction_m2_texto"])

    # Booleanos de amenidades: True=1, False=0, sin mención = NaN (distinto de 0)
    for c in BOOL_COLS:
        df[c] = df[c].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})

    # ----------------------------------------------- duplicados probables entre portales
    # Candidatos: mismo tipo, precio, dormitorios y superficie principal, URL distinta.
    equipo = pd.read_csv(PARES_EQUIPO, usecols=["left_property_id", "right_property_id", "decision"])
    dic = {frozenset((l, r)): d for l, r, d in equipo.itertuples(index=False)}

    def dictamen_equipo(x, y):
        return dic.get(frozenset((x, y)))

    # La identidad se compara con las superficies de la ficha (sin el área recuperada del texto)
    df["_area_ficha"] = df["construction_m2"].fillna(df["total_m2"])
    clave = ["property_type", "price_usd", "bedrooms", "_area_ficha"]
    cand = df[df.duplicated(clave, keep=False) & df["_area_ficha"].notna()]
    pares = []
    for _, g in cand.groupby(clave):
        for i, j in itertools.combinations(g.index, 2):
            a, b = df.loc[i], df.loc[j]
            conflictos = [c for c in ["full_bathrooms", "parking_spaces", "age_years",
                                      "hoa_monthly_usd"]
                          if pd.notna(a[c]) and pd.notna(b[c]) and a[c] != b[c]]
            dist = np.nan
            if pd.notna(a.latitude) and pd.notna(b.latitude):
                dist = 111.0 * np.hypot(a.latitude - b.latitude, a.longitude - b.longitude)
            mismo_sector = a.sector_normalized == b.sector_normalized
            probable = mismo_sector and not conflictos and not (dist > 0.5)
            dictamen = dictamen_equipo(a.property_id, b.property_id)
            pares.append({
                "id_a": a.property_id, "id_b": b.property_id,
                "fuente_a": a.source, "fuente_b": b.source,
                "sector_a": a.sector_normalized, "sector_b": b.sector_normalized,
                "split_a": a.split, "split_b": b.split,
                "conflictos": ";".join(conflictos), "dist_km": round(dist, 2) if dist == dist else None,
                "dictamen_equipo_30nov": dictamen or "no_revisado",
                "clasificacion": ("distintos_segun_dictamen_previo" if dictamen == "distintos"
                                  else "duplicado_probable" if probable else "ambiguo"),
            })
    pares = pd.DataFrame(pares)

    # Resolución (un dictamen previo "distintos", basado en las fichas capturadas, prevalece)
    nn = df.notna().sum(axis=1)
    eliminar, decision = set(), []
    for k, p in pares.iterrows():
        ia = df.index[df.property_id == p.id_a][0]
        ib = df.index[df.property_id == p.id_b][0]
        if p.clasificacion == "duplicado_probable":
            # Se conserva el registro con más campos informados (si cruza el split, el de prueba)
            if p.split_a != p.split_b:
                drop = ia if p.split_a == "train" else ib
            else:
                drop = ib if nn[ia] >= nn[ib] else ia
            eliminar.add(df.loc[drop, "property_id"])
            decision.append(f"eliminado {df.loc[drop, 'property_id']} (copia con menos campos)")
        elif p.split_a != p.split_b:
            # Ambiguo que cruza entrenamiento/prueba: por prudencia se retira la copia de
            # entrenamiento para que la prueba histórica no comparta una posible vivienda.
            drop = ia if p.split_a == "train" else ib
            eliminar.add(df.loc[drop, "property_id"])
            decision.append(f"eliminado {df.loc[drop, 'property_id']} de entrenamiento "
                            "(posible duplicado de una vivienda de prueba)")
        else:
            decision.append("se conservan ambos; comparten grupo de CV (cv_group)")
    pares["decision"] = decision
    pares.to_csv(TAB / "p1_pares_duplicados_candidatos.csv", index=False)

    df = df.drop(columns=["_area_ficha"])
    n_dup = sum(pares.clasificacion == "duplicado_probable")
    df = df[~df.property_id.isin(eliminar)].copy()
    conteo(df, f"3. Sin duplicados probables entre/dentro de portales ({n_dup} pares) "
               "y sin ambiguos que crucen el split", log)

    # Grupos para validación cruzada: pares ambiguos que quedan van juntos al mismo fold
    df["cv_group"] = df["property_id"]
    for _, p in pares[pares.decision.str.startswith("se conservan")].iterrows():
        df.loc[df.property_id.isin([p.id_a, p.id_b]), "cv_group"] = min(p.id_a, p.id_b)

    df["dataset_version"] = VERSION
    df = df.sort_values("property_id").reset_index(drop=True)
    df.to_csv(OUT, index=False)

    # -------------------------------------------------------------- tablas de auditoría
    conteos = pd.DataFrame(log).fillna(0)
    num = conteos.columns.drop("paso")
    conteos[num] = conteos[num].astype(int)
    conteos.to_csv(TAB / "p1_conteos_por_filtro_y_fuente.csv", index=False)

    pd.crosstab([df.sector_normalized.fillna("(sin sector)")], df.property_type,
                margins=True, margins_name="Total").to_csv(TAB / "p1_cobertura_sector_tipo.csv")
    pd.crosstab(df.source, df.split, margins=True, margins_name="Total").to_csv(
        TAB / "p1_fuente_por_split.csv")
    pd.crosstab(df.source, df.capture_date, margins=True, margins_name="Total").to_csv(
        TAB / "p1_fuente_por_fecha_captura.csv")
    falt = (df.isna().mean() * 100).round(1).rename("pct_faltante").to_frame()
    falt["pct_faltante_casa"] = (df[df.property_type == "casa"].isna().mean() * 100).round(1)
    falt["pct_faltante_departamento"] = (df[df.property_type == "departamento"].isna().mean() * 100).round(1)
    falt.to_csv(TAB / "p1_faltantes.csv")

    # Diccionario de datos: definiciones del equipo (30-nov) + columnas nuevas de esta versión
    dic_eq = pd.read_csv(DIC_EQUIPO, usecols=["column", "unit", "definition"]).set_index("column")
    nuevas = {
        "area_principal_m2": ("m²", "Superficie construida si existe; si no, superficie total/genérica del portal"),
        "area_principal_origen": ("", "construida | total_portal | sin_dato: de qué campo proviene area_principal_m2"),
        "cv_group": ("", "Grupo para validación cruzada: viviendas con posible identidad compartida van al mismo fold"),
        "dataset_version": ("", "Versión de este archivo derivado (v20261207)"),
        "texto_disponible": ("0/1", "1 si existe título/descripción en las capturas propias del equipo"),
        **{c: ("0/1", f"Indicador: el texto del anuncio coincide con /{p}/ (NaN = sin texto)")
           for c, p in VOCAB.items()},
    }
    from protocolo import EXCLUIDAS, PREDICTORES  # noqa: E402  (misma lista que usa el modelo)
    filas = []
    for c in df.columns:
        unidad, defin = nuevas.get(c, (dic_eq.unit.get(c, ""), dic_eq.definition.get(c, "")))
        filas.append({"columna": c, "unidad": "" if pd.isna(unidad) else unidad, "definicion": defin,
                      "tipo": str(df[c].dtype), "pct_faltante": round(100 * df[c].isna().mean(), 1),
                      "uso": "predictor" if c in PREDICTORES else
                             "objetivo" if c == "price_usd" else
                             "auditoria (fuera de X)" if c in EXCLUIDAS else "sin uso"})
    pd.DataFrame(filas).to_csv(TAB.parent / "diccionario_datos_v20261207.csv", index=False)

    meta = {
        "version": VERSION, "archivo_entrada": str(RAW.relative_to(ROOT)),
        "sha256_entrada": huella, "filas_entrada": int(log[0]["total"]),
        "archivo_salida": str(OUT.relative_to(ROOT)), "sha256_salida": sha256(OUT),
        "filas_salida": int(len(df)), "columnas_salida": int(df.shape[1]),
        "train": int((df.split == "train").sum()), "test": int((df.split == "test").sum()),
        "campos_corregidos": int(len(corr)), "pares_candidatos": int(len(pares)),
        "pares_duplicado_probable": int(n_dup), "registros_eliminados": sorted(eliminar),
        "grupos_cv_multiples": int((df.cv_group.value_counts() > 1).sum()),
        **log_texto,
    }
    (TAB / "p1_metadatos.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(conteos.to_string(index=False))
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
