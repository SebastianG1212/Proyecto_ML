"""Feature extraction: variables de calidad desde el texto real de cada anuncio.

Reglas fijas con léxico en español, iguales para todas las viviendas, definidas sin mirar el
precio. Cuando el texto no dice nada, el valor queda faltante ("desconocido"); nunca se
inventa. Las cifras del texto se usan solo para hechos físicos (años, piso, baños,
parqueaderos), nunca para el precio.

Variables:
  cal_estado        3 a estrenar / nuevo · 2 remodelado / buen estado · 1 para remodelar
                    (también usa property_condition del portal) · NaN desconocido
  cal_acabados      3 lujo / alta gama · 2 buenos acabados · 1 básico / sencillo · NaN
  cal_vista         1 vista panorámica o a ciudad / volcán / parque · 0 sin mención
  cal_piso_alto     1 piso >= 6, último piso o penthouse · 0 piso 1-5 · NaN
  cal_amenidades    número de amenidades premium mencionadas (0-10)
  cal_remodelado    1 remodelación mencionada · 0 sin mención
  txtnum_*          años de construcción, piso, baños y parqueaderos leídos del texto; se usan
                    solo para completar el campo estructurado cuando falta.

# Nota sobre uso de IA (guía del curso): redactado con ayuda de Claude (Anthropic).
# Prompt: "Extrae con reglas fijas en español estado, acabados, vista, piso alto, amenidades
# y remodelación; deja faltante si el texto no lo dice; no uses el precio".
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ESTADO = [(3, r"a estrenar|para estrenar|\bestrenar\b|recien construid|nuevo de paquete|proyecto nuevo|\bnuev[oa]s?\b"),
          (1, r"para remodelar|a remodelar|necesita (?:arreglo|remodel|mantenimiento)|para restaurar|para demoler|para reparar"),
          (2, r"remodelad|buen estado|excelente estado|perfecto estado|impecable|bien cuidad|como nuev")]
ACABADOS = [(3, r"\blujo|lujos[oa]|alta gama|acabados de (?:primera|lujo|lujo)|exclusiv|premium|marmol|domotica"),
            (1, r"\bbasic[oa]|sencill[oa]|economic[oa]|interes social|obra gris|por terminar"),
            (2, r"buenos acabados|acabados de calidad|excelentes acabados|porcelanato|piso flotante|granito|cuarzo")]
VISTA = r"vista panoramica|vista (?:a|hacia) (?:la ciudad|el volcan|los volcanes|el parque|el pichincha|las montanas|quito)|vista espectacular|vista privilegiada|vista hermosa|vista increible"
PISO_ALTO_TXT = r"ultimo piso|piso alto|penthouse|pent house|\bph\b"
AMENIDADES = [r"piscina", r"gimnasio|\bgym\b", r"sauna|turco|jacuzzi|hidromasaje", r"\bbbq\b|parrill|asador",
              r"salon comunal|sala comunal|area comunal|salon de uso|salon de eventos", r"ascensor",
              r"guardiania 24|seguridad 24|guardia 24", r"juegos infantiles|area infantil|parque infantil",
              r"cancha|squash", r"terraza comunal|rooftop|terraza (?:accesible|compartida)"]
REMODELADO = r"remodelad|renovad|recien pintad"

NUM = {
    "txtnum_anos": [r"(\d{1,2})\s*anos?\s*(?:de\s*)?(?:construccion|construida|construido|antiguedad|de edad)",
                    r"antiguedad[^0-9]{0,15}(\d{1,2})\s*anos?"],
    "txtnum_piso": [r"\bpiso\s*(?:n(?:o|ro|umero)?\.?\s*)?(\d{1,2})\b(?!\s*(?:pisos|niveles))",
                    r"\b(\d{1,2})\s*(?:er|do|ro|to|vo|no|mo|avo)?\s*piso\b"],
    "txtnum_banos": [r"\b(\d)\s*banos?\s*(?:completos?)?\b"],
    "txtnum_parqueaderos": [r"\b(\d)\s*(?:parqueaderos?|estacionamientos?|garajes?|parqueos?)\b"],
}
LIMITES = {"txtnum_anos": (0, 80), "txtnum_piso": (1, 30), "txtnum_banos": (1, 8), "txtnum_parqueaderos": (1, 6)}
RELLENO = {"age_years": "txtnum_anos", "unit_floor": "txtnum_piso", "full_bathrooms": "txtnum_banos",
           "parking_spaces": "txtnum_parqueaderos"}
COLS_CALIDAD = ["cal_estado", "cal_acabados", "cal_vista", "cal_piso_alto", "cal_amenidades", "cal_remodelado"]


def _primera(texto, reglas):
    for valor, patron in reglas:
        if re.search(patron, texto):
            return valor
    return np.nan


def _numero(texto, patrones, lim):
    vals = [int(m) for p in patrones for m in re.findall(p, texto)]
    vals = [v for v in vals if lim[0] <= v <= lim[1]]
    return float(max(vals)) if vals else np.nan


def extraer(texto_crudo: pd.Series, condicion: pd.Series | None = None) -> pd.DataFrame:
    filas = []
    for i, t in enumerate(texto_crudo.fillna("").astype(str)):
        hay = len(t) > 20
        f = {k: _numero(t, p, LIMITES[k]) for k, p in NUM.items()}
        f["cal_estado"] = _primera(t, ESTADO)
        if condicion is not None and pd.isna(f["cal_estado"]):
            c = str(condicion.iloc[i]).lower()
            f["cal_estado"] = {"a estrenar": 3, "nueva": 3, "remodelada": 2, "buen estado": 2,
                               "para remodelar": 1}.get(c, np.nan)
        f["cal_acabados"] = _primera(t, ACABADOS)
        f["cal_vista"] = float(bool(re.search(VISTA, t))) if hay else np.nan
        piso = f["txtnum_piso"]
        f["cal_piso_alto"] = (1.0 if re.search(PISO_ALTO_TXT, t) or (piso >= 6) else
                              0.0 if piso >= 1 else np.nan)
        f["cal_amenidades"] = float(sum(bool(re.search(p, t)) for p in AMENIDADES)) if hay else np.nan
        f["cal_remodelado"] = float(bool(re.search(REMODELADO, t))) if hay else np.nan
        filas.append(f)
    return pd.DataFrame(filas, index=texto_crudo.index)


class CalidadTexto(TransformerMixin, BaseEstimator):
    """Agrega las variables cal_* y completa campos estructurados faltantes con lo leído en el
    texto (sin aprender nada de los datos: es una regla fija). Requiere la columna texto_crudo."""

    def __init__(self, rellenar: bool = True, calidad: bool = True):
        self.rellenar, self.calidad = rellenar, calidad

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        e = extraer(X["texto_crudo"], X.get("property_condition"))
        if self.rellenar:
            for col, src in RELLENO.items():
                X[col] = X[col].where(X[col].notna(), e[src])
        if self.calidad:
            for c in COLS_CALIDAD:
                X[c] = e[c]
        return X
