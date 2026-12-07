"""Texto completo del anuncio por vivienda para el modelado (TF-IDF dentro del pipeline).

Lee las capturas propias del equipo (mismas fuentes que persona1_validacion) y la extracción
de Geo del 7 dic, normaliza el texto y ELIMINA todos los números y símbolos de moneda, para que
el precio escrito en la descripción no se filtre al modelo. El resultado se guarda en
persona1_2/resultados/privado/ (no versionado: contiene texto de anuncios).

Uso (desde la raíz): python persona1_2/src/textos_modelo.py

# Nota sobre uso de IA (guía del curso): redactado con ayuda de Claude (Anthropic).
# Prompt: "Arma una tabla privada property_id -> texto normalizado sin cifras para TF-IDF".
"""
import re

import pandas as pd

from persona1_validacion import _norm, textos_por_vivienda
from protocolo import P12, ROOT, cargar_datos

SALIDA = P12 / "resultados/privado/textos_modelo.parquet"
GEO = ROOT / "data/imports/2026-12-07-geo/geo_nuevos_2026-12-07.csv"


def limpiar(t: str) -> str:
    t = re.sub(r"&#?\w+;", " ", t)
    t = re.sub(r"(usd|dolares|\$|us\b)", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)          # sin cifras ni puntuación
    return re.sub(r"\s+", " ", t).strip()


def main():
    df = cargar_datos()
    viejos = df[df.capture_date != "2026-12-07"]
    tx = textos_por_vivienda(viejos)
    g = pd.read_csv(GEO, dtype=str).fillna("")
    g = g.drop_duplicates("canonical_url", keep="last").set_index("canonical_url")
    nuevos = df[df.capture_date == "2026-12-07"]
    tx_n = pd.Series({pid: _norm(f"{g.title[u]} . {g.description[u]}") if u in g.index else ""
                      for pid, u in zip(nuevos.property_id, nuevos.canonical_url)})
    crudo = pd.concat([tx, tx_n])
    out = pd.DataFrame({"property_id": crudo.index, "texto": crudo.map(limpiar).values,
                        "texto_crudo": crudo.map(lambda s: re.sub(r"&#?\w+;", " ", s)).values})
    out.to_parquet(SALIDA, index=False)
    print(f"{len(out)} viviendas; con texto (>20 caracteres): {(out.texto.str.len() > 20).sum()}")


if __name__ == "__main__":
    main()
