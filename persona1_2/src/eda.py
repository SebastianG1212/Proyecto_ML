"""EDA (Persona 2) sobre el conjunto de ENTRENAMIENTO del dataset v20261207.

Uso (desde la raíz): python persona1_2/src/eda.py -> persona1_2/resultados/{figuras,tablas}/eda_*

# Nota sobre uso de IA (guía del curso): redactado con ayuda de Claude (Anthropic).
# Prompt: "Genera el EDA del conjunto de entrenamiento: distribución del precio en USD
# y en log, precio por tipo y sector, relación superficie-precio, faltantes por tipo
# y atípicos, guardando tablas y figuras con títulos y ejes en español".
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from protocolo import P12, DATASET_VERSION, PREDICTORES, ROOT, cargar_train_test

FIG = P12 / "resultados/figuras"
TAB = P12 / "resultados/tablas"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    tr, _ = cargar_train_test()
    p = tr.price_usd

    # 1. Resumen numérico del precio y superficies por tipo
    res = tr.groupby("property_type")[["price_usd", "area_principal_m2", "construction_m2",
                                       "bedrooms", "full_bathrooms"]].describe().T.round(1)
    res.to_csv(TAB / "eda_resumen_por_tipo.csv")
    asim = pd.DataFrame({"asimetria": [stats.skew(p), stats.skew(np.log(p))]},
                        index=["precio USD", "log(precio)"]).round(2)
    asim.to_csv(TAB / "eda_asimetria_precio.csv")

    # 2. Distribución del precio
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(p / 1e3, bins=60, color="#4c72b0")
    ax[0].set(xlabel="Precio de oferta (miles de USD)", ylabel="Viviendas",
              title=f"Precio en USD (asimetría={asim.iloc[0,0]})")
    ax[1].hist(np.log10(p), bins=40, color="#55a868")
    ax[1].set(xlabel="log10(precio USD)", ylabel="Viviendas",
              title=f"Precio en escala log (asimetría={asim.iloc[1,0]})")
    fig.suptitle(f"Entrenamiento, n={len(tr)}, dataset {DATASET_VERSION}")
    fig.tight_layout(); fig.savefig(FIG / "eda_distribucion_precio.png", dpi=130); plt.close(fig)

    # 3. Precio vs superficie principal por tipo (log-log)
    fig, ax = plt.subplots(figsize=(7, 5))
    for t, c in [("casa", "#c44e52"), ("departamento", "#4c72b0")]:
        s = tr[tr.property_type == t]
        ax.scatter(s.area_principal_m2, s.price_usd, s=10, alpha=.6, c=c, label=f"{t} (n={len(s)})")
    ax.set(xscale="log", yscale="log", xlabel="Superficie principal (m², escala log)",
           ylabel="Precio de oferta (USD, escala log)", title="Precio vs superficie (entrenamiento)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "eda_precio_vs_superficie.png", dpi=130)
    plt.close(fig)
    corr = tr[["price_usd", "area_principal_m2"]].dropna()
    pd.DataFrame({"spearman": [stats.spearmanr(corr.price_usd, corr.area_principal_m2)[0]],
                  "pearson_log": [np.corrcoef(np.log(corr.price_usd),
                                              np.log(corr.area_principal_m2))[0, 1]]}).round(3).to_csv(
        TAB / "eda_correlacion_precio_area.csv", index=False)

    # 4. Precio por sector (mediana) y conteos
    sec = tr.groupby("sector_normalized").agg(n=("price_usd", "size"),
                                              mediana_precio=("price_usd", "median"),
                                              mediana_usd_m2=("price_usd",
                                                              lambda s: (s / tr.loc[s.index, "area_principal_m2"]).median()),
                                              pct_casas=("property_type",
                                                         lambda s: 100 * (s == "casa").mean())
                                              ).round(0).sort_values("mediana_precio")
    sec.to_csv(TAB / "eda_precio_por_sector.csv")
    fig, ax = plt.subplots(figsize=(9, 6))
    orden = sec.index.tolist()
    ax.boxplot([tr.loc[tr.sector_normalized == s, "price_usd"] / 1e3 for s in orden],
               vert=False, tick_labels=[f"{s} (n={int(sec.loc[s,'n'])})" for s in orden],
               showfliers=True, flierprops=dict(markersize=3))
    ax.set(xscale="log", xlabel="Precio de oferta (miles de USD, escala log)",
           title="Precio por sector — entrenamiento (USD/m² solo descriptivo, no es predictor)")
    fig.tight_layout(); fig.savefig(FIG / "eda_precio_por_sector.png", dpi=130); plt.close(fig)

    # 5. Faltantes por tipo de inmueble (predictores)
    falt = (tr.groupby("property_type")[PREDICTORES].apply(lambda d: d.isna().mean() * 100)
            .T.round(1).sort_values("casa", ascending=False))
    falt.to_csv(TAB / "eda_faltantes_por_tipo.csv")
    top = falt.head(25)
    fig, ax = plt.subplots(figsize=(8, 7))
    y = np.arange(len(top))
    ax.barh(y - .2, top.casa, .4, label="casa", color="#c44e52")
    ax.barh(y + .2, top.departamento, .4, label="departamento", color="#4c72b0")
    ax.set_yticks(y, top.index); ax.invert_yaxis()
    ax.set(xlabel="% de faltantes", title="Faltantes por predictor y tipo (25 con más faltantes)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG / "eda_faltantes_por_tipo.png", dpi=130)
    plt.close(fig)

    # 6. Atípicos (regla IQR sobre log precio y USD/m², solo para reportar; no se eliminan)
    lp = np.log(p)
    q1, q3 = np.percentile(lp, [25, 75])
    upm = p / tr.area_principal_m2
    u1, u3 = np.nanpercentile(upm, [25, 75])
    atip = pd.DataFrame({
        "criterio": ["log(precio) fuera de 1.5 IQR", "USD/m² fuera de 1.5 IQR"],
        "n": [int(((lp < q1 - 1.5 * (q3 - q1)) | (lp > q3 + 1.5 * (q3 - q1))).sum()),
              int(((upm < u1 - 1.5 * (u3 - u1)) | (upm > u3 + 1.5 * (u3 - u1))).sum())],
    })
    atip.to_csv(TAB / "eda_atipicos.csv", index=False)
    print(res.to_string()); print(asim); print(sec); print(atip)


if __name__ == "__main__":
    main()
