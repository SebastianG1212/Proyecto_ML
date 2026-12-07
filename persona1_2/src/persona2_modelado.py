"""Persona 2 — Particiones, baseline, primer modelo (Ridge), optimización, curvas, t-SNE y diagnóstico.

Uso (desde la raíz):  python persona1_2/src/persona2_modelado.py
  * Si ya existen resultados/tablas/p2_gridsearch_*.csv, reutiliza esas búsquedas (≈ 4 min).
  * RECALCULAR=1 python persona1_2/src/persona2_modelado.py  rehace todo (≈ 15 min, 4 núcleos).

Solo usa el conjunto de ENTRENAMIENTO. El conjunto de prueba (186 viviendas) no se
lee para ajustar nada; se reserva para la evaluación final de Persona 3.

# Nota sobre uso de IA (guía del curso): redactado con ayuda de Claude (Anthropic).
# Prompt: "Con folds 10x10 agrupados guardados en disco, evalúa un baseline de mediana
# y Ridge (escala USD, log del objetivo, log de superficies), optimiza alpha y k con
# GridSearchCV usando MAPE, guarda métricas por repetición y fold, predicciones fuera
# de fold, curva de optimización, curva de aprendizaje, t-SNE y errores por segmento".
"""
from __future__ import annotations

import json
import os
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.manifold import TSNE
from sklearn.model_selection import GridSearchCV, learning_curve

from modelo_persona2 import baseline_mediana, pipeline_ridge, prefijo, preparacion
from protocolo import (P12, DATASET_VERSION, FOLDS_PATH, N_FOLDS, N_REPEATS, ROOT, SEED,
                       SPLIT_PATH, PREDICTORES, X_y, cargar_folds, cargar_train_test,
                       cv_splits, generar_folds, metricas)

warnings.filterwarnings("ignore", category=UserWarning)
TAB = P12 / "resultados/tablas"
FIG = P12 / "resultados/figuras"
ALPHAS = np.logspace(-2, 3, 11)
KS = [10, 20, 30, 45, 60, "all"]

# Variantes del primer modelo (mismo pipeline, cambia la escala del objetivo/superficies)
VARIANTES = {
    "Ridge_USD":         dict(log_target=False, log_features=False),
    "Ridge_logY":        dict(log_target=True,  log_features=False),
    "Ridge_logY_logArea": dict(log_target=True,  log_features=True),
    # Mejora motivada por el diagnóstico OOF de Ridge_logY_logArea (casas y total_portal)
    "Ridge_logY_logArea_inter": dict(log_target=True, log_features=True, interacciones=True),
    # Feature extraction: 32 indicadores del texto del anuncio (Persona 1)
    "Ridge_logY_logArea_texto": dict(log_target=True, log_features=True, texto=True),
}
MODELO_ELEGIDO = None   # se elige abajo por menor MAPE medio de validación


def construir(cfg):
    """Reconstruye el pipeline a partir de una configuración guardada en el JSON."""
    return pipeline_ridge(cfg["log_target"], cfg["log_features"], cfg["alpha"], cfg["k"],
                          cfg.get("interacciones", False), cfg.get("texto", False))


def paso_particiones(train, test):
    (P12 / "resultados/particiones").mkdir(parents=True, exist_ok=True)
    pd.concat([train[["property_id", "split"]], test[["property_id", "split"]]]).to_csv(
        SPLIT_PATH, index=False)
    folds = generar_folds(train)
    folds.to_csv(FOLDS_PATH, index=False)
    # Verificaciones de integridad
    chk = folds.merge(train[["property_id", "cv_group"]], on="property_id")
    assert (chk.groupby(["repeticion", "cv_group"]).fold.nunique() == 1).all(), "grupo partido"
    assert not set(folds.property_id) & set(test.property_id), "prueba dentro de los folds"
    tam = folds.groupby(["repeticion", "fold"]).size()
    print(f"Folds: {N_REPEATS}x{N_FOLDS}; tamaño de validación {tam.min()}-{tam.max()}")


def evaluar_por_fold(nombre, modelo, X, y, train, folds):
    filas, oof = [], []
    for r, k, tr, va in folds:
        m = clone(modelo).fit(X.iloc[tr], y[tr])
        pred = m.predict(X.iloc[va])
        filas.append({"modelo": nombre, "repeticion": r, "fold": k, "n_val": len(va),
                      **metricas(y[va], pred)})
        oof.append(pd.DataFrame({"modelo": nombre, "repeticion": r, "fold": k,
                                 "property_id": train.property_id.iloc[va].values,
                                 "y_true": y[va], "y_pred": pred}))
    return pd.DataFrame(filas), pd.concat(oof)


def paso_optimizacion(X, y, splits):
    mejores, grids = {}, {}
    for nombre, cfg in VARIANTES.items():
        p = prefijo(cfg["log_target"])
        cache = TAB / f"p2_gridsearch_{nombre}.csv"
        if cache.exists() and os.environ.get("RECALCULAR", "0") != "1":
            res = pd.read_csv(cache, dtype={"k": str})       # resultado ya calculado
            best = res.loc[res.MAPE_val.idxmin()]
            k = best.k if best.k == "all" else int(best.k)
            mejores[nombre] = {**cfg, "alpha": float(best.alpha), "k": k,
                               "MAPE_val_cv": round(float(best.MAPE_val), 3)}
            grids[nombre] = res
            print(f"{nombre}: (caché) alpha={best.alpha:.4g} k={k} MAPE_CV={best.MAPE_val:.2f}%")
            continue
        gs = GridSearchCV(pipeline_ridge(**cfg),
                          {f"{p}ridge__alpha": ALPHAS, f"{p}filtro__k": KS},
                          scoring="neg_mean_absolute_percentage_error", cv=splits,
                          n_jobs=-1, return_train_score=True, refit=False)
        t0 = time.time()
        gs.fit(X, y)
        res = pd.DataFrame(gs.cv_results_)
        res["alpha"] = res[f"param_{p}ridge__alpha"].astype(float)
        res["k"] = res[f"param_{p}filtro__k"].astype(str)
        res["MAPE_val"] = -100 * res["mean_test_score"]
        res["MAPE_val_sd"] = 100 * res["std_test_score"]
        res["MAPE_train"] = -100 * res["mean_train_score"]
        res["MAPE_train_sd"] = 100 * res["std_train_score"]
        cols = ["alpha", "k", "MAPE_val", "MAPE_val_sd", "MAPE_train", "MAPE_train_sd"]
        res[cols].to_csv(TAB / f"p2_gridsearch_{nombre}.csv", index=False)
        best = res.loc[res.MAPE_val.idxmin()]
        k = best.k if best.k == "all" else int(best.k)
        mejores[nombre] = {**cfg, "alpha": float(best.alpha), "k": k,
                           "MAPE_val_cv": round(float(best.MAPE_val), 3)}
        grids[nombre] = res
        print(f"{nombre}: alpha={best.alpha:.4g} k={k} MAPE_CV={best.MAPE_val:.2f}% "
              f"({time.time()-t0:.0f}s)")
    return mejores, grids


def fig_optimizacion(res, best, nombre):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    sub = res[res.k == str(best["k"])].sort_values("alpha")
    for col, lab, c in [("MAPE_train", "Entrenamiento (dentro del fold)", "#1f77b4"),
                        ("MAPE_val", "Validación (fold excluido)", "#d62728")]:
        ax[0].plot(sub.alpha, sub[col], "o-", color=c, label=lab)
        ax[0].fill_between(sub.alpha, sub[col] - sub[col + "_sd"], sub[col] + sub[col + "_sd"],
                           color=c, alpha=.15)
    ax[0].axvline(best["alpha"], ls="--", c="gray")
    ax[0].set(xscale="log", xlabel="alpha de Ridge (escala log)", ylabel="MAPE (%)",
              title=f"MAPE vs alpha (k={best['k']}), 10x10 CV")
    ax[0].legend()
    sub = res[np.isclose(res.alpha, best["alpha"])].copy()
    sub["k_num"] = sub.k.replace("all", "100").astype(int)   # 100 ≈ todas las columnas
    sub = sub.sort_values("k_num")
    for col, lab, c in [("MAPE_train", "Entrenamiento", "#1f77b4"),
                        ("MAPE_val", "Validación", "#d62728")]:
        ax[1].errorbar(sub.k_num, sub[col], yerr=sub[col + "_sd"], fmt="o-", color=c,
                       capsize=3, label=lab)
    ax[1].set(xlabel="k = n.º de variables retenidas por SelectKBest(f_regression)\n(100 = todas)",
              ylabel="MAPE (%)", title=f"MAPE vs k (alpha={best['alpha']:.3g})")
    ax[1].legend()
    fig.suptitle(f"Optimización de hiperparámetros — {nombre} — dataset {DATASET_VERSION}")
    fig.tight_layout()
    fig.savefig(FIG / "p2_optimizacion_hiperparametros.png", dpi=130)
    plt.close(fig)


def fig_curva_aprendizaje(modelo, X, y, splits):
    tamanos, tr_sc, va_sc = learning_curve(
        modelo, X, y, cv=splits, train_sizes=np.linspace(0.1, 1.0, 8),
        scoring="neg_mean_absolute_percentage_error", n_jobs=-1, shuffle=True,
        random_state=SEED)
    tr, va = -100 * tr_sc, -100 * va_sc
    df = pd.DataFrame({"n_entrenamiento": tamanos, "MAPE_train": tr.mean(1),
                       "MAPE_train_sd": tr.std(1), "MAPE_val": va.mean(1),
                       "MAPE_val_sd": va.std(1)})
    df.to_csv(TAB / "p2_curva_aprendizaje.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for col, lab, c in [("MAPE_train", "Entrenamiento", "#1f77b4"),
                        ("MAPE_val", "Validación (fuera de fold)", "#d62728")]:
        ax.plot(df.n_entrenamiento, df[col], "o-", c=c, label=lab)
        ax.fill_between(df.n_entrenamiento, df[col] - df[col + "_sd"],
                        df[col] + df[col + "_sd"], color=c, alpha=.15)
    ax.axhline(5, ls=":", c="k", label="Meta del equipo (5 %)")
    ax.set(xlabel="Viviendas usadas para entrenar en cada fold", ylabel="MAPE (%)",
           title=f"Curva de aprendizaje — {MODELO_ELEGIDO} (10x10 CV)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "p2_curva_aprendizaje.png", dpi=130)
    plt.close(fig)
    return df


def fig_tsne(X, y):
    Z = preparacion(log_features=True, texto=True).fit_transform(X)   # solo entrenamiento
    emb = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto",
               max_iter=1000, random_state=SEED).fit_transform(Z)
    bordes = np.quantile(y, [0, .2, .4, .6, .8, 1])
    etiquetas = [f"Q{i+1}: {bordes[i]/1e3:.0f}-{bordes[i+1]/1e3:.0f} mil USD" for i in range(5)]
    rango = np.clip(np.searchsorted(bordes, y, side="right") - 1, 0, 4)
    pd.DataFrame({"tsne1": emb[:, 0], "tsne2": emb[:, 1], "price_usd": y,
                  "rango": rango}).to_csv(TAB / "p2_tsne_coordenadas.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    cmap = plt.get_cmap("viridis", 5)
    for i in range(5):
        m = rango == i
        ax.scatter(emb[m, 0], emb[m, 1], s=12, color=cmap(i), label=f"{etiquetas[i]} (n={m.sum()})",
                   alpha=.8)
    ax.set(xlabel="Dimensión t-SNE 1", ylabel="Dimensión t-SNE 2",
           title=f"t-SNE de las {Z.shape[1]} variables preparadas (entrenamiento, n={len(y)})\n"
                 f"perplexity=30, init=PCA, semilla={SEED}; color = quintil de precio")
    ax.legend(fontsize=8, title="Rango de precio (quintiles de entrenamiento)")
    fig.tight_layout()
    fig.savefig(FIG / "p2_tsne_rangos_precio.png", dpi=130)
    plt.close(fig)
    return bordes


def diagnostico(oof, train):
    d = oof.merge(train[["property_id", "property_type", "sector_normalized",
                         "area_principal_origen", "source", "latitude"]], on="property_id")
    d["ape"] = 100 * (d.y_pred - d.y_true).abs() / d.y_true
    d["error_pct_firmado"] = 100 * (d.y_pred - d.y_true) / d.y_true
    bordes = np.quantile(train.price_usd, [0, .2, .4, .6, .8, 1])
    d["rango_precio"] = pd.cut(d.y_true, bordes, include_lowest=True,
                               labels=[f"Q{i+1} {bordes[i]/1e3:.0f}-{bordes[i+1]/1e3:.0f}k"
                                       for i in range(5)])
    d["coordenadas"] = np.where(d.latitude.notna(), "con lat/lon", "sin lat/lon")
    tablas = []
    for seg in ["rango_precio", "property_type", "sector_normalized", "area_principal_origen",
                "coordenadas", "source"]:
        g = d.groupby(seg, observed=True)
        t = pd.DataFrame({
            "n_viviendas": g.property_id.nunique(),
            "MAPE": g.ape.mean(), "MdAPE": g.ape.median(),
            "sesgo_medio_pct": g.error_pct_firmado.mean(),
            "dentro_5": g.ape.apply(lambda s: 100 * (s <= 5).mean()),
            "dentro_10": g.ape.apply(lambda s: 100 * (s <= 10).mean()),
            "dentro_20": g.ape.apply(lambda s: 100 * (s <= 20).mean()),
        }).round(2).reset_index().rename(columns={seg: "nivel"})
        t.insert(0, "segmento", seg)
        tablas.append(t)
    out = pd.concat(tablas)
    out.to_csv(TAB / "p2_diagnostico_segmentos.csv", index=False)
    return out, d


def main():
    for p in (TAB, FIG):
        p.mkdir(parents=True, exist_ok=True)
    train, test = cargar_train_test()
    print(f"Dataset {DATASET_VERSION}: train={len(train)}, test={len(test)} (test no se usa)")
    paso_particiones(train, test)
    X, y = X_y(train)
    folds = cargar_folds(train)
    splits = cv_splits(train)

    mejores, grids = paso_optimizacion(X, y, splits)
    # Regla de un error estándar (Hastie et al.): entre las variantes, ordenadas de menor a
    # mayor complejidad, se elige la más simple cuyo MAPE medio no supere al mejor en más de
    # un error estándar del mejor (EE = DE entre los 100 folds / sqrt(100)).
    global MODELO_ELEGIDO
    mejor = min(mejores, key=lambda n: mejores[n]["MAPE_val_cv"])
    g = grids[mejor]
    ee = float(g.loc[g.MAPE_val.idxmin(), "MAPE_val_sd"]) / np.sqrt(N_REPEATS * N_FOLDS)
    umbral = mejores[mejor]["MAPE_val_cv"] + ee
    MODELO_ELEGIDO = next(n for n in VARIANTES if mejores[n]["MAPE_val_cv"] <= umbral)
    for n in mejores:
        mejores[n]["dentro_1EE_del_mejor"] = bool(mejores[n]["MAPE_val_cv"] <= umbral)
    print(f"Mejor MAPE: {mejor}; umbral 1-EE={umbral:.3f}%; elegido: {MODELO_ELEGIDO}")

    metr, oofs = [], []
    m, o = evaluar_por_fold("Baseline_mediana", baseline_mediana(), X, y, train, folds)
    metr.append(m); oofs.append(o)
    for nombre, cfg in mejores.items():
        modelo = construir(cfg)
        m, o = evaluar_por_fold(nombre, modelo, X, y, train, folds)
        metr.append(m); oofs.append(o)
    metr = pd.concat(metr); oof = pd.concat(oofs)
    metr.to_csv(TAB / "p2_metricas_por_repeticion_fold.csv", index=False)
    oof.to_csv(TAB / "p2_predicciones_fuera_de_fold.csv", index=False)
    resumen = metr.groupby("modelo").agg(["mean", "std"]).drop(columns=["repeticion", "fold", "n_val"])
    resumen.columns = [f"{a}_{b}" for a, b in resumen.columns]
    resumen = resumen.round(3)
    resumen.to_csv(TAB / "p2_resumen_cv.csv")
    print(resumen.filter(like="_mean").to_string())

    cfg = mejores[MODELO_ELEGIDO]
    modelo = construir(cfg)
    fig_optimizacion(grids[MODELO_ELEGIDO], cfg, MODELO_ELEGIDO)
    fig_curva_aprendizaje(modelo, X, y, splits)
    bordes = fig_tsne(X, y)
    diag, _ = diagnostico(oof[oof.modelo == MODELO_ELEGIDO], train)

    # Variables retenidas por el filtro en el modelo ajustado con todo el entrenamiento
    fit = clone(modelo).fit(X, y)
    reg = fit.regressor_
    nombres = reg.named_steps["prep"].get_feature_names_out()
    nombres = nombres[reg.named_steps["var0"].get_support()]
    sel = reg.named_steps["filtro"]
    pd.DataFrame({"variable": nombres, "F": sel.scores_, "p_valor": sel.pvalues_,
                  "seleccionada": sel.get_support()}).sort_values("F", ascending=False).to_csv(
        TAB / "p2_seleccion_filter_variables.csv", index=False)

    config = {
        "dataset_version": DATASET_VERSION, "semilla": SEED,
        "cv": f"repeated group k-fold {N_REPEATS}x{N_FOLDS} sobre entrenamiento (cv_group)",
        "criterio_seleccion": "MAPE medio de validación (menor es mejor)",
        "predictores": PREDICTORES, "modelo_elegido": MODELO_ELEGIDO,
        "configuraciones": mejores, "bordes_quintiles_precio_train": bordes.round(0).tolist(),
        "n_train": len(train), "n_test_reservado": len(test),
    }
    (P12 / "resultados/modelo_persona2_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False))
    print(json.dumps(mejores, indent=2))


if __name__ == "__main__":
    main()
