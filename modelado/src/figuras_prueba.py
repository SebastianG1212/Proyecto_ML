"""Figuras y tablas de la evaluación final en la prueba (después de `evaluacion_final.py prueba`).

  python modelado/src/figuras_prueba.py

Genera en modelado/resultados/final/:
  - prueba_predicho_vs_real.png, prueba_residuos.png, prueba_error_por_rango.png
  - prueba_error_por_rango.csv, prueba_error_por_sector.csv (solo agregados)
  - importancia_permutacion.csv/.png (LightGBM del modelo final, en la prueba)
  - cv_comparacion_modelos.png (MAPE por fold de la CV 10x10)
"""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Grafica predicho frente a real, residuos, error por rango de precio y por sector, e importancia por permutación para la evaluación en la prueba"
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from evaluacion_final import SALIDA, CSV_FINAL, cargar, DB_TEXTOS
from persona2_diagnostico_ajuste import lgbm
from protocolo import ROOT, X_y, SEED

PRED = ROOT / 'modelado/resultados/privado/predicciones_prueba.csv'
AZUL, NARANJA, GRIS, TEXTO = '#257de0', '#f47230', '#666666', '#191919'
ESTILO = {'casa': (NARANJA, '^'), 'departamento': (AZUL, 'o')}
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': GRIS, 'axes.labelcolor': TEXTO, 'xtick.color': GRIS,
                     'ytick.color': GRIS, 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6})


def main():
    d = pd.read_csv(PRED)
    y, p = d.precio_real.to_numpy(), d.pred_final.to_numpy()
    ape = 100 * np.abs(p - y) / y

    # 1. predicho frente a real (escala log, porque los precios van de 29 mil a 4 millones)
    fig, ax = plt.subplots(figsize=(6, 5.5))
    lim = [min(y.min(), p.min()) * 0.9, max(y.max(), p.max()) * 1.1]
    ax.plot(lim, lim, color=GRIS, lw=1, ls='--', label='predicción perfecta')
    ax.fill_between(lim, np.array(lim) * 0.8, np.array(lim) * 1.2, color='#e6e6e6', alpha=0.6, label='±20 %')
    for t, (c, m) in ESTILO.items():
        s = d.tipo == t
        ax.scatter(y[s], p[s], s=28, c=c, marker=m, edgecolors='white', linewidths=0.8, label=t)
    ax.set(xscale='log', yscale='log', xlim=lim, ylim=lim, xlabel='Precio de oferta real (USD)',
           ylabel='Precio predicho (USD)', title='Prueba (186 viviendas): predicho frente a real')
    ax.legend(frameon=False, loc='upper left')
    fig.tight_layout(); fig.savefig(SALIDA / 'prueba_predicho_vs_real.png', dpi=150); plt.close(fig)

    # 2. residuos relativos frente a la predicción
    res = 100 * (p - y) / y
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for t, (c, m) in ESTILO.items():
        s = d.tipo == t
        axs[0].scatter(p[s], res[s], s=24, c=c, marker=m, edgecolors='white', linewidths=0.8, label=t)
    axs[0].axhline(0, color=GRIS, lw=1)
    axs[0].set(xscale='log', xlabel='Precio predicho (USD)', ylabel='Error relativo (%)  (+ = sobreestima)',
               title='Residuos relativos')
    axs[0].legend(frameon=False)
    axs[1].hist(res, bins=30, color=AZUL, edgecolor='white', linewidth=2)
    axs[1].axvline(0, color=GRIS, lw=1)
    axs[1].set(xlabel='Error relativo (%)', ylabel='Viviendas', title='Distribución de los residuos')
    fig.tight_layout(); fig.savefig(SALIDA / 'prueba_residuos.png', dpi=150); plt.close(fig)

    # 3. error por rango de precio y por sector (solo agregados)
    cortes = [0, 90_000, 130_000, 200_000, 350_000, np.inf]
    nombres = ['< 90 mil', '90-130 mil', '130-200 mil', '200-350 mil', '> 350 mil']
    d['rango'] = pd.cut(y, cortes, labels=nombres, right=False)
    d['ape'] = ape; d['sesgo'] = res
    tab = d.groupby('rango', observed=False).agg(viviendas=('ape', 'size'), MAPE=('ape', 'mean'),
                                                 MdAPE=('ape', 'median'), sesgo_medio=('sesgo', 'mean')).round(2)
    tab.to_csv(SALIDA / 'prueba_error_por_rango.csv')
    d.groupby('sector').agg(viviendas=('ape', 'size'), MAPE=('ape', 'mean'), sesgo_medio=('sesgo', 'mean')) \
        .round(2).sort_values('viviendas', ascending=False).to_csv(SALIDA / 'prueba_error_por_sector.csv')
    fig, ax = plt.subplots(figsize=(7, 4))
    barras = ax.bar(tab.index.astype(str), tab.MAPE, color=AZUL, width=0.6)
    for b, v, n in zip(barras, tab.MAPE, tab.viviendas):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f'{v:.1f} %\n(n={n})', ha='center', va='bottom', color=TEXTO, fontsize=9)
    ax.set(ylabel='MAPE (%)', xlabel='Rango de precio real (USD)', title='Error en la prueba por rango de precio')
    ax.set_ylim(0, tab.MAPE.max() * 1.3)
    fig.tight_layout(); fig.savefig(SALIDA / 'prueba_error_por_rango.png', dpi=150); plt.close(fig)

    # 4. importancia por permutación del LightGBM (componente del modelo final), medida en la prueba
    comunes, datos, ids = cargar(DB_TEXTOS)
    datos = datos.loc[~datos.index.isin(ids)]
    test = pd.read_csv(CSV_FINAL).set_index('property_id')
    test = test.loc[test.split.eq('test'), datos.columns]
    Xtr, ytr = X_y(datos); Xte, yte = X_y(test)
    m = lgbm(23, 10, 0.03, 1500, 0.0, obj='l1').fit(Xtr, ytr)
    imp = permutation_importance(m, Xte, yte, n_repeats=20, random_state=SEED, n_jobs=4,
                                 scoring='neg_mean_absolute_percentage_error')
    imp = pd.DataFrame({'variable': Xte.columns, 'aumento_MAPE_pp': 100 * imp.importances_mean,
                        'desv': 100 * imp.importances_std}).sort_values('aumento_MAPE_pp', ascending=False)
    imp.round(3).to_csv(SALIDA / 'importancia_permutacion.csv', index=False)
    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.variable, top.aumento_MAPE_pp, xerr=top.desv, color=AZUL, height=0.6, ecolor=GRIS)
    ax.set(xlabel='Aumento del MAPE al permutar la variable (puntos porcentuales)',
           title='Importancia por permutación (LightGBM, prueba)')
    fig.tight_layout(); fig.savefig(SALIDA / 'importancia_permutacion.png', dpi=150); plt.close(fig)

    # 5. comparación de modelos en la CV 10x10
    cv = pd.read_csv(SALIDA / 'cv_metricas_por_fold.csv')
    orden = ['mediana', 'ridge', 'lightgbm', 'final']
    etiquetas = ['Mediana\n(baseline)', 'Ridge +\nfiltro', 'LightGBM', 'Final\n(ensamble)']
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot([cv.loc[cv.modelo == mo, 'MAPE'] for mo in orden], tick_labels=etiquetas, widths=0.5,
               medianprops={'color': NARANJA, 'linewidth': 2}, boxprops={'color': GRIS},
               whiskerprops={'color': GRIS}, capprops={'color': GRIS}, flierprops={'markeredgecolor': GRIS})
    ax.set(ylabel='MAPE de validación (%)', title='Validación cruzada 10×10 por grupos (100 folds)')
    fig.tight_layout(); fig.savefig(SALIDA / 'cv_comparacion_modelos.png', dpi=150); plt.close(fig)
    print(tab.to_string()); print(imp.head(10).round(2).to_string())


if __name__ == '__main__':
    main()
