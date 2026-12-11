"""Curva de aprendizaje del ensamble final (datos de curva_aprendizaje.csv, rama correcciones).
Uso (desde la raíz): python modelado/src/figura_curva_ensamble.py"""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Grafica la curva de aprendizaje del ensamble a partir de curva_aprendizaje.csv"
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]
d = pd.read_csv(ROOT / 'data/training/correcciones_auditoria_2026-12-10/curva_aprendizaje.csv')
g = d.groupby('n_train').agg(val=('val', 'mean'), val_sd=('val', 'std'), tr=('train', 'mean'), tr_sd=('train', 'std'))
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for col, sd, color, nombre in (('tr', 'tr_sd', '#257de0', 'entrenamiento'), ('val', 'val_sd', '#f47230', 'validación')):
    ax.plot(g.index, g[col], color=color, lw=2, marker='o', ms=8, label=nombre)
    ax.fill_between(g.index, g[col] - g[sd], g[col] + g[sd], color=color, alpha=0.15, lw=0)
    ax.annotate(nombre, (g.index[-1], g[col].iloc[-1]), xytext=(6, 0), textcoords='offset points', va='center', color='#191919')
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
ax.grid(color='#e6e6e6', lw=0.6)
ax.set(xlabel='Viviendas de entrenamiento', ylabel='MAPE (%)', ylim=(0, 22),
       title='Curva de aprendizaje del ensamble (5 folds × 2 repeticiones)')
ax.legend(frameon=False, loc='lower right')
fig.tight_layout()
fig.savefig(ROOT / 'modelado/resultados/final/curva_aprendizaje_ensamble.png', dpi=150)
print(g.round(2))
