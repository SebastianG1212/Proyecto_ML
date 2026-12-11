"""Comparación estadística y evaluación final en la prueba (modelo final de la rama `correcciones`).

Dos modos, siempre desde la raíz del repositorio:

  python modelado/src/evaluacion_final.py comparar [--repeticiones 10 --folds 10]
      Validación cruzada repetida por grupos (cv_group) SOLO sobre entrenamiento. En cada
      partición se ajustan, con los mismos datos, cuatro modelos: baseline de la mediana,
      Ridge con selección filter (SelectKBest), LightGBM y el modelo final (ensamble 80/20).
      Guarda las métricas por repetición y fold y aplica el test de Wilcoxon de rangos con
      signo y el t-test corregido de Nadeau y Bengio sobre los pares (final vs. Ridge y
      final vs. LightGBM).

  python modelado/src/evaluacion_final.py prueba
      Reentrena el modelo final y los modelos de comparación con TODO el entrenamiento y los
      evalúa una sola vez en las 186 viviendas de prueba. Métricas en USD (escala original).

Ambos modos necesitan la copia de textos que deja `reproducir_dataset.sh` (--db_textos).
"""
# Uso de IA: este script se escribió con ayuda de Claude (Anthropic).
# Prompt (resumen del pedido): "Haz la comparación estadística con CV repetida 10x10 por grupos entre baseline, Ridge con filtro, LightGBM y el modelo final (Wilcoxon y t corregido de Nadeau y Bengio), y la evaluación única en la prueba con MAE, RMSE y R² en USD"
import sys, argparse, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from comparar_areas_revisadas import cargar_entrenamiento
from evaluar_calibracion_mape import predecir
from evaluar_variantes import armar
from modelo_persona2 import pipeline_ridge
from persona2_diagnostico_ajuste import lgbm
from protocolo import ROOT, SEED, metricas, X_y

CSV_FINAL = ROOT / 'data/training/viviendas_norte_quito_v20261207b_paso9_tanda3.csv'
EXCLUIDAS = ROOT / 'data/training/correcciones_auditoria_2026-12-10/excluidas_ids.txt'
DB_TEXTOS = ROOT / 'modelado/resultados/privado/textos_paso9.sqlite3'
SALIDA = ROOT / 'modelado/resultados/final'
PESO = 0.2   # peso del LightGBM simple en la mezcla final (en escala log)


def modelos_simples():
    return {'mediana': None,
            'ridge': pipeline_ridge(log_target=True, log_features=True, alpha=31.62, k='all', texto=True),
            'lightgbm': lgbm(23, 10, 0.03, 1500, 0.0, obj='l1')}


def ajustar_y_predecir(args):
    """Ajusta todos los modelos con las filas `tr` y predice las filas `va`."""
    datos, X, y, tr, va = args
    with threadpool_limits(1):
        pred = {}
        for nombre, m in modelos_simples().items():
            pred[nombre] = (np.full(len(va), np.median(y[tr])) if m is None
                            else clone(m).fit(X.iloc[tr], y[tr]).predict(X.iloc[va]))
        ens = predecir(datos, tr, va)
        pred['final'] = np.exp((1 - PESO) * np.log(ens) + PESO * np.log(pred['lightgbm']))
    return va, pred


def cargar(db_textos):
    import persona3_texto
    persona3_texto.CAPTURAS_HIST = Path(db_textos).resolve()
    ids_excl = [l.strip() for l in open(EXCLUIDAS) if l.strip()]
    comunes = cargar_entrenamiento('completado_paso1_corregido')
    datos = armar(CSV_FINAL, comunes)
    return comunes, datos, ids_excl


def t_corregido(d, n_tr, n_va):
    """t-test de Nadeau y Bengio (2003) para CV repetida: corrige la varianza porque los
    conjuntos de entrenamiento se solapan entre folds."""
    k = len(d)
    var = np.var(d, ddof=1) * (1 / k + n_va / n_tr)
    t = np.mean(d) / np.sqrt(var)
    return t, 2 * stats.t.sf(abs(t), k - 1)


def comparar(o):
    comunes, datos, ids_excl = cargar(o.db_textos)
    n = len(comunes); y = datos.price_usd.to_numpy(); X, _ = X_y(datos)
    extras = np.arange(n, len(datos)); excl = np.isin(datos.index.to_numpy(), ids_excl)
    ok = ~excl[:n]
    filas, trabajos, claves = [], [], []
    for r in range(o.repeticiones):
        cv = GroupKFold(n_splits=o.folds, shuffle=True, random_state=SEED + r)
        for k, (tr, va) in enumerate(cv.split(comunes, groups=comunes.cv_group)):
            tr = np.setdiff1d(np.r_[tr, extras], np.where(excl)[0])   # las nuevas solo entrenan
            va = va[ok[va]]                                           # se valida solo con viviendas reales
            trabajos.append((datos, X, y, tr, va)); claves.append((r, k, len(tr)))
    with ProcessPoolExecutor(o.procesos) as pool:
        for (r, k, ntr), (va, pred) in zip(claves, pool.map(ajustar_y_predecir, trabajos)):
            for nombre, p in pred.items():
                filas.append({'repeticion': r, 'fold': k, 'modelo': nombre, 'n_train': ntr,
                              'n_val': len(va), **metricas(y[va], p)})
            print(f'rep {r} fold {k}: ' + '  '.join(f'{m} {metricas(y[va], p)["MAPE"]:.2f}'
                                                   for m, p in pred.items()), flush=True)
    res = pd.DataFrame(filas)
    SALIDA.mkdir(parents=True, exist_ok=True)
    res.to_csv(SALIDA / 'cv_metricas_por_fold.csv', index=False)
    resumen = res.groupby('modelo')[['MAPE', 'MdAPE', 'MAE', 'RMSE', 'R2', 'dentro_10', 'dentro_20']].agg(['mean', 'std'])
    resumen.to_csv(SALIDA / 'cv_resumen.csv')
    print(resumen.round(3).to_string())

    pruebas = []
    ancho = res.pivot_table(index=['repeticion', 'fold'], columns='modelo', values=['MAPE', 'MAE'])
    n_tr, n_va = res.n_train.mean(), res.n_val.mean()
    for rival in ('ridge', 'lightgbm'):
        for metrica in ('MAPE', 'MAE'):
            d = (ancho[metrica]['final'] - ancho[metrica][rival]).to_numpy()
            w = stats.wilcoxon(d)
            t, p_t = t_corregido(d, n_tr, n_va)
            pruebas.append({'comparacion': f'final vs {rival}', 'metrica': metrica, 'pares': len(d),
                            'diferencia_media': d.mean(), 'diferencia_mediana': np.median(d),
                            'folds_final_mejor': int((d < 0).sum()),
                            'wilcoxon_W': w.statistic, 'wilcoxon_p': w.pvalue,
                            't_corregido': t, 't_corregido_p': p_t})
    pruebas = pd.DataFrame(pruebas)
    pruebas.to_csv(SALIDA / 'comparacion_estadistica.csv', index=False)
    print(pruebas.round(5).to_string())


def prueba(o):
    comunes, datos, ids_excl = cargar(o.db_textos)
    test = pd.read_csv(CSV_FINAL).set_index('property_id')
    test = test.loc[test.split.eq('test'), datos.columns]
    todo = pd.concat([datos, test])
    y = todo.price_usd.to_numpy(); X, _ = X_y(todo)
    tr = np.arange(len(datos))
    tr = tr[~np.isin(datos.index.to_numpy(), ids_excl)]          # sin las 14 excluidas
    va = np.arange(len(datos), len(todo))
    _, pred = ajustar_y_predecir((todo, X, y, tr, va))
    SALIDA.mkdir(parents=True, exist_ok=True)
    yt = y[va]
    met = {m: metricas(yt, p) for m, p in pred.items()}
    tipo = todo.property_type.to_numpy()[va]
    for t in ('casa', 'departamento'):
        met[f'final_{t}'] = metricas(yt[tipo == t], pred['final'][tipo == t])
    info = {'n_train': int(len(tr)), 'n_test': int(len(va)),
            'nota': 'Evaluación única del modelo final en la prueba (11/12/2026). Esta prueba ya se '
                    'había consultado una vez el 2/12/2026 con el modelo anterior del equipo.',
            'metricas': met}
    (SALIDA / 'metricas_prueba.json').write_text(json.dumps(info, indent=2, ensure_ascii=False))
    # predicciones agregadas sin identificadores (los ids no se versionan)
    pd.DataFrame({'tipo': tipo, 'sector': todo.sector_normalized.to_numpy()[va], 'precio_real': yt,
                  **{f'pred_{m}': p for m, p in pred.items()}}).to_csv(o.predicciones, index=False)
    print(json.dumps(info, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('modo', choices=['comparar', 'prueba'])
    ap.add_argument('--db_textos', default=str(DB_TEXTOS))
    ap.add_argument('--repeticiones', type=int, default=10)
    ap.add_argument('--folds', type=int, default=10)
    ap.add_argument('--procesos', type=int, default=4)
    ap.add_argument('--predicciones', default=str(ROOT / 'modelado/resultados/privado/predicciones_prueba.csv'))
    o = ap.parse_args()
    comparar(o) if o.modo == 'comparar' else prueba(o)
