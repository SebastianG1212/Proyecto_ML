"""Construye y ejecuta el notebook de Persona 1 y 2 con las cifras reales de resultados/.

Uso (desde la raíz):  python persona1_2/src/construir_notebook.py
Genera persona1_2/notebooks/Persona1_2_Norte_Quito.ipynb ya ejecutado.

# Nota sobre uso de IA (guía del curso): redactado con ayuda de Claude (Anthropic).
# Prompt: "Genera un notebook en español que documente Persona 1 y Persona 2 leyendo las
# tablas y figuras guardadas, con interpretaciones basadas en las cifras reales".
"""
from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf
import pandas as pd
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[2]
P12 = ROOT / "persona1_2"
T = P12 / "resultados/tablas"


def f(x, d=1):
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def main():
    meta = json.loads((T / "p1_metadatos.json").read_text())
    meta_b = json.loads((T / "p1b_metadatos.json").read_text())
    diag = pd.read_csv(T / "p2_diagnostico_ajuste_resumen.csv", index_col=0)
    stk = pd.read_csv(T / "p2_stacking_alcance_resumen.csv", index_col=0)
    cfg = json.loads((P12 / "resultados/modelo_persona2_config.json").read_text())
    res = pd.read_csv(T / "p2_resumen_cv.csv", index_col=0)
    ant = pd.read_csv(T / "p2_metricas_modelo_anterior_mismos_folds.csv")
    mej = pd.read_csv(T / "p2_mejoras_resumen.csv", index_col=0)
    alc = pd.read_csv(T / "p2_alcance_reducido_resumen.csv")
    lc = pd.read_csv(T / "p2_curva_aprendizaje.csv")
    disp = pd.read_csv(T / "p2_dispersion_comparables_train.csv", index_col=0)
    el = cfg["modelo_elegido"]
    m_el, m_b = res.loc[el], res.loc["Baseline_mediana"]
    m_ant = ant.drop(columns=["modelo", "repeticion", "fold", "n_val"]).mean()
    mej_best = mej.MAPE.min()
    alc_best = alc.loc[alc.MAPE.idxmin()]

    nb = nbf.v4.new_notebook()
    C = nb.cells
    md = lambda s: C.append(nbf.v4.new_markdown_cell(s))  # noqa: E731
    code = lambda s: C.append(nbf.v4.new_code_cell(s))  # noqa: E731

    md(f"""# Precio de oferta de vivienda en el Norte de Quito: Persona 1 y Persona 2

**Proyecto ML · USFQ · período 202610.** Responsable de Persona 1 y 2: Pamela Barbosa. Persona 3 (segunda técnica, comparación estadística y evaluación final): compañero de equipo.

**Pregunta.** ¿Qué precio total en USD anuncia el vendedor de una casa o un departamento en venta en el Norte de Quito? El modelo estima el **precio de oferta**. El precio de cierre puede ser menor, y esa diferencia no se puede medir con anuncios.

**Qué contiene este notebook.** (1) La validación del dataset (Persona 1). (2) La partición y los folds compartidos, el EDA, el t-SNE, el pipeline con selección filter, el baseline de la mediana, el primer modelo (Ridge), su optimización, la curva de aprendizaje y el diagnóstico de errores (Persona 2). (3) La entrega a Persona 3. **El conjunto de prueba no se usa aquí.**

Entorno donde se ejecutó: Linux x86-64, Python 3.13, scikit-learn 1.9.1, pandas 3.1.2. No se ha verificado en Colab (ver la celda de configuración).""")

    code("""# Configuración. En Colab: clone el repositorio privado (ver README raíz) y cambie RAIZ.
import sys, json, os
from pathlib import Path
import pandas as pd
from IPython.display import Image, display, Markdown
RAIZ = Path.cwd()
while not (RAIZ / "persona1_2").exists() and RAIZ != RAIZ.parent:
    RAIZ = RAIZ.parent
sys.path.insert(0, str(RAIZ / "persona1_2" / "src"))
os.chdir(RAIZ)
T = RAIZ / "persona1_2/resultados/tablas"; F = RAIZ / "persona1_2/resultados/figuras"
pd.set_option("display.max_columns", 30); pd.set_option("display.width", 200)
# RECALCULAR=True vuelve a ejecutar los scripts (≈ 30 min en 4 núcleos CPU).
# Con False se leen los resultados que guardaron esos mismos scripts.
RECALCULAR = False
print(RAIZ)""")

    code("""if RECALCULAR:
    import subprocess
    for s in ["persona1_validacion", "eda", "persona2_modelado", "reproducir_modelo_anterior",
              "persona2_mejoras", "persona2_alcance_reducido", "persona2_dispersion_comparables",
              "verificar_entrega_persona3"]:
        subprocess.run([sys.executable, f"persona1_2/src/{s}.py"], check=True,
                       env={**os.environ, "RECALCULAR": "1", "PYTHONWARNINGS": "ignore"})""")

    # ------------------------------------------------------------------ Persona 1
    md(f"""## 1. Persona 1: construcción y calidad del dataset

**Base recibida.** Es el maestro sellado del 30 nov (`data/training/2026-11-30-remediado/viviendas_limpias.csv`): {meta['filas_entrada']} viviendas, SHA-256 `{meta['sha256_entrada'][:16]}…`, idéntico al CSV adjunto. **Scraping:** el grupo usó su propio scraper (`quito_scraper/`), con capturas del 21, 25 y 30 nov guardadas en SQLite. Las corridas del 30 nov registran `robots_policy=ignore`, y eso es una limitación que hay que declarar. La procedencia por fuente y la zona están en `persona1_2/docs/persona1_dataset.md`.

**Reglas de esta versión** (deterministas, sin usar el precio ni residuos): se anulan 5 campos físicamente imposibles, se recupera el área construida desde el texto del anuncio en {meta.get('construccion_recuperada_desde_texto', 0)} viviendas, se extraen 32 indicadores del texto y se revisan duplicados con URL distinta.""")
    code("""display(pd.read_csv(T / "p1_conteos_por_filtro_y_fuente.csv"))
display(pd.read_csv(T / "p1_pares_duplicados_candidatos.csv")[["fuente_a","fuente_b","sector_a","sector_b","split_a","split_b","conflictos","dictamen_equipo_30nov","clasificacion","decision"]])""")
    md(f"""**Resultado:** **{meta['filas_salida']} inmuebles únicos**, {meta['train']} de entrenamiento y {meta['test']} de prueba (la prueba quedó intacta). La diferencia con la base anterior es de −4 viviendas de entrenamiento: 3 duplicados probables entre portales y 1 posible duplicado de una vivienda de prueba, del que se retiró la copia de entrenamiento. Dos pares que el equipo ya había dictaminado como "distintos" se respetaron. Los 9 pares ambiguos comparten `cv_group`, así que nunca quedan separados entre folds.

**Datos nuevos (versión {meta_b['version']}).** El 7 dic se capturaron 600 fichas nuevas de Geo (robots respetados, ~3 s entre solicitudes, sin bloqueos). Tras la misma limpieza (validador territorial, recapturas, historial de exclusiones y deduplicación por características contra toda la base, incluida la prueba) quedaron **{meta_b['nuevas_admitidas']} viviendas nuevas** ({meta_b['nuevas_por_tipo']['departamento']} departamentos y {meta_b['nuevas_por_tipo']['casa']} casas), todas en entrenamiento. **Dataset final: {meta_b['filas_salida']} viviendas, {meta_b['train']} de entrenamiento y {meta_b['test']} de prueba.**""")
    code("""display(pd.read_csv(T / "p1b_conteos_incorporacion_geo.csv"))""")
    code("""display(pd.read_csv(T / "p1_cobertura_sector_tipo.csv"))
falt = pd.read_csv(T / "p1_faltantes.csv", index_col=0)
display(falt[falt.pct_faltante > 0].sort_values("pct_faltante", ascending=False).head(20))""")

    # ------------------------------------------------------------------ Persona 2
    md(f"""## 2. Persona 2: partición, folds y prevención de fuga

- **Prueba:** se conservan las 186 viviendas históricas. **Ya se consultaron una vez**, el 2 dic (`resultados/modelo_2026-11-30/test_usado.flag`), así que cualquier métrica nueva sobre prueba es una **segunda evaluación** y debe presentarse como tal.
- **Entrenamiento:** {meta_b['train']} viviendas. **Repeated group k-fold 10×10** (semilla {cfg['semilla']}): los grupos `cv_group` se barajan con la semilla SEED+r y se reparten en 10 folds. Los folds se pueden regenerar con `protocolo.generar_folds` y se verificó que coinciden byte a byte con los guardados.
- **Sin fuga:** imputación, escalado, codificación, selección filter y Ridge viven dentro de un `Pipeline`, que se ajusta solo con el fold de entrenamiento. El precio, el precio por m², la URL, los identificadores, la fuente, `split` y `cv_group` quedan **fuera** de X (`protocolo.EXCLUIDAS`, con un `assert`).""")
    code("""from protocolo import PREDICTORES, EXCLUIDAS
print(len(PREDICTORES), "predictores:", PREDICTORES)
print("Excluidas de X:", EXCLUIDAS)""")

    md("## 3. Análisis exploratorio (solo entrenamiento)")
    code("""display(pd.read_csv(T / "eda_asimetria_precio.csv", index_col=0))
display(Image(F / "eda_distribucion_precio.png"))""")
    asim = pd.read_csv(T / "eda_asimetria_precio.csv", index_col=0)
    md(f"""El precio tiene una asimetría de {f(asim.iloc[0,0],2)} en USD y de {f(asim.iloc[1,0],2)} en logaritmo. Una cola de viviendas de lujo (hasta USD 4 millones) dominaría un ajuste en USD, y eso justifica modelar **log(precio)**.""")
    code("""display(Image(F / "eda_precio_vs_superficie.png")); display(pd.read_csv(T / "eda_correlacion_precio_area.csv"))""")
    corr = pd.read_csv(T / "eda_correlacion_precio_area.csv")
    md(f"""En escala log-log, el precio crece de forma casi lineal con la superficie (Pearson en log = {f(corr.pearson_log[0],2)}). Por eso se usa **log(superficie)** como predictor: un modelo lineal en m² sin transformar extrapola mal, y al deshacer el logaritmo del objetivo la predicción explota.""")
    code("""display(pd.read_csv(T / "eda_precio_por_sector.csv")); display(Image(F / "eda_precio_por_sector.png"))""")
    sec = pd.read_csv(T / "eda_precio_por_sector.csv")
    md(f"""La mediana del precio va de USD {f(sec.mediana_precio.min(),0)} ({sec.sector_normalized.iloc[0]}) a USD {f(sec.mediana_precio.max(),0)} ({sec.sector_normalized.iloc[-1]}). Parte de esa diferencia se debe a la mezcla de tipos (por ejemplo, el % de casas por sector) y no solo a la ubicación. El USD/m² aparece solo como descripción y **no** es predictor, porque se calcula con el objetivo.""")
    code("""display(Image(F / "eda_faltantes_por_tipo.png"))
display(pd.read_csv(T / "eda_faltantes_por_tipo.csv", index_col=0).loc[["construction_m2","land_m2","age_years","full_bathrooms","latitude","parking_spaces"]])""")
    md("""La disponibilidad del área construida y de otros campos depende del portal y del tipo de inmueble. En Geo falta el área construida en ~74 % de los anuncios y en Plusvalía en ~1 %. Por eso el pipeline añade **indicadores de faltante** y el diagnóstico separa los errores según el origen de la superficie. Los atípicos se reportan (`eda_atipicos.csv`), pero **no se eliminan**.""")

    md("## 4. Visualización t-SNE")
    code("""display(Image(F / "p2_tsne_rangos_precio.png"))""")
    md(f"""El t-SNE (perplexity=30, init=PCA, semilla 202610) proyecta en 2D las variables ya preparadas de las {meta_b['train']} viviendas de entrenamiento, coloreadas por quintil de precio. Se distinguen dos grandes regiones, que corresponden sobre todo a casas y departamentos y a la disponibilidad de campos según el portal. Dentro de cada región los quintiles se mezclan, con una tendencia a que los caros (Q5) se agrupen en ciertas zonas. **t-SNE es exploratorio:** conserva vecindades locales, pero las distancias entre grupos y el tamaño de los grupos no tienen significado, y depende de la perplexity y de la semilla. Que aparezcan grupos no demuestra capacidad predictiva. Esa capacidad solo la mide la validación cruzada.""")

    md(f"""## 5. Pipeline, selección filter, baseline y primer modelo

`Pipeline = [ColumnTransformer(imputación mediana + indicador → log1p de superficies y alícuota → StandardScaler; amenidades e indicadores de texto 0/1; one-hot de tipo, sector, parroquia, estado y origen del área) → VarianceThreshold(0) → SelectKBest(f_regression, k) → Ridge(alpha)]`, envuelto en `TransformedTargetRegressor(log, exp)`. Las métricas se calculan **en USD**.

**¿Por qué Ridge?** Con unas 100 columnas correlacionadas (superficies, distancias, dummies) y ~880 viviendas por ajuste, la penalización L2 estabiliza los coeficientes. Además es interpretable y contrasta bien con una técnica no lineal (Random Forest) para Persona 3. El modelo anterior del equipo también era Ridge.

**Baseline:** `DummyRegressor(strategy="median")` con la mediana del fold de entrenamiento, evaluado en los mismos 100 folds.

Se optimizaron 5 variantes con `GridSearchCV` sobre los 100 folds (alpha ∈ 10⁻²…10³ × k ∈ {{10, 20, 30, 45, 60, todas}}). El criterio fue el MAPE medio de validación, con la **regla de un error estándar** para elegir la variante más simple dentro de 1 EE del mejor.""")
    code("""r = pd.read_csv(T / "p2_resumen_cv.csv", index_col=0)
display(r[[c for c in r.columns if c.endswith("_mean") or c == "MAPE_std"]].round(2))
print(json.dumps(json.load(open(RAIZ/"persona1_2/resultados/modelo_persona2_config.json"))["configuraciones"], indent=1))""")
    md(f"""**Modelo elegido: `{el}`** (alpha = {f(cfg['configuraciones'][el]['alpha'],1)}, k = {cfg['configuraciones'][el]['k']}). MAPE de validación de **{f(m_el.MAPE_mean,2)} %** (DE entre folds {f(m_el.MAPE_std,2)}), MAE de USD {f(m_el.MAE_mean,0)}, RMSE de USD {f(m_el.RMSE_mean,0)} y R² de {f(m_el.R2_mean,3)}. El {f(m_el.dentro_5_mean,1)} % de las viviendas queda dentro de ±5 %, el {f(m_el.dentro_10_mean,1)} % dentro de ±10 % y el {f(m_el.dentro_20_mean,1)} % dentro de ±20 %.

- Pasar a log(precio) **sin** log de superficies no mejora el resultado (28,2 % frente a 28,4 %) y produce un R² negativo en algunos folds: al aplicar exp a una predicción lineal en m² sin transformar, las casas muy grandes explotan. **Esa fue una causa concreta del error del modelo anterior**, que además recortaba las predicciones al rango de entrenamiento.
- Agregar el **log de las superficies** baja el MAPE en ~7,5 puntos porcentuales: es la mejora principal.
- El **filtro** SelectKBest se optimizó dentro del pipeline, y la CV prefirió conservar todas las columnas (k=todas). Con k=10, el MAPE sube unos 3 pp. El modelo anterior usaba k=16 sobre el precio en USD.
- Los **indicadores de texto** aportan ~0,3 pp y quedan dentro del pipeline como *feature extraction* sobre datos no estructurados.""")
    code("""display(Image(F / "p2_optimizacion_hiperparametros.png"))""")
    md("""**Gráfica de optimización.** A la izquierda, MAPE frente a alpha (escala log) con k=todas: la curva azul es el error dentro del fold de entrenamiento y la roja el error en el fold excluido (media ± 1 DE sobre 100 folds). Con alpha pequeño, la brecha entre ambas es la mayor (algo de sobreajuste). Con alpha grande ambas suben (subajuste). El mínimo de validación está en alpha ≈ 31,6. A la derecha, MAPE frente a k con ese alpha: retener menos variables empeora la validación de forma monótona.""")
    code("""display(Image(F / "p2_curva_aprendizaje.png")); display(pd.read_csv(T / "p2_curva_aprendizaje.csv").round(2))""")
    md(f"""**Curva de aprendizaje** (eje x: viviendas de entrenamiento por fold; eje y: MAPE; media ± DE en 10×10). El error de validación baja de {f(lc.MAPE_val.iloc[0],1)} % con {lc.n_entrenamiento.iloc[0]} viviendas a {f(lc.MAPE_val.iloc[-1],1)} % con {lc.n_entrenamiento.iloc[-1]}, y desde unas 450 viviendas cambia menos de 1 pp. El error de entrenamiento **sube** de {f(lc.MAPE_train.iloc[0],1)} % a {f(lc.MAPE_train.iloc[-1],1)} %. Las dos curvas convergen cerca del 20 %, muy por encima de la meta del 5 %: **el límite está en la información de las variables, no en el número de filas**.""")

    md(f"""## 6. Diagnóstico del error y mejoras

**Comparación emparejada con el modelo anterior.** El modelo congelado del equipo (`ridge-fa1bf7e41110`) se reprodujo **con su propio código** (`scripts/modelo_quito.py`) en los mismos 100 folds. Obtuvo un MAPE de {f(m_ant.MAPE,2)} % (en su CV 2×5 original había obtenido 28,13 %, así que la reproducción es fiel), un MAE de USD {f(m_ant.MAE,0)} y un {f(m_ant.dentro_5,1)} % de viviendas dentro de ±5 %. El primer modelo nuevo reduce el MAPE en **{f(m_ant.MAPE - m_el.MAPE_mean,1)} pp** frente al anterior y en **{f(m_b.MAPE_mean - m_el.MAPE_mean,1)} pp** frente a la mediana. (La prueba estadística formal entre técnicas le corresponde a Persona 3.)

Causas del error anterior que **sí** se confirmaron: superficies lineales con objetivo en log, filtro de solo 16 variables puntuado sobre el precio en USD y recorte de las predicciones. Causas que se **descartaron**: la conversión del MAPE (sklearn devuelve una fracción y ya se multiplicaba por 100), la transformación inversa (exp/expm1 coherentes) y la alineación filas-predicciones (se verifica por `property_id`).""")
    code("""seg = pd.read_csv(T / "p2_diagnostico_segmentos.csv"); display(seg[seg.segmento.isin(["rango_precio","property_type","area_principal_origen","coordenadas","source"])])""")
    md("""**Dónde falla** (predicciones fuera de fold, n = viviendas): (1) en los **extremos de precio**, donde sobreestima el quintil más barato (+18 % de sesgo medio) y subestima el más caro (−10 %); es la regresión a la media típica cuando faltan variables de calidad, acabados o vista. (2) En las **casas** (MAPE de ~23 % frente a ~19 % en departamentos), por la falta de área de terreno (93 %). (3) En las viviendas cuya superficie viene del campo **"total" del portal** (~25 % frente a ~19 % con área construida). (4) En los portales con pocos anuncios (Doomos, Pichincha y Virtux, con n ≤ 15).""")
    code("""display(pd.read_csv(T / "p2_mejoras_resumen.csv", index_col=0).round(2))""")
    md(f"""**Mejoras probadas en los mismos 100 folds** (todas dentro del fold de entrenamiento): codificación objetivo de sector y parroquia, precio por m² de las 8 viviendas vecinas de entrenamiento (leave-one-out), un modelo por tipo, data augmentation y alcance por superficie. La mejor combinación logra {f(mej_best,2)} %, menos de 0,5 pp de ganancia, que cae dentro de 1 EE. Por parsimonia no se adoptó. El **data augmentation empeora** el resultado (las copias con ruido no aportan información nueva). Excluir el 2 % de superficies extremas (regla de entrada) deja ~19,5 %. Una exclusión que además usa el USD/m² (que depende del precio y no se puede aplicar a anuncios nuevos) llega a ~18,9 %. Un modelo no lineal (HistGradientBoosting con las mismas variables) da {f(mej.loc[mej.index.str.startswith('D1')].MAPE.iloc[0],1)} %.""")
    code("""display(pd.read_csv(T / "p2_alcance_reducido_resumen.csv"))""")
    md(f"""**Alcances reducidos declarados de antemano** (definidos solo con variables de entrada): el mejor es «{alc_best.alcance}», con un MAPE de {f(alc_best.MAPE,2)} % y {int(alc_best.n_train)} viviendas ({f(alc_best.pct_del_train,1)} % del entrenamiento). Reducir el alcance limita las conclusiones a ese subconjunto.

**¿Qué evidencia tenemos sobre la meta del 5 % (o del 10 %)?** Dentro del entrenamiento, dos viviendas del **mismo sector, tipo y número de dormitorios, con superficie a menos de 5 %**, difieren en su precio anunciado en un **{f(disp.loc['mediana_dif_pct','valor'],1)} % de mediana** ({int(disp.loc['n_pares','valor'])} pares). Solo el {f(disp.loc['pct_pares_dif_5','valor'],1)} % de esos pares difiere ≤ 5 % y el {f(disp.loc['pct_pares_dif_10','valor'],1)} % ≤ 10 %. Ningún modelo que use solo estas variables puede separar esas viviendas. Bajar de 10 % exigiría información que los portales no publican de forma estructurada: estado y acabados, piso y vista, terreno de las casas, ubicación exacta de todas las unidades, o un precio de cierre en vez del de oferta.""")

    md(f"""### 6.1 ¿Underfitting u overfitting?

Para cada modelo se compara el MAPE **de entrenamiento** (se ajusta y se predice sobre el mismo fold de entrenamiento) con el **de validación** (fold excluido). Los hiperparámetros de cada familia se eligieron solo con las repeticiones 0-1 (20 folds) y la tabla se calcula en las repeticiones 2-9 (80 folds), que no intervinieron en la elección. La prueba no se usa.""")
    code("""display(pd.read_csv(T / "p2_diagnostico_ajuste_resumen.csv", index_col=0)[["MAPE_train","MAPE_val","MAPE_val_sd","brecha_pp","R2_train","R2_val","MAE_val","dentro_5_val","dentro_10_val","lectura"]].round(2))""")
    r1, rf_, gb, st = (diag.loc[diag.index.str.startswith(k)].iloc[0] for k in ("M1_", "M4_", "M6_", "M7_"))
    md(f"""**Lectura.** El Ridge elegido tiene {f(r1.MAPE_train,1)} % en entrenamiento y {f(r1.MAPE_val,1)} % en validación: brecha pequeña con error alto, es decir, **sesgo alto (underfitting)**. Para atacarlo subimos la flexibilidad. Random Forest ({f(rf_.MAPE_train,1)} % frente a {f(rf_.MAPE_val,1)} %) y LightGBM con pérdida L1 en log ({f(gb.MAPE_train,1)} % frente a {f(gb.MAPE_val,1)} %) bajan mucho el error de entrenamiento, pero casi nada el de validación: pasan a **varianza alta (overfitting)**, es decir, memorizan ruido. Regularizar y promediar Ridge, RF y LightGBM (stacking con pesos iguales, sin ajustar con validación) cierra la brecha a {f(st.brecha_pp,1)} pp y logra el mejor MAPE de validación: **{f(st.MAPE_val,2)} %**. La normalización Yeo-Johnson de las superficies, en lugar de log, empeora ligeramente el resultado.

En los alcances reducidos el stacking no mejora al Ridge (A5: {f(stk.MAPE_val.iloc[-1] if 'MAPE_val' in stk else stk.val_MAPE.iloc[-1],2)} % frente a {f(alc_best.MAPE,2)} %), porque con menos de 300 viviendas los modelos de árboles tienen aún más varianza.

**Conclusión:** ni más flexibilidad ni más regularización bajan de ~19 %. El error que queda no es del modelo, sino de la parte del precio de oferta que nuestras variables no explican (ver la dispersión entre comparables en la sección anterior). La segunda técnica de Persona 3 puede partir de estos LightGBM y RF ya optimizados.""")

    md("""### 6.2 Ronda 2: texto completo, precio por m² y nuevo stacking

Mismo protocolo (búsqueda en repeticiones 0-1, evaluación en 2-9). El texto completo de cada anuncio se convierte en **TF-IDF** (palabras y bigramas, `min_df=5`) **dentro del pipeline**, después de **eliminar todas las cifras y símbolos de moneda**, para que el precio escrito en la descripción no se filtre. El texto no se versiona (`resultados/privado/`).""")
    code("""display(pd.read_csv(T / "p2_ronda2_resumen.csv", index_col=0).round(2))""")
    r2 = pd.read_csv(T / "p2_ronda2_resumen.csv", index_col=0)
    best2 = r2.loc[r2.MAPE_val.idxmin()]
    t1 = r2.loc[r2.index.str.startswith("T1")].iloc[0]
    md(f"""**Lectura.** El TF-IDF baja el Ridge de {f(diag.loc[diag.index.str.startswith('M2_')].MAPE_val.iloc[0],2)} % a {f(t1.MAPE_val,2)} %: el texto sí trae algo de la información de calidad que falta en las columnas. Modelar log(precio/m²) y multiplicar por la superficie **empeora** los árboles (más varianza entre folds). El mejor modelo es **«{best2.name}»**, con un MAPE de validación de **{f(best2.MAPE_val,2)} %** (entrenamiento {f(best2.MAPE_train,2)} %), MAE de USD {f(best2.MAE_val,0)}, R² de {f(best2.R2_val,3)} y {f(best2.dentro_5_val,1)} % dentro de ±5 %.""")
    code("""display(pd.read_csv(T / "p2_ronda2_segmentos.csv"))""")
    md("""**Dónde falla el mejor modelo** (predicciones fuera de fold de la repetición 2). El error se concentra en los **extremos de precio**: sobreestima el quintil más barato (+18 % de sesgo) y subestima el más caro (−12 %). Es la regresión a la media que aparece cuando faltan variables de calidad. También falla más cuando la superficie viene del campo "total" del portal (21,9 % frente a 17,5 % con área construida) y en los portales con muy pocos anuncios. La falta de coordenadas **no** empeora el error. Ninguna de estas causas se corrige quitando viviendas sin violar las reglas: haría falta capturar mejores variables.""")

    md("""### 6.3 Ronda 3: unidades, reglas de coherencia y datos artificiales

**Auditoría de unidades** (solo entrenamiento): no hay superficies en pies² (el máximo de m² por dormitorio es coherente con casas con terreno) ni precios en miles (mínimo USD 29.000). En los 123 anuncios cuyo texto menciona un precio, 120 coinciden con `price_usd` a ±10 %. Las casas cuya superficie viene del campo "total" del portal tienen un USD/m² más bajo (573 frente a 700) porque ese campo suele incluir terreno.

**Reglas de coherencia** (solo variables de entrada, dentro del pipeline): departamentos con ≥ 5 dormitorios y < 130 m² → dormitorios faltante (6 casos); superficie "total" con > 250 m² por dormitorio → se trata como terreno y la superficie principal queda faltante (3 casos).

**Datos artificiales (SMOTER), con el permiso del profesor.** Las filas sintéticas se generan **solo dentro del fold de entrenamiento**, interpolando una vivienda real con uno de sus 5 vecinos reales del mismo tipo (superficies, conteos, coordenadas y log(precio) con el mismo λ ~ U(0,1); categorías y texto de la vivienda semilla). La proporción es de 0,25 o 0,5 sintéticas por cada real, es decir, como máximo 1 de cada 3 filas de ajuste. Las sintéticas no sirven de referencia para el precio de los vecinos. **La validación se mide solo con viviendas reales**: medir sobre filas sintéticas inflaría la cifra y no sería válido.""")
    code("""display(pd.read_csv(T / "p2_ronda3_busqueda.csv")); display(pd.read_csv(T / "p2_ronda3_resumen.csv", index_col=0).round(2))""")
    r3 = pd.read_csv(T / "p2_ronda3_resumen.csv", index_col=0)
    md(f"""**Lectura.** Las reglas de coherencia dejan el stacking en **{f(r3.MAPE_val.min(),2)} %** (frente a {f(r3.MAPE_val.iloc[0],2)} %), una diferencia menor que la variación entre folds. SMOTER no mejora: con 0,25 el stacking queda en {f(r3.MAPE_val.iloc[2],2)} %. Las filas interpoladas solo repiten la relación que el modelo ya aprendió de las viviendas reales; no aportan la información de calidad, acabados o vista que explica la dispersión del precio entre viviendas comparables. Por eso el modelo final no usa datos artificiales.""")

    md("""### 6.4 Ronda 4: Feature Extraction de calidad desde el texto

Con reglas fijas y un léxico en español (`persona1_2/src/calidad_texto.py`), iguales para todas las viviendas y definidas sin mirar el precio, se extraen del texto real de cada anuncio: **estado** (3 a estrenar, 2 remodelado o buen estado, 1 para remodelar; se completa con `property_condition`), **nivel de acabados** (3 lujo o alta gama, 2 buenos acabados, 1 básico), **vista** panorámica, **piso alto** (piso ≥ 6, último piso o penthouse), **número de amenidades premium** y **remodelación**. Si el texto no lo dice, queda faltante ("desconocido"): no se inventan valores. Además se leen del texto años de construcción, piso, baños y parqueaderos, y se usan solo para completar el campo estructurado cuando falta. Las cifras del texto nunca se usan para el precio.""")
    code("""display(pd.read_csv(T / "p2_ronda4_cobertura.csv")); display(pd.read_csv(T / "p2_ronda4_resumen.csv", index_col=0).round(2))""")
    r4 = pd.read_csv(T / "p2_ronda4_resumen.csv", index_col=0)
    el4 = r4[r4.elegida_por_rep01].iloc[0]
    md(f"""**Lectura.** El estado y los acabados solo aparecen en 20–25 % de los anuncios y el piso alto en 8 %. Completar baños (105 viviendas) y pisos (42) desde el texto deja el stacking en **{f(el4.MAPE_val,2)} %** (variante elegida con las repeticiones 0-1), frente a {f(r4.MAPE_val.iloc[0],2)} % sin variables nuevas. Las variables de calidad no aportan más, porque el TF-IDF ya contenía esas mismas palabras. **Es el mejor modelo legítimo obtenido.**""")

    md("""## 7. Entrega a Persona 3

Persona 3 recibe la versión exacta del dataset, el módulo `protocolo.py` (predictores, folds, métricas), la configuración elegida, las métricas por repetición y fold del baseline y de las 5 variantes de Ridge, y las predicciones fuera de fold. La celda siguiente es la prueba de humo: verifica la huella del dataset, regenera los folds y empareja 3 folds de un Random Forest de ejemplo con el Ridge. **No es un resultado del proyecto.** Las instrucciones completas están en `persona1_2/docs/entrega_persona3.md`.""")
    code("""import subprocess
print(subprocess.run([sys.executable, "persona1_2/src/verificar_entrega_persona3.py"], capture_output=True, text=True,
                     env={**os.environ, "PYTHONWARNINGS": "ignore"}).stdout)""")
    md("""## Referencias (IEEE)

[1] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.
[2] T. Hastie, R. Tibshirani y J. Friedman, *The Elements of Statistical Learning*, 2.ª ed. New York, NY, USA: Springer, 2009 (regularización Ridge y regla de un error estándar, §3.4 y §7.10).
[3] L. van der Maaten y G. Hinton, "Visualizing data using t-SNE," *J. Mach. Learn. Res.*, vol. 9, pp. 2579–2605, 2008.
[4] M. Wattenberg, F. Viégas e I. Johnson, "How to use t-SNE effectively," *Distill*, 2016. doi:10.23915/distill.00002.
[5] scikit-learn developers, "Common pitfalls and recommended practices: data leakage," scikit-learn 1.9 documentation. [En línea]. Disponible: https://scikit-learn.org/stable/common_pitfalls.html
[6] D. Micci-Barreca, "A preprocessing scheme for high-cardinality categorical attributes," *SIGKDD Explor.*, vol. 3, no. 1, pp. 27–32, 2001 (codificación objetivo).
[7] Código del equipo: `quito_scraper/`, `scripts/modelo_quito.py` y auditorías en `docs/`, repositorio privado SebastianG1212/Proyecto_ML, 2026.

**Uso de IA.** El código de `persona1_2/src/` se redactó con ayuda de Claude (Anthropic). Cada script incluye el prompt correspondiente como comentario en su encabezado, según la guía del curso.""")

    out = P12 / "notebooks/Persona1_2_Norte_Quito.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    ExecutePreprocessor(timeout=900, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT)}})
    nbf.write(nb, out)
    print("Notebook ejecutado:", out)


if __name__ == "__main__":
    main()
