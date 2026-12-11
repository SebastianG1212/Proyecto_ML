"""Prerregistro del experimento. Un plan ya sellado se verifica y conserva."""
from datetime import datetime, timezone
import os
import platform
import re
from scripts.validar_F0_modelo import OUT, SEED, json_bytes, literal_rule, publish, read_json, sha

CELLS = ["C01/C22","C02/C08/C19/C20","C07/C16","C05/C06","C07/C12","C10/C16","C11","C09/C20","C10","C08/C10","C17","C16","C19/C20/C21","C18/C21","C19","C18/C22","C05","C00/C22","README/C00","C05/README","C22","C00","C00/C04/C08","C23","C09/C15/C18/C21"]
EVID = ["notebook C01","folds_train.parquet","auditoria_rasgos.parquet","figuras/eda.png","bitacora_experimentos.parquet","auditoria_rasgos.parquet","figuras/tsne.png","predicciones_test.parquet","bitacora_experimentos.parquet","smoke.json","figuras/aprendizaje.png","comparacion_pareada.csv","test_usado.flag","figuras/residuos_test.png","figuras/importancia.png","notebook C22","embudo_fuentes.csv","notebooks/modelo_precios_quito.ipynb","README.md","embudo_reglas.csv","notebook C22","notebook C00","plan_F1.json","notebook C23","rondas.csv"]
def seal(root,a,spec):
    f=read_json(a/"fase0_resultados.json")
    assert f["G1"]
    rule=literal_rule(spec)
    assert sha(rule.encode())==f["T1"]["V10"]["observado"]["sha256"]
    dest=a/"plan_F1.json"
    if dest.exists():
        p=read_json(dest)
        digest=p.pop("sha256")
        assert sha(json_bytes(p))==digest and p["regla"]==rule and p["insumos"]==f["hashes"] and p["f0_sha"]==sha((a/"fase0_resultados.json").read_bytes())
        p["sha256"]=digest
        return p
    assert not any((a/s).exists() for s in ["smoke.json","bitacora_experimentos.parquet","test_usado.flag"])
    grid=[]
    def add(round_,family,k=16,hp=None,area="base",flags=True,impute="median",scale="log",loss="squared_error",duan=False):
        grid.append(dict(round=round_,family=family,k=k,hp=hp,area=area,flags=flags,impute=impute,scale=scale,loss=loss,duan=duan))
    for family,h in [("ridge",10),("forest",5)]:
        for k in [16,32]:
            for hp in ([10,100] if family=="ridge" else [5,2]):
                add(1,family,k,hp)
        for area in ["ninguna","casa","departamento","ambos"]:
            add(2,family,16,h,area)
        add(2,family,16,h,"ambos",impute="knn")
        for sc,loss,duan in [("usd","squared_error",False),("log","squared_error",True),
                             ("log","absolute_error" if family=="forest" else "huber",False)]:
            add(3,family,16,h,"heredada",scale=sc,loss=loss,duan=duan)
        add(3,family,16,h,"heredada")
        add(4,family,16,30 if family=="ridge" else 3,"heredada")
    def var(row):
        c,role=row["columna"],row["rol"]
        if not row["permiso"]: return "Objetivo en USD" if c=="price_usd" else "Fuera de X; solo custodia o auditoría."
        if c in ["unit_floor","floors","usable_area_m2","terrace_area_m2","patio_area_m2"]: return "Descartar en todas las recetas por >90 % NA."
        if role=="predictor bool.": return "Trivalente sí/no/no_mencionado; agrupación de niveles y varianza en fit."
        if role=="predictor cat.": return "Desconocido; one-hot con frecuencia mínima 3 en fit."
        if c=="land_m2": return "NA estructural en departamentos. Escala e imputación por fold."
        if c.startswith("dist_") or c in ["latitude","longitude"]: return "Imputar sin banderas individuales. R2 conserva latitud/longitud; bandera común opcional."
        return "Escala y mediana en fit; KNN-5 escalado en brazo de R2; presencia según receta."
    matrix={}
    lines=[l for l in spec.splitlines() if re.match(r'^\| R\d+',l)]
    for i,line in enumerate(lines,1):
        ids,phase,cells,description=line.split("|")[1:5]
        for item in ids.split(","):
            matrix[item.strip()] = dict(fase=phase.strip(),celdas=cells.strip(),criterio=description.strip(),evidencia=EVID[i-1])
    assert len(lines)==25 and all(f"R{i}" in matrix for i in range(1,26))
    p=dict(fecha_UTC=datetime.now(timezone.utc).isoformat(),seed=SEED,insumos=f["hashes"],f0_sha=sha((a/"fase0_resultados.json").read_bytes()),
           hardware=dict(cpu=platform.processor(),logicos=os.cpu_count(),sistema=platform.system(),hilos_utilizables=2),
           version="Especificación del grupo y contrato del corte; sin enunciado oficial adicional en este repositorio.",
           poblacion="Oferta total en USD, casa o departamento individual, norte de La Y; no estima el precio negociado ni sustituye avalúo.",
           datos=dict(train=982,test=186,comparables=f["T1"]["V16"]["observado"]["n"],registros_casi_duplicados=f["T1"]["V2"]["observado"]["cobertura_mascara"]),
           regla=rule,regla_sha=sha(rule.encode()),matriz=matrix,recetas={r["columna"]:var(r) for r in f["T1"]["V19"]["observado"]},
           modelos="Ridge mide relaciones aditivas regularizadas; bosque aprende umbrales e interacciones. HGB solo réplica histórica, mediana control. Sin mezcla ni modelos separados por tipo.",
           espacio=grid,bosque="64 árboles, profundidad 12, max_features=0.8, bootstrap/OOB, hp=min_samples_leaf. Reducción previa de árboles por tiempo en CPU.",
           historico="5 folds de primera repetición auxiliar o formal. Sin filtro supervisado ni ingeniería, mediana; RF 96 árboles leaf=2 y profundidad libre; HGB 100 iteraciones, lr=.1, 31 hojas, l2=0, early_stopping=False. Numéricas mediana y categóricas one-hot.",
           filtro="VarianceThreshold(0); SelectKBest f_regression sobre y USD; k efectivo=min(k,p); escala numérica compartida. Se rechaza ancho 0 o NaN.",
           derivadas="R2: construcción y relleno desde total por tipo, origen y construcción ausente cuando habilitados; m²/dormitorio positivo, baños estrictos, área efectiva × casa, latitud/longitud. Sin indicadores se retiran también origen y pin. Escasez y estructura se conservan en datos observados.",
           estabilidad="Todas las predicciones elegibles se limitan al intervalo de precios del ajuste de cada fold para impedir extrapolación numérica en colas. Duan con 3 folds internos reajustando pipeline completo sobre train interno; HuberRegressor epsilon=1.35 alpha=0.0001 max_iter=1500.",
           comparador="R12 usa familia obligatoria emparejada con la receta/k del ganador y mejor RMSE compatible por familia previamente probado. Si R3 robusta: emparejar L1 bosque con Huber lineal. Si falta pareja, se detiene. Sensibilidad idéntica en R1.",
           simplicidad="Dentro de un EE corregido del mejor: Ridge antes de bosque; base/menos ingeniería, mediana antes de KNN, sin Duan, pérdida cuadrática, menor k, RMSE. Modelo conjunto siempre. R2–4 compiten solo configuraciones de esa ronda.",
           heredada="R3 y R4 heredan el área de la referencia aceptada, con mediana, flags y k=16; en R4 objetivo log y pérdida cuadrática.",
           cv="RepeatedKFold 10×10 si cabe, si no 2×5, semilla fija. Smoke 160 estratificadas por tipo, dos configuraciones mixtas, 2×2. GridSearchCV multi-métrica, refit RMSE USD.",
           tiempo="Presupuesto 2700 s en CPU de dos núcleos (máximo F2.5 local 5400 s). Extrapolar (segundos smoke / 8 ajustes) × (982/160)^1.2 × J × (n_config + 16 equivalentes auxiliares) + 900 s para inferencia, importancia, figuras y F3. Si 100 folds exceden 2700, usar 10 folds totales. Antes de la siguiente ronda reservar 900 s y extrapolar del coste real de la anterior por configuración. Tiempo de cómputo sin pausas de autoría.",
           brecha="(MAPE_CV − MAPE_ref)/MAPE_CV; MAPE_ref de ajuste lineal, OOB válido bosque e interna HGB; ponderación por vivienda y repetición. Umbral 0,60. MAPE_CV=0 activa auditoría de plausibilidad primero.",
           parada="Meta dual <5 % después de auditoría si MAPE<8 %. Meseta tras dos mejoras consecutivas con ambas reducciones <0,5 pp o IC95 de la mejora pareada escogida incluye 0 (MAPE si mejora ≥0,5 o ninguna; si solo MdAPE mejora usar MdAPE). Informar ambos IC. Presupuesto, ronda 4 o brecha >0,60 detienen. Si R1 no admisible queda la mediana.",
           inferencia="RMSE lineal−bosque primario, MAE y MAPE secundarios, Holm sobre las tres métricas por separado para post y sensibilidad. t corregido Nadeau–Bengio con q=1/(k−1), gl=J−1, alfa bilateral .05; d_z y Wilcoxon descriptivo.",
           oof="1 predicción por vivienda/repetición. MAPE y MdAPE de APE medio por vivienda; MPE análogo. Coberturas por vivienda y por predicción repetida. RMSE selección media fold. V2 sensibilidad solo descriptiva.",
           diagnosticos="C12 misma Ridge R1 ganadora bajo regla común; flags on/off, ajuste lateral USD de residuos OOF internos 3 folds, media por portal × n/(n+10), portal nuevo cero. Sin uso del diagnóstico en selección. Relleno por tipo con iguales hiperparámetros. Permutación en validaciones de la primera repetición, >=30 por variable, bloque espacial conjunto y PDP de área con percentiles 5–95.",
           figuras="Procedencia, EDA, t-SNE train 15/30/50 con PCA 30, optimización, aprendizaje 20/40/60/80/100 %, evolución e IC corregidos, ECDF y segmentos, importancia/PDP, observados, residuos, histograma y QQ.",
           test="Una sola reserva exclusiva persistente anterior a abrir test. Dos predicciones en total, ambas sobre 186; guardar ordinal, y, modelo, baseline, tipo, portal, pin, construcción, quintil y máscara V2. IC95 bootstrap de viviendas pareado, sin estratificar, 5000 remuestras; segmentos con n<10 sin IC. Sin ajuste posterior.",
           cronologia="F0 → F1/G2 → C08 smoke → C09/F2 → C15 congelación → C16–19 contraste/interpretación → C20/F3 → C22/G3.")
    p["sha256"]=sha(json_bytes(p))
    publish(dest,json_bytes(p))
    return p
