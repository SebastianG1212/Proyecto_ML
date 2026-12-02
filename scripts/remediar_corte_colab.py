"""Construye y sella el corte observado sin ajustar ni evaluar modelos.

Encargo del 30 de noviembre: conciliar el corte anterior con las capturas
propias, cerrar las anomalías y entregar una partición reproducible para Colab.
"""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quito_scraper.common import config
from quito_scraper.remediation_collect import WORK_NAME
from quito_scraper.remediation_contract import SEED, contract, coverage, dictionary, master_frame, partition
from quito_scraper.remediation_evidence import BASE, CUT, GEO_JSONL, PHYSICAL, PLUS_CSV, PREVIOUS, baseline_paths, public_url, readonly
from quito_scraper.remediation_inventory import expected_input_rows, make_inventory, sql_records
from quito_scraper.remediation_reports import (
    acquisition_reports, git_report, input_reports, metrics, prior_group_review, reviewed_pairs,
)
from quito_scraper.training import sha256
from validar_corte_colab import validate_directory

AUDIT_DB = "auditoria/capturas_remediacion.sqlite3"


def jsonfile(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n", "utf-8")


def write_csv(path, frame):
    frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")


def previous_integrity(c):
    root = c["root"]
    path, frozen = baseline_paths(root)
    protected = {}
    for name in (BASE, PREVIOUS):
        cut = path.parent / name
        manifest = json.loads((cut / "manifest.json").read_text("utf-8"))
        for file, expected in manifest["outputs_sha256"].items():
            actual = sha256(cut / file)
            assert actual == expected, "CORTE_PREVIO_MODIFICADO: " + name + "/" + file
            protected[(cut / file).relative_to(root).as_posix()] = actual
        protected[(cut / "manifest.json").relative_to(root).as_posix()] = sha256(cut / "manifest.json")
    digest = sha256(frozen)
    previous = json.loads((path / "manifest.json").read_text("utf-8"))
    assert digest == previous["sqlite_sha256"], "SQLITE_HISTORICO_MODIFICADO"
    protected[frozen.relative_to(root).as_posix()] = digest
    return protected


def snapshot_database(live, destination):
    with closing(readonly(live)) as original, closing(sqlite3.connect(destination)) as copy:
        original.backup(copy)
        assert copy.execute("PRAGMA integrity_check").fetchone()[0] == "ok", "INTEGRIDAD_SQLITE"
        copy.execute("PRAGMA journal_mode=DELETE")


def artifact_manifest(c, stage, live, work, baseline, git):
    root = c["root"]
    code = sorted((root / "quito_scraper").glob("*.py")) + [
        root / "scripts" / name for name in ("auditar_corte_ml.py", "remediar_corte_colab.py", "validar_corte_colab.py")
    ]
    inputs = [
        root / PLUS_CSV, root / GEO_JSONL, root / "docs/auditoria_ml_2026-11-30.md",
        root / "config/la_y.geojson", root / "config/urban_parishes.geojson", root / "config/hitos_norte.yaml",
        root / "config/sectors.yaml", root / "config/sources.yaml", root / "config/scraping.yaml",
        root / "config/validation.yaml", root / "requirements-lock.txt",
    ]
    earlier = work / "codigo_adquisicion.json"
    return {
        "corte": CUT, "baseline": PREVIOUS, "seed": SEED, "acquisition_sqlite": AUDIT_DB,
        "acquisition_sha256": sha256(live),
        "split_map_sha256": sha256(stage / "split_map.csv"),
        "inputs_sha256": {**baseline, **{p.relative_to(root).as_posix(): sha256(p) for p in inputs}},
        "code_sha256": {p.relative_to(root).as_posix(): sha256(p) for p in code},
        "primer_codigo_adquisicion_sha256": json.loads(earlier.read_text("utf-8")) if earlier.is_file() else None,
        "outputs_sha256": {
            p.relative_to(stage).as_posix(): sha256(p) for p in sorted(stage.rglob("*"))
            if p.is_file() and p.name != "manifest.json"
        },
        "software": {"python": sys.version.split()[0], "pandas": pd.__version__, "sqlite": sqlite3.sqlite_version},
        "git": git,
    }


def report_summary(state, frame, cases, pairs, source, group, ledger, coverage_strata):
    pop = metrics(state, frame)
    counts = {}
    for label in ("plusvalia_990", "franja_sur", "parroquia_47", "renta", "terreno", "precio_bajo", "area_extrema"):
        selected = cases.loc[cases[label]]
        counts[label] = {
            "total": len(selected), "decision": selected.decision.value_counts().to_dict(),
            "motivos": selected.motivo.value_counts().to_dict(),
            "en_maestro": int(selected.property_id_maestro.notna().sum()),
            "parroquia_resuelta": int(selected.parish_verificada.notna().sum()),
            "fichas_recapturadas": int(selected.snapshot_id.notna().sum()),
            "precios_leidos": int(selected.precio_recapturado.notna().sum()),
            "precios_cambiados": int(selected.precio_cambio.eq(True).sum()),
        }
    hist = pairs.loc[pairs.historical_properties.fillna("").ne("")]
    counts["pares_auditoria_30"] = {
        "total": len(state["historic_screen"]), "espaciales": sum("historica_espacial" in ids for ids in state["historic_screen"].values()),
        "textuales": sum("historica_textual" in ids for ids in state["historic_screen"].values()),
        "decisiones": hist.decision.value_counts().to_dict(),
    }
    counts["reservas_previas"] = {
        k: {"total": len(v), "destino": v.decision.value_counts().to_dict()}
        for k, v in ledger.loc[ledger.origen.eq("origen_previo") & ledger.estado_anterior.isin(["reserva_duplicado_probable", "reserva"])].groupby("estado_anterior")
    }
    pop.update(
        casos=counts, fuentes=source.to_dict("records"),
        pares=pairs.decision.value_counts().to_dict(),
        grupo_previo_95={"miembros": len(group), "publicados": int(group.property_id_maestro.notna().sum()),
                        "grupos_nuevos": group.split_group_nuevo.nunique()},
        ledger={"filas": len(ledger), "origen": ledger.origen.value_counts().to_dict()},
        estratos=coverage_strata.to_dict("records"),
        plusvalia_cola=dict(Counter(r["status"] for r in state["queue"] if r["phase"] == "plusvalia_990")),
    )
    return pop


def method_report(stage, result, summary):
    prev, current = summary["previo"], summary["nuevo"]
    groups = summary["grupo_previo_95"]
    ledger = summary["ledger"]["filas"]
    state = result["veredicto"]
    (stage / "informe.md").write_text(
        f"# Remediación del dataset de Norte de Quito\n\n"
        f"**{state}**\n\n"
        f"El maestro reúne {current['filas']} viviendas verificadas. El corte anterior contenía {prev['filas']} filas, "
        f"incluidas las 63 de la franja sur. El inventario reproduce 636 precios norteños concordantes con captura propia. "
        f"El anexo separa las 63 filas históricas del sur. El ledger concilia {ledger} entradas. [Resumen cuantitativo](auditoria/resumen_ejecutivo.json)\n\n"
        "Se reexaminaron las fichas de las nueve fuentes con el agente del proyecto, una solicitud concurrente por dominio "
        "y un intervalo mínimo configurado de 2 segundos. SQLite registra las respuestas y los eventos que vinculan "
        "una redirección con su ficha canónica. La base sellada conserva "
        "atributos tipados, marcas de revisión, metadatos e identificadores. Las descripciones, contactos, fotos y HTML de las páginas "
        "quedaron fuera de los artefactos. [Embudo por fuente](auditoria/embudo_fuentes.csv) · [Corridas](auditoria/corridas.csv)\n\n"
        "La selección revisó la captura más reciente por identidad y contrastó procedencia, operación, precio y metrajes. "
        "Se admitieron parroquias completas al norte cuando la ficha daba evidencia inequívoca y faltaba un pin individual fiable. "
        "Los conflictos entre dos parroquias íntegramente al norte conservan la parroquia nula si persiste la ambigüedad. "
        "Las distancias se derivaron solo con pines individuales. [Casos prioritarios](auditoria/casos_prioritarios.csv)\n\n"
        "Se revisaron pares por identidad, proximidad, metraje y similitud textual. Los casos inciertos quedaron separados antes de partir. "
        "Los grupos de edificio requieren evidencia directa entre los miembros. "
        f"Del componente histórico de {groups['miembros']} viviendas, {groups['publicados']} quedan representadas en "
        f"{groups['grupos_nuevos']} grupos del nuevo corte. [Decisiones de pares](auditoria/pares_decisiones.csv) "
        "· [Componente histórico](auditoria/grupo_historico_95.csv)\n\n"
        "La asignación usa semilla 20261125, grupos completos y cuantiles de precio dentro de cada tipo de vivienda. "
        "Los grupos históricos elegibles de test conservan su papel. Los grupos nuevos de test carecen de vínculo con viviendas "
        "de desarrollo o con anuncios previamente explorados según la evidencia disponible. [Estratos](auditoria/estratos_split.csv)\n\n"
        "El Parquet conserva los nulos para el ajuste de transformaciones por fold dentro de Pipeline. "
        "La densidad de precio se describe en un diagnóstico de train y queda fuera del maestro y de la lista blanca. "
        "La criba de privacidad inspecciona contactos y marcado detectables. La verificación de nombres implícitos depende del contexto del enlace público. "
        "La cobertura de cada portal depende de los catálogos y los campos publicados. [Diagnóstico USD/m²](auditoria/diagnostico_usd_m2_train.json) "
        "· [Contrato](colab_handoff.json) · [Validación](auditoria/validacion.json)\n",
        "utf-8",
    )


def build(c, work, stage):
    if stage.exists():
        raise FileExistsError("La carpeta de trabajo indicada ya existe")
    stage.mkdir(parents=True)
    audit = stage / "auditoria"
    audit.mkdir()
    baseline = previous_integrity(c)
    live = stage / AUDIT_DB
    snapshot_database(work / "adquisicion.sqlite3", live)
    state = make_inventory(c, live)
    selected = [state["candidates"][key] for key in sorted(state["keep"])]
    assignment, roles, strata = partition(selected, state["developed"], state["prior_test"])
    master = master_frame([{**row, "split": assignment[row["split_group"]]} for row in selected]).sort_values("property_id").reset_index(drop=True)
    master.to_parquet(stage / "viviendas_limpias.parquet", index=False)
    write_csv(stage / "viviendas_limpias.csv", master)
    write_csv(stage / "split_map.csv", master[["property_id", "split_group", "split"]])
    handoff = contract(master)
    jsonfile(stage / "colab_handoff.json", handoff)
    (stage / "feature_schema.yaml").write_text(yaml.safe_dump(handoff, allow_unicode=True, sort_keys=False), "utf-8")
    write_csv(stage / "data_dictionary.csv", dictionary(master))
    write_csv(audit / "cobertura_por_fuente_tipo.csv", coverage(master))
    write_csv(audit / "estratos_split.csv", strata)
    expected = expected_input_rows(c, live)
    write_csv(audit / "entradas_esperadas.csv", pd.DataFrame(sorted(expected.items()), columns=["id_entrada", "origen"]))
    write_csv(audit / "ids_usados_en_desarrollo.csv", pd.DataFrame({"property_id": sorted(state["developed"])}))

    ledger, evidence, cases, prices = input_reports(c, live, state, roles)
    write_csv(audit / "ledger_filas.csv", ledger)
    write_csv(audit / "evidencia.csv", evidence)
    write_csv(audit / "casos_prioritarios.csv", cases)
    write_csv(stage / "price_history.csv", prices)
    pairs = reviewed_pairs(state)
    write_csv(audit / "pares_decisiones.csv", pairs)
    write_csv(audit / "cuarentena.csv", ledger.loc[ledger.decision.eq("cuarentena")])
    write_csv(stage / "cuarentena_no_acreditadas.csv", cases.loc[
        cases.plusvalia_990 & cases.property_id_maestro.isna() & cases.regla.eq("procedencia")
    ])
    annex = state["master"].loc[state["master"].geo_band.eq("franja_sur"), [
        "property_id", "source", "canonical_url", "price_usd", "capture_date", "property_type", "geo_band",
        "evidencia_precio_anterior", "parish", "latitude", "longitude", *PHYSICAL,
    ]].copy()
    annex["canonical_url"] = annex.canonical_url.map(public_url)
    write_csv(audit / "anexo_franja_sur.csv", annex)
    group = prior_group_review(state, master)
    write_csv(audit / "grupo_historico_95.csv", group)
    source, rules, requests, runs = acquisition_reports(c, live, state, master)
    write_csv(audit / "embudo_fuentes.csv", source)
    write_csv(audit / "embudo_reglas.csv", rules)
    write_csv(audit / "http_por_fuente.csv", requests)
    write_csv(audit / "corridas.csv", runs)
    incidents = []
    ids = set(master.property_id)
    internal = pairs[pairs.left_property_id.isin(ids) & pairs.right_property_id.isin(ids) & pairs.left_property_id.ne(pairs.right_property_id)]
    for r in internal.loc[internal.decision.ne("distintos")].itertuples():
        incidents.append({"regla": "pares_abiertos", "left_property_id": r.left_property_id, "right_property_id": r.right_property_id})
    write_csv(audit / "incidencias_abiertas.csv", pd.DataFrame(incidents, columns=["regla", "left_property_id", "right_property_id"]))
    git = git_report(c["root"])
    jsonfile(audit / "git_privacidad.json", git)
    summary = report_summary(state, master, cases, pairs, source, group, ledger, strata)
    jsonfile(audit / "resumen_ejecutivo.json", summary)
    diagnostic = subprocess.run(
        [sys.executable, str(ROOT / "scripts/auditar_corte_ml.py"), "--densidad-corte", str(stage)],
        check=True, capture_output=True, text=True,
    )
    jsonfile(audit / "diagnostico_usd_m2_train.json", json.loads(diagnostic.stdout))
    capture_complete = not runs.status.eq("running").any() and set(runs.source) == set(source.source)
    staged = artifact_manifest(c, stage, live, work, baseline, git)
    jsonfile(stage / "manifest.json", staged)
    try:
        result = validate_directory(stage, c, state)
        if not capture_complete:
            result["veredicto"] = "BLOQUEADO"
            result["motivo"] = "adquisicion_en_progreso"
        else:
            result["veredicto"] = "LISTO PARA COLAB"
    except (AssertionError, ValueError, OSError) as exc:
        result = {"resultado": "FALLA", "veredicto": "BLOQUEADO", "motivo": str(exc).splitlines()[0]}
    jsonfile(audit / "validacion.json", result)
    method_report(stage, result, summary)
    staged["outputs_sha256"]["auditoria/validacion.json"] = sha256(audit / "validacion.json")
    staged["outputs_sha256"]["informe.md"] = sha256(stage / "informe.md")
    staged["veredicto"] = result["veredicto"]
    staged["counts"] = summary["nuevo"]
    jsonfile(stage / "manifest.json", staged)
    assert previous_integrity(c) == baseline, "CORTE_PREVIO_MODIFICADO_DURANTE_PROCESO"
    return result, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Verifica un borrador con las capturas disponibles")
    parser.add_argument("--build", required=True, help="Nombre nuevo para la carpeta temporal de construcción")
    args = parser.parse_args()
    c = config(ROOT)
    work = ROOT / "data/training" / WORK_NAME
    final = ROOT / "data/training" / CUT
    stage = work / args.build
    if stage.parent != work or not args.build.isidentifier():
        parser.error("--build requiere un nombre local nuevo con letras, números o guion bajo")
    if not args.preview and final.exists():
        parser.error("El corte final ya existe y se conserva intacto")
    if not args.preview and any(
        r["status"] == "running" for r in sql_records(work / "adquisicion.sqlite3", "SELECT status FROM search_runs")
    ):
        parser.error("Adquisición activa. Solo se permite un borrador mientras se cierra la corrida.")
    result, summary = build(c, work, stage)
    if not args.preview:
        if result["veredicto"] == "LISTO PARA COLAB":
            os.rename(stage, final)
        else:
            print("El candidato bloqueado se conserva en", stage)
    print(json.dumps({
        **result, "filas_archivo": summary["nuevo"]["filas"], "split": summary["nuevo"]["split"],
        "fuentes": summary["nuevo"]["fuentes"],
    }, ensure_ascii=True))
    if result["resultado"] != "PASA":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
