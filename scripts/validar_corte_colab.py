"""Verifica el corte observado, su evidencia local y tres mutaciones en memoria."""

import argparse
import json
import math
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quito_scraper.common import config
from quito_scraper.remediation_contract import APPROVED, MASTER_COLUMNS, PROHIBITED, SEED, cast_master, contract, master_frame, partition
from quito_scraper.remediation_evidence import CONTACT_VALUE, CUT, MARKUP, PHYSICAL, ObservationReader, public_url, snapshots
from quito_scraper.remediation_geo import DISTANCES, StrictGeography
from quito_scraper.remediation_inventory import expected_input_rows, make_inventory, sql_records
from quito_scraper.remediation_reports import git_report, reviewed_pairs
from quito_scraper.training import sha256

ID_FIELDS = {"property_id", "source_listing_id", "split_group", "snapshot_id", "run_id", "content_hash", "id_entrada"}
HEX_ID = re.compile(r"[a-f0-9]{32}")
ID_LIST = re.compile(r'\[\s*(?:"[a-f0-9]{32}"(?:\s*,\s*"[a-f0-9]{32}")*)?\s*\]')
AUDIT_ID_FIELDS = {
    "referencia", "property_id_previo", "property_id_maestro", "split_group_previo",
    "split_group_nuevo", "snapshot_id_revision",
}
CSV_OPTIONS = {"float_precision": "round_trip"} if int(pd.__version__.partition(".")[0]) < 3 else {}


def texts_audit(frames):
    hits = []
    for label, frame in frames.items():
        for column in frame.select_dtypes(include=["str", "object"]):
            if column in ID_FIELDS or column.endswith(("_id", "_properties")):
                continue
            for idx, value in frame[column].dropna().items():
                if not isinstance(value, str):
                    continue
                if column in AUDIT_ID_FIELDS and HEX_ID.fullmatch(value):
                    continue
                if column in {"linaje", "usos_previo_desarrollo"} and ID_LIST.fullmatch(value):
                    continue
                if column in ("url", "canonical_url"):
                    found = public_url(value) is None
                else:
                    found = bool(CONTACT_VALUE.search(value) or MARKUP.search(value))
                if found:
                    hits.append((label, int(idx), column))
    return hits


def validate_core(d, X, evidence, ledger, pairs, expected_ids, developed, approved, prohibited, incidences):
    assert len(d) > 0 and d.property_id.notna().all() and d.property_id.is_unique, "ID_MAESTRO"
    assert d.canonical_url.notna().all() and d.canonical_url.is_unique, "URL_CANONICA_UNICA"
    pii_hits = texts_audit({"maestro": d, "ledger": ledger, "pares": pairs, "evidencia": evidence})
    assert not pii_hits, "PII_TEXTO"
    assert d[["source", "capture_date", "price_usd", "price_currency", "split_group", "split"]].notna().all().all(), "METADATOS_OBLIGATORIOS"
    assert d.price_currency.eq("USD").all() and np.isfinite(d.price_usd).all() and d.price_usd.between(12000, 5000000).all(), "PRECIO_TOTAL_USD"
    assert d.property_type.isin(["casa", "departamento"]).all() and d.geo_band.eq("norte").all(), "UNIVERSO_ESTRICTO"
    by_property = evidence.set_index("property_id")
    assert by_property.index.is_unique, "ID_EVIDENCIA_UNICO"
    e = by_property.reindex(d.property_id)
    geo_ok = e.geo_ok.set_axis(d.index)
    sale_ok = e.unidad_venta_ok.set_axis(d.index)
    assert all(s.index.equals(d.index) and s.notna().all() and s.eq(True).all() for s in (geo_ok, sale_ok)), "EVIDENCIA_GEO_Y_UNIDAD"
    assert d.latitude.isna().equals(d.longitude.isna()), "PAR_COORDENADAS"
    assert d[list(DISTANCES)].notna().eq(d.latitude.notna(), axis=0).all().all(), "DISTANCIAS_SOLO_PIN_INDIVIDUAL"
    assert d[["construction_m2", "total_m2"]].notna().any(axis=1).all(), "SUPERFICIE_PRESENTE"
    for col in ("construction_m2", "total_m2", "land_m2"):
        vals = d[col].dropna()
        assert vals.gt(0).all() and vals.between(10, 5000).all(), "SUPERFICIE_RANGO_" + col
    assert e.etiqueta_propia_verificada.notna().all() and e.etiqueta_propia_verificada.eq(True).all(), "ETIQUETA_PROPIA"
    for col in PHYSICAL:
        assert e[col + "_source"].notna().set_axis(d.index).equals(d[col].notna()), "ORIGEN_ATRIBUTO_" + col
    assert set(ledger.id_entrada) == set(expected_ids) and ledger.id_entrada.is_unique, "LEDGER_CONCILIADO"
    assert ledger.decision.notna().all() and incidences.empty, "INCIDENCIAS_ABIERTAS"
    ids = set(d.property_id)
    internal = pairs[pairs.left_property_id.isin(ids) & pairs.right_property_id.isin(ids)]
    assert internal.loc[internal.left_property_id.ne(internal.right_property_id), "decision"].isin(["distintos"]).all(), "PARES_RESUELTOS"
    assert set(d.split) == {"train", "test"} and d.groupby("split_group").split.nunique().eq(1).all(), "GRUPOS_DISJUNTOS"
    linked = {
        tuple(sorted((p.left_property_id, p.right_property_id))) for p in
        internal.loc[internal.same_building.eq(True) & internal.decision.eq("distintos")].itertuples()
    }
    assert all(
        tuple(sorted(pair)) in linked
        for _, group in d.groupby("split_group") if len(group) > 1
        for pair in combinations(group.property_id, 2)
    ), "GRUPOS_CON_EVIDENCIA_DIRECTA"
    test = d.loc[d.split.eq("test")]
    assert set(test.property_id).isdisjoint(developed), "TEST_SIN_DESARROLLO"
    assert math.ceil(.15 * len(d)) <= len(test) <= math.floor(.20 * len(d)), "TEST_ENTRE_15_Y_20_PCT"
    test_evidence = e.loc[test.property_id]
    assert all(set(json.loads(row)).isdisjoint(developed) for row in test_evidence.linaje), "TEST_SIN_LINAJE_DE_DESARROLLO"
    assert all(not json.loads(row) for row in test_evidence.usos_previo_desarrollo), "TEST_SIN_PARES_POSIBLES_DE_DESARROLLO"
    assert test_evidence.grupo_elegibilidad.isin(["test_previo_elegible", "grupo_nuevo_no_explorado"]).all(), "TEST_GRUPOS_ELEGIBLES"
    new_test = test_evidence.grupo_elegibilidad.eq("grupo_nuevo_no_explorado")
    assert test_evidence.loc[new_test, "previamente_explorado"].eq(False).all(), "TEST_NUEVO_SIN_EXPLORACION"
    assert set(X.columns) <= set(approved) and set(X.columns).isdisjoint(prohibited), "X_LISTA_BLANCA"
    assert not any(col.endswith("_source") for col in X.columns), "X_SIN_METADATOS"
    assert "price_usd" not in X.columns and X.index.equals(d.index) and X.columns.is_unique and len(X.columns) > 0, "X_INDICE_Y_COLUMNAS"
    assert tuple(d.columns) == MASTER_COLUMNS, "ESQUEMA_MAESTRO"
    native = d[d.source_listing_id.notna()]
    assert not native.assign(source_listing_id=native.source_listing_id.str.casefold()).duplicated(["source", "source_listing_id"]).any(), "IDENTIDAD_NATIVA_UNICA"


def negative_mutations(args):
    master, X, *other = args
    duplicate = master.copy(deep=True)
    duplicate.loc[duplicate.index[1], "canonical_url"] = duplicate.canonical_url.iloc[0]
    leakage = X.copy(deep=True).assign(precio_por_m2=1.0)
    personal = master.copy(deep=True)
    personal.loc[personal.index[0], "sector_normalized"] = "auditoria@example.invalid"
    result = {}
    for expected, data, model in (
        ("URL_CANONICA_UNICA", duplicate, X), ("X_LISTA_BLANCA", master, leakage), ("PII_TEXTO", personal, X),
    ):
        try:
            validate_core(data, model, *other)
        except AssertionError as exc:
            assert str(exc) == expected, f"MUTACION_FALLO_INESPERADO_{expected}"
            result[expected] = "rechazada"
        else:
            raise AssertionError(f"MUTACION_ACEPTADA_{expected}")
    return result


def read_csv(cut, file, **options):
    return pd.read_csv(cut / file, low_memory=False, **CSV_OPTIONS, **options)


def check_sqlite_privacy(c, live):
    reader = ObservationReader(c)
    for row in snapshots(live):
        facts = row["facts"]
        assert not {"title", "description", "address_hint", "html", "images"} & row.keys(), "SQLITE_SIN_TEXTO_CRUDO"
        assert set(facts["title_tokens"].split()) <= reader.words, "SQLITE_TOKENS_DE_TITULO"
        # Las versiones tempranas recortaron la cadena a 2000 caracteres. Solo
        # la última palabra puede ser un prefijo truncado del vocabulario.
        words = facts["description_tokens"].split()
        if words and len(facts["description_tokens"]) == 2000:
            assert any(w.startswith(words[-1]) for w in reader.words), "SQLITE_TOKEN_TRUNCADO"
            words = words[:-1]
        assert set(words) <= reader.words, "SQLITE_TOKENS_DE_DESCRIPCION"
        assert public_url(row["canonical_url"]) and public_url(row["url"]), "SQLITE_URLS_PUBLICAS"
    for r in sql_records(live, "SELECT url FROM http_events UNION SELECT url FROM discoveries"):
        assert public_url(r["url"]) or r["url"].startswith("url_sha256:"), "SQLITE_URL_AUDITADA"


def check_access_policy(c, live):
    runs = sql_records(live, "SELECT source,settings FROM search_runs")
    expected = {source for source, spec in c["sources"].items() if spec.get("enabled")}
    assert {r["source"] for r in runs} == expected, "NUEVE_FUENTES_REGISTRADAS"
    for run in runs:
        settings = json.loads(run["settings"])["scraping"]
        assert settings["robots_policy"] == "ignore" and settings["concurrency"] == 1, "POLITICA_FUENTES"
        assert settings["minimum_interval"] >= 2 and settings["user_agent"] == c["scraping"]["user_agent"], "INTERVALO_Y_AGENTE"
    subsequent = sql_records(
        live, "SELECT COUNT(*) AS n FROM http_events blocked JOIN http_events late USING(run_id) "
        "WHERE blocked.kind='access_stop' AND late.kind IN ('robots','page','detail') AND late.rowid>blocked.rowid",
    )
    assert subsequent[0]["n"] == 0, "SIN_SOLICITUDES_TRAS_BARRERA"
    robots = sql_records(live, "SELECT DISTINCT source FROM search_runs JOIN http_events USING(run_id) WHERE kind='robots'")
    paused = sql_records(live, "SELECT source FROM pauses")
    assert {r["source"] for r in robots + paused} == expected, "HTTP_O_PAUSA_POR_FUENTE"


def validate_directory(cut, c=None, state=None):
    c = c or config(ROOT)
    manifest = json.loads((cut / "manifest.json").read_text("utf-8"))
    for section, root in (("outputs_sha256", cut), ("inputs_sha256", c["root"]), ("code_sha256", c["root"])):
        assert all(sha256(root / path) == digest for path, digest in manifest[section].items()), "SHA256_" + section
    live = cut / manifest["acquisition_sqlite"]
    assert sha256(live) == manifest["acquisition_sha256"], "SHA256_SQLITE_ADQUISICION"
    d = pd.read_parquet(cut / "viviendas_limpias.parquet")
    p = read_csv(cut, "viviendas_limpias.csv")
    # Los identificadores nativos pueden tener ceros a la izquierda.
    master_csv = pd.read_csv(cut / "viviendas_limpias.csv", dtype={
        "source_listing_id": "string", "property_id": "string", "snapshot_id": "string"
    }, **CSV_OPTIONS)
    assert len(p) == len(d), "CSV_FILAS"
    pd.testing.assert_frame_equal(cast_master(d), cast_master(master_csv), check_dtype=True)
    schema = yaml.safe_load((cut / "feature_schema.yaml").read_text("utf-8"))
    handoff = json.loads((cut / "colab_handoff.json").read_text("utf-8"))
    assert schema == handoff == contract(d), "CONTRATO_EQUIVALENTE"
    assert handoff["approved_features"] == list(APPROVED) and handoff["prohibited_columns"] == list(PROHIBITED), "CONTRATO_LISTAS"
    assert handoff["seed"] == SEED, "SEMILLA"
    mapping = read_csv(cut, "split_map.csv")
    assert mapping.equals(d[["property_id", "split_group", "split"]].astype("str")), "MAPA_PARTICION"
    assert sha256(cut / "split_map.csv") == manifest["split_map_sha256"], "SHA256_PARTICION"
    expected = expected_input_rows(c, live)
    registered = read_csv(cut, "auditoria/entradas_esperadas.csv")
    assert registered.id_entrada.is_unique and dict(zip(registered.id_entrada, registered.origen, strict=True)) == expected, "UNIVERSO_ENTRADAS"
    evidence = read_csv(cut, "auditoria/evidencia.csv", dtype={"http_traza": "string"})
    ledger = read_csv(cut, "auditoria/ledger_filas.csv")
    pairs = read_csv(cut, "auditoria/pares_decisiones.csv")
    incidences = read_csv(cut, "auditoria/incidencias_abiertas.csv")
    state = state or make_inventory(c, live)
    geography = StrictGeography(c)
    assert len(geography.territory.shapes) == 32 and abs(geography.cut - (-.167605873)) < 1e-9, "CARTOGRAFIA_32_Y_LIMITE"
    declared_developed = read_csv(cut, "auditoria/ids_usados_en_desarrollo.csv")
    assert set(declared_developed.property_id) == state["developed"], "IDS_DESARROLLO_HISTORICOS"
    args = (
        d, d.loc[:, handoff["approved_features"]], evidence, ledger, pairs, expected, state["developed"],
        handoff["approved_features"], handoff["prohibited_columns"], incidences,
    )
    validate_core(*args)
    valid = {state["candidates"][k]["property_id"]: state["candidates"][k] for k in state["keep"]}
    assert set(valid) == set(d.property_id), "POBLACION_RECONSTRUIDA"
    assignment, roles, strata = partition(valid.values(), state["developed"], state["prior_test"])
    reconstructed = master_frame([{
        **valid[pid], "split": assignment[valid[pid]["split_group"]],
    } for pid in d.property_id])
    pd.testing.assert_frame_equal(reconstructed, cast_master(d), check_dtype=True)
    assert strata.equals(read_csv(cut, "auditoria/estratos_split.csv")), "ESTRATIFICACION_REPRODUCIBLE"
    assert strata[["train", "test"]].gt(0).all().all(), "COBERTURA_DE_ESTRATOS"
    for e in evidence.itertuples():
        row = valid[e.property_id]
        raw = row["observed"]
        assert raw["acreditada"] and raw["payload_ok"] and row["snapshot_id"] == e.snapshot_id, "VINCULO_CAPTURA_REAL"
        assert raw["id_entrada"] == e.id_entrada and raw["content_hash"] == e.content_hash, "HUELLA_CAPTURA_REAL"
        if raw.get("http_traza"):
            assert raw["http_traza"] == str(e.http_traza) and raw["http_status"] == e.http_status, "TRAZA_HTTP_CAPTURA"
        assert row["capture_at"] == e.capture_at and e.price_usd == row["price_usd"] and e.capture_date == row["capture_date"], "ETIQUETA_FECHA_CAPTURA"
        assert row["source"] == e.source and row["canonical_url"] == e.canonical_url and e.price_currency == "USD", "IDENTIDAD_CAPTURA"
        assert row["lineage"] == json.loads(e.linaje) and row["development_overlap"] == json.loads(e.usos_previo_desarrollo), "LINAJE_RECONSTRUIDO"
        assert roles[row["split_group"]] == e.grupo_elegibilidad and row["explored"] == e.previamente_explorado, "ELEGIBILIDAD_RECONSTRUIDA"
        assert all(getattr(e, k + "_source") == val for k, val in row["origins"].items()), "PROCEDENCIA_ATRIBUTOS_RECONSTRUIDA"
    actual_decisions = read_csv(cut, "auditoria/pares_decisiones.csv")[["method", "decision", "reason"]]
    assert actual_decisions.equals(reviewed_pairs(state)[["method", "decision", "reason"]].reset_index(drop=True)), "AUDITORIA_PARES_RECONSTRUIDA"
    case_file = read_csv(cut, "auditoria/casos_prioritarios.csv")
    annex = read_csv(cut, "auditoria/anexo_franja_sur.csv")
    assert len(annex) == 63 and annex.geo_band.eq("franja_sur").all() and set(annex.property_id).isdisjoint(d.property_id), "ANEXO_63"
    assert case_file[["plusvalia_990", "franja_sur", "parroquia_47", "renta", "terreno", "precio_bajo", "area_extrema"]].sum().tolist() == [990, 63, 47, 4, 9, 1, 2], "CASOS_HISTORICOS_CONCILIADOS"
    queue = sql_records(live, "SELECT url,status,reason FROM remediation_queue WHERE phase='plusvalia_990'")
    assert {r["url"] for r in queue} == set(case_file.loc[case_file.plusvalia_990, "canonical_url"]), "COLA_PLUSVALIA_990"
    assert not texts_audit({
        file.name: read_csv(cut, file.relative_to(cut)) for file in cut.rglob("*.csv")
    }), "PII_ARTEFACTOS"
    check_sqlite_privacy(c, live)
    check_access_policy(c, live)
    git = git_report(c["root"])
    assert not git["imagenes_rastreadas"] and not git["html_con_indicadores_privacidad"], "PRIVACIDAD_GIT"
    return {"resultado": "PASA", "mutaciones": negative_mutations(args), "filas": len(d), "test": int(d.split.eq("test").sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cut", nargs="?", type=Path, default=ROOT / "data/training" / CUT)
    args = parser.parse_args()
    try:
        result = validate_directory(args.cut.resolve())
    except (AssertionError, OSError, ValueError) as exc:
        print(json.dumps({"resultado": "FALLA", "motivo": str(exc).splitlines()[0]}, ensure_ascii=True))
        raise SystemExit(1) from None
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
