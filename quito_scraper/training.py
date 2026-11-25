"""Integra el corte inmobiliario de noviembre de 2026 y publica sus matrices de regresión."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock
from shapely import Point

from .common import config
from .schema import AMENITIES, FIELDS
from .training_import import (
    BASE_FILE,
    EXTRA,
    METRES_PER_DEGREE,
    NORTH_FILE,
    PLUS_FILE,
    SOUTH_M,
    Territory,
    load_inputs,
)
from .training_links import consolidation, read_pairs
from .training_split import (
    MODEL_NUMBERS,
    SPLITS,
    assign_splits,
    fit_preprocessor,
    transform_features,
)

VERSION = "2026-11-25"
SOFT_REASONS = {"", "miembro_de_grupo_previo", "misma_url_en_csv", "mismo_id_en_csv"}
OBSERVED = (
    "property_type",
    "sector",
    "parish",
    "geo_band",
    "geo_basis",
    "distance_south_m",
    *MODEL_NUMBERS,
    "land_m2",
    *EXTRA,
    "price_usd",
    "price_date",
)
INTEGERS = (
    "matrix_row",
    "member_count",
    "bedrooms",
    "full_bathrooms",
    "half_bathrooms",
    "age_years",
    "parking_spaces",
    "construction_year",
    "floors",
)


def master_frame(chosen, records):
    assign_splits(chosen)
    rows = []
    for r in chosen:
        sources = sorted({records[k]["source"] for k in r["members"]})
        row = {
            "property_id": r["property_id"],
            "split": r["split"],
            "matrix_row": 0,
            "split_group": r["split_group"],
            **{k: r.get(k) for k in OBSERVED},
            "member_count": len(r["members"]),
            "sources": "|".join(sources),
            "price_source": records[r["price_key"]]["source"],
        }
        if not r["pin_ok"]:
            row.update(latitude=None, longitude=None, distance_south_m=None)
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("property_id").reset_index(drop=True)
    df["matrix_row"] = df.groupby("split").cumcount() + 1
    for field in INTEGERS:
        df[field] = df[field].astype("Int64")
    for field in AMENITIES:
        df[field] = df[field].astype("boolean")
    for field in OBSERVED:
        if FIELDS.get(field, (None,))[0] == "float" or field == "distance_south_m":
            df[field] = df[field].astype("Float64")
        elif FIELDS.get(field, (None,))[0] == "str" or field in {
            "geo_band",
            "geo_basis",
            "price_date",
            "sector",
        }:
            df[field] = df[field].astype("string")
    return df


def trace_inputs(ledger, records, blocked, status, master, chosen):
    splits = master.set_index("property_id")["split"].to_dict()
    merged = {r["property_id"]: r for r in chosen}
    credited = set()
    for entry in ledger:
        key = entry["key"]
        entry["provides_price"] = False
        native_reason = entry["input_reason"]
        reason = (native_reason if native_reason not in SOFT_REASONS else "") or blocked.get(key, "")
        if reason or key not in status:
            entry.update(final_status="excluida", reason=reason or "sin_ficha_validada")
            continue
        pid, disposition = status[key]
        if disposition == "reserva_duplicado_probable":
            entry.update(final_status=disposition, reason="coincidencia_pendiente_con_otro_grupo")
        else:
            entry.update(property_id=pid, split=splits[pid])
            if key in credited:
                entry.update(
                    final_status="misma_identidad", reason=native_reason or "misma_url_o_id_entre_archivos"
                )
            else:
                entry.update(final_status=disposition, reason=native_reason or disposition)
                entry["provides_price"] = key == merged[pid]["price_key"]
                if entry["provides_price"]:
                    entry.update(
                        price_evidence=records[key]["price_evidence"],
                        observed_price_usd=records[key]["price_usd"],
                        observed_price_date=records[key]["price_date"],
                    )
                if disposition == "representante":
                    entry["consolidation_notes"] = " | ".join(merged[pid]["notes"])
                credited.add(key)
        entry["normalization_notes"] = " | ".join(records[key]["notes"])
    return pd.DataFrame(ledger)


def trace_pairs(pairs, records, status, group_for, master):
    split = master.set_index("property_id")["split"].to_dict()
    rows = []
    for (a, b), ev in sorted(pairs.items()):
        pid_a, pid_b = status[a][0], status[b][0]
        same_group = group_for[a] == group_for[b]
        if same_group:
            effect = "misma_vivienda" if pid_a else "grupo_en_reserva"
        elif not pid_a or not pid_b:
            effect = "al_menos_un_grupo_en_reserva"
        elif ev["decision"] == "distintos":
            effect = "identidades_distintas"
        else:
            effect = "solo_particion_compartida"
        rows.append(
            dict(
                left_key=a,
                right_key=b,
                left_url=records[a]["url"],
                right_url=records[b]["url"],
                left_property_id=pid_a,
                right_property_id=pid_b,
                left_split=split.get(pid_a, ""),
                right_split=split.get(pid_b, ""),
                effect=effect,
                **ev,
            )
        )
    return pd.DataFrame(rows)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )


def write_csv(path, frame):
    frame.to_csv(path, index=False, lineterminator="\n", encoding="utf-8")


def check_exports(stage, master, ledger, pairs, matrices, spec, territory):
    reloaded = pq.read_table(stage / "viviendas_limpias.parquet").to_pandas()
    pd.testing.assert_frame_equal(master, reloaded)
    raw_csv = pd.read_csv(stage / "viviendas_limpias.csv", dtype=reloaded.dtypes.to_dict())
    pd.testing.assert_frame_equal(raw_csv, reloaded, check_dtype=False, check_exact=False)
    if (
        master.property_id.duplicated().any()
        or master.groupby("split_group").split.nunique().max() != 1
        or not master.price_usd.gt(0).all()
        or master[["total_m2", "construction_m2"]].isna().all(axis=1).any()
    ):
        raise ValueError("Falló la integridad de las viviendas o de la partición por grupos.")
    lens = ledger.groupby("input_file")["input_row"]
    if any(v.tolist() != list(range(1, len(v) + 1)) for _, v in lens):
        raise ValueError("Faltan filas de origen o cambió su orden.")
    representatives = ledger.loc[ledger.final_status.eq("representante"), "property_id"]
    if representatives.duplicated().any() or set(representatives) != set(master.property_id):
        raise ValueError("Una vivienda carece de un único representante trazable.")
    prices = ledger.loc[ledger.provides_price, "property_id"]
    if prices.duplicated().any() or set(prices) != set(master.property_id):
        raise ValueError("Una vivienda carece de una única fuente identificada para su precio.")
    accepted = ledger[ledger.property_id.ne("")]
    expected = accepted.property_id.map(master.set_index("property_id").split)
    if not expected.eq(accepted.split).all() or accepted.groupby("url").property_id.nunique().max() > 1:
        raise ValueError("Una misma URL sale con dos identidades o particiones.")
    keep = pairs.left_property_id.ne("") & pairs.right_property_id.ne("") & pairs.decision.ne("distintos")
    if pairs.loc[keep, "left_split"].ne(pairs.loc[keep, "right_split"]).any():
        raise ValueError("Un par pendiente o confirmado atraviesa particiones.")
    risk = pairs.decision.isin(["confirmar", "reservar"]) & keep
    if pairs.loc[risk, "left_property_id"].ne(pairs.loc[risk, "right_property_id"]).any():
        raise ValueError("Dos inmuebles con indicios fuertes entraron por separado.")
    for row in master.itertuples():
        if pd.isna(row.latitude):
            if pd.notna(row.longitude) or row.geo_band != "norte" or row.geo_basis == "pin_urbano":
                raise ValueError("Ubicación incompleta sin respaldo territorial.")
            continue
        south = (territory.cut - row.latitude) * METRES_PER_DEGREE
        if (
            not territory.urban.covers(Point(row.longitude, row.latitude))
            or south > SOUTH_M
            or (south > 0) != (row.geo_band == "franja_sur")
            or abs(row.distance_south_m - south) > 0.011
        ):
            raise ValueError("Pin incompatible con la delimitación acordada.")
    saved_spec = json.loads((stage / "preprocesamiento.json").read_text(encoding="utf8"))
    if saved_spec != spec:
        raise ValueError("El preprocesamiento serializado no conserva sus reglas.")
    seen = set()
    for name, expected_matrix in matrices.items():
        actual = pd.read_csv(stage / f"{name}.csv")
        observed = reloaded[reloaded.split.eq(name)].sort_values("matrix_row")
        check = transform_features(observed, saved_spec).reset_index(drop=True)
        check["price_usd"] = observed.price_usd.to_numpy()
        pd.testing.assert_frame_equal(
            actual, expected_matrix.reset_index(drop=True), check_dtype=False, check_exact=False
        )
        pd.testing.assert_frame_equal(actual, check, check_dtype=False, check_exact=False)
        if not np.isfinite(actual.to_numpy(dtype=float)).all():
            raise ValueError("Valor no finito en una matriz publicada.")
        keys = set(pd.util.hash_pandas_object(actual.drop(columns="price_usd"), index=False))
        if seen & keys:
            raise ValueError("Un vector de predictores idéntico se repite entre particiones.")
        seen |= keys


def file_counts(s):
    return {str(k): int(v) for k, v in s.value_counts().sort_index().items()}


def stats_for(master, ledger, pairs, spec):
    associated = ledger[ledger.property_id.ne("")]
    historical = set(associated.loc[associated.input_file.eq(BASE_FILE), "property_id"])
    initial = int(ledger.input_file.eq(BASE_FILE).sum())
    fringe = master.geo_band.eq("franja_sur")
    return {
        "input_rows": len(ledger),
        "inputs": file_counts(ledger.input_file),
        "original_properties": initial,
        "retained_properties_linked_to_original": len(historical),
        "properties_new_to_original": len(master) - len(historical),
        "net_increase": len(master) - initial,
        "final_properties": len(master),
        "source_dispositions": {
            name: file_counts(g.final_status) for name, g in ledger.groupby("input_file")
        },
        "row_dispositions": file_counts(ledger.final_status),
        "exclusion_reasons": file_counts(ledger.loc[ledger.final_status.eq("excluida"), "reason"]),
        "duplicate_pair_decisions": file_counts(pairs.decision),
        "properties_with_confirmed_merges": int(master.member_count.gt(1).sum()),
        "source_combinations": file_counts(master.sources),
        "geo_band": file_counts(master.geo_band),
        "fringe_percent": round(100 * fringe.mean(), 2),
        "max_distance_south_m": float(master.loc[fringe, "distance_south_m"].max()) if fringe.any() else None,
        "price_median_north": float(master.loc[~fringe, "price_usd"].median()),
        "price_median_all": float(master.price_usd.median()),
        "apartments_pct_north": round(
            100 * master.loc[~fringe, "property_type"].eq("departamento").mean(), 2
        ),
        "apartments_pct_all": round(100 * master.property_type.eq("departamento").mean(), 2),
        "price_medians_by_type": {
            k: {
                "north": float(v.loc[v.geo_band.eq("norte"), "price_usd"].median()),
                "all": float(v.price_usd.median()),
            }
            for k, v in master.groupby("property_type")
        },
        "splits": file_counts(master.split),
        "type": file_counts(master.property_type),
        "split_groups": int(master.split_group.nunique()),
        "by_split_band_type": {
            "|".join(k): int(v)
            for k, v in master.groupby(["split", "geo_band", "property_type"]).size().items()
        },
        "missing_observed": {k: int(master[k].isna().sum()) for k in MODEL_NUMBERS},
        "features": len(spec["features"]),
    }


def produce(root, folder, stage):
    c = config(root)
    if c["sectors"]["study_area"] != "main":
        raise ValueError("Este corte requiere QUITO_AREA=main.")
    records, ledger, blocked, members = load_inputs(root, folder, c)
    pairs = read_pairs(root, folder, records, members)
    chosen, status, group_for = consolidation(records, pairs)
    master = master_frame(chosen, records)
    led = trace_inputs(ledger, records, blocked, status, master, chosen)
    links = trace_pairs(pairs, records, status, group_for, master)
    spec = fit_preprocessor(master[master.split.eq("train")])
    matrices = {}
    for name in SPLITS:
        batch = master[master.split.eq(name)].sort_values("matrix_row")
        x = transform_features(batch, spec)
        x["price_usd"] = batch["price_usd"]
        matrices[name] = x
        write_csv(stage / f"{name}.csv", x)
    write_csv(stage / "viviendas_limpias.csv", master)
    pq.write_table(
        pa.Table.from_pandas(master, preserve_index=False),
        stage / "viviendas_limpias.parquet",
        compression="zstd",
    )
    write_json(stage / "preprocesamiento.json", spec)
    audit = stage / "auditoria"
    audit.mkdir()
    write_csv(audit / "filas_origen.csv", led)
    write_csv(audit / "pares.csv", links)
    check_exports(stage, master, led, links, matrices, spec, Territory(c))
    summary = stats_for(master, led, links, spec)
    write_report(stage, summary, led, folder)
    inputs = [
        root / "data/final" / BASE_FILE,
        root / "data/normalized/normalized_listings.parquet",
        root / "reports/duplicate_candidates.csv",
        root / "config/urban_parishes.geojson",
        root / "config/la_y.geojson",
        root / "config/sectors.yaml",
        root / "config/validation.yaml",
        root / "config/scraping.yaml",
        root / "config/sources.yaml",
        folder / NORTH_FILE,
        folder / PLUS_FILE,
    ]
    inputs.extend(
        p
        for p in [
            folder / "verificacion_geo.jsonl",
            folder / "revision_campos.csv",
            folder / "decisiones_pares.csv",
        ]
        if p.exists()
    )
    manifest = {
        "version": VERSION,
        "counts": summary,
        "inputs_sha256": {p.relative_to(root).as_posix(): sha256(p) for p in inputs},
        "outputs_sha256": {
            p.relative_to(stage).as_posix(): sha256(p) for p in sorted(stage.rglob("*")) if p.is_file()
        },
    }
    write_json(stage / "manifest.json", manifest)
    return summary


def write_report(stage, s, led, folder):
    def usd(value):
        return f"{value:,.0f}".replace(",", ".")

    lines = [
        "# Viviendas en venta en el norte de Quito",
        (
            f"Este corte integra {s['input_rows']} filas de tres archivos y conserva {s['final_properties']} viviendas individuales. "
            f"La variable objetivo es `price_usd`, el precio total anunciado en dólares."
        ),
        "## Archivos de trabajo",
        (
            "- **train.csv** sirve para ajustar el modelo.\n- **validation.csv** sirve para comparar configuraciones y elegir el modelo.\n"
            "- **test.csv** se reserva para medir el desempeño final una vez elegido el modelo.\n"
            "- **viviendas_limpias.parquet** y **viviendas_limpias.csv** contienen las mismas viviendas con los valores observados. "
            "Cada `property_id` tiene una partición y una posición `matrix_row` que empieza en 1 y cuenta las filas de datos después del encabezado.\n"
            "- **preprocesamiento.json** guarda el orden de los predictores, las medianas y las categorías aprendidas en entrenamiento.\n"
            "- **auditoria/filas_origen.csv** permite seguir la fila de cada archivo hasta su inmueble o su motivo de salida. "
            "**auditoria/pares.csv** registra la evidencia de las coincidencias. **manifest.json** contiene los conteos y las huellas SHA-256."
        ),
        (
            f"Las particiones contienen {s['splits']['train']} filas de entrenamiento, {s['splits']['validation']} de validación y "
            f"{s['splits']['test']} de prueba. La asignación busca una proporción 80/10/10 por tipo de vivienda y franja geográfica, "
            f"con semilla fija 20261125. Se mantienen juntos los grupos con indicios de republicación. Cada matriz contiene "
            f"{s['features']} predictores numéricos y el precio como última columna."
        ),
        (
            '~~~python\nimport pandas as pd\n\ntrain = pd.read_csv("train.csv")\ny_train = train.pop("price_usd")\n'
            'X_train = train\nvalid = pd.read_csv("validation.csv")\ny_valid = valid.pop("price_usd")\nX_valid = valid\n~~~'
        ),
        "## Cobertura y calidad",
        (
            f"De {s['original_properties']} filas en la base previa, {s['retained_properties_linked_to_original']} viviendas finales tienen un vínculo "
            f"confirmado con esa base. Los adjuntos aportan {s['properties_new_to_original']} viviendas adicionales. El aumento neto es de {s['net_increase']}. "
            f"El conjunto contiene {s['type'].get('casa', 0)} casas y {s['type'].get('departamento', 0)} departamentos."
        ),
        (
            f"Se conservan {s['geo_band'].get('norte', 0)} viviendas desde La Y hacia el norte y {s['geo_band'].get('franja_sur', 0)} "
            f"en la franja sur ({s['fringe_percent']:.2f} %). La línea es este–oeste a la latitud de La Y, dentro del polígono urbano. "
            f"El margen autorizado es 1.000 m. La vivienda más al sur está a {s['max_distance_south_m'] or 0:.0f} m. "
            "Los valles y Calderón están excluidos. Para evaluar solo el área original, filtra las filas con `en_franja_sur == 0` "
            "en la partición de interés. Los pines indican la posición publicada por el anunciante."
        ),
        (
            f"La mediana del precio anunciado es USD {usd(s['price_median_north'])} al norte y USD {usd(s['price_median_all'])} en el conjunto integrado. "
            f"El porcentaje de departamentos pasa de {s['apartments_pct_north']:.2f} % a {s['apartments_pct_all']:.2f} %. "
            "Estas cifras miden el cambio en la composición de la muestra. El efecto en la precisión depende del modelo y se puede medir sobre "
            "las mismas viviendas del norte en validación. La prueba pertenece al mismo período de anuncios."
        ),
        (
            "Para ubicar una vivienda sin pin confiable se exige evidencia en una parroquia urbana íntegramente al norte. Cuando dos parroquias "
            "vecinas, también íntegramente septentrionales, discrepan por hasta 1,5 km y el pin queda más de 1 km al norte, solo se conserva la "
            "ubicación genérica «Norte urbano (sector sin confirmar)». Una posición compartida por tres o más anuncios de un portal se trata "
            "como aproximada. En esos casos el maestro deja vacías las coordenadas. La franja sur exige un pin urbano individual."
        ),
        (
            "Las URLs o identificadores idénticos enlazan registros de entrada. Para fusionar republicaciones se contrastaron título, descripción "
            "disponible, precio, metrajes, dormitorios, la distribución de baños y la ubicación. Cada fusión con más de dos miembros exige "
            "confirmación entre todos los pares. En un grupo confirmado se usa la ficha más completa para los atributos y el precio de la "
            "captura más reciente disponible entre los miembros. La columna `price_source` identifica ese portal. Las fuentes indican precios de oferta."
        ),
        (
            "Las coincidencias probables dejan uno o más candidatos en reserva para evitar dar doble peso a la vivienda. Una similitud más débil "
            "obliga a mantener el par en la misma partición. La equivalencia física de anuncios con descripciones distintas conserva un margen de incertidumbre."
        ),
        "### Balance de las filas de entrada",
        "\n".join(f"- {name} — {count}" for name, count in sorted(s["inputs"].items())),
        "\n".join(
            f"- {name.replace('_', ' ')} — {count}" for name, count in sorted(s["row_dispositions"].items())
        ),
        "Los bloques de riesgo conservan sus pares en la auditoría. La reserva conserva el rastro de la fila y queda fuera de las tres matrices.",
        (
            "El CSV de Plusvalía aporta campos estructurados y un título parcial en la URL. La comparación de pares usa ese texto junto con "
            "los atributos de la unidad. Los anuncios sin un identificador común pueden seguir describiendo la misma vivienda."
        ),
        "### Lectura de los campos",
        (
            "- `total_m2` es la superficie global publicada y `construction_m2` la superficie identificada como construida. "
            "`land_m2` indica terreno expresamente declarado. Si una casa en pisos tiene una superficie total inferior a la construida en más de 5 %, "
            "se omite el total ambiguo. En departamentos, esa contradicción pasa a revisión.\n"
            "- `bedrooms`, `full_bathrooms`, `half_bathrooms` y `parking_spaces` son conteos. Plusvalía separa baños completos y sociales. "
            "Geo puede contarlos juntos. Una cifra de Geo sin desglose queda vacía en baños completos, salvo que la descripción, una fracción publicada "
            "o una ficha confirmada permitan distinguirlos. Un campo vacío se mantiene desconocido.\n"
            "- `age_years` es la antigüedad publicada o calculada. La latitud y la longitud usan WGS84. `distance_south_m` representa la distancia "
            "meridional respecto a la latitud de La Y, positiva al sur y negativa al norte. `geo_basis` conserva la evidencia territorial.\n"
            "- El maestro conserva metrajes anexos, año de construcción, plantas, estado, alícuota mensual y amenidades cuando hay evidencia. "
            "`sources` enumera los portales con registros directamente integrados en el grupo. `member_count` cuenta las identidades que se integraron "
            "en este corte. Los miembros de grupos ya consolidados en la base previa se consultan por su identificador en la base de origen."
        ),
        (
            "El preprocesamiento ajusta las medianas de variables numéricas por tipo de inmueble en entrenamiento y usa la mediana global de ese "
            "mismo conjunto como respaldo. Los indicadores `__faltante` conservan la ausencia original. Las categorías de tipo y sector se "
            "codifican con columnas binarias y una categoría para valores nuevos. Los predictores usan atributos físicos y de ubicación."
            " Los identificadores, textos, precios por metro cuadrado y datos de auditoría quedan fuera de las matrices."
        ),
        "### Verificación y reproducción",
        (
            "Se validó la correspondencia entre CSV y Parquet, el rastreo de todas las filas, el límite geográfico, la presencia de un único "
            "representante por propiedad, la separación por grupos y la reconstrucción de cada matriz con el preprocesamiento guardado. "
            "Todas las matrices contienen valores numéricos finitos."
        ),
        (
            "Desde la raíz del proyecto, ejecuta `python -m quito_scraper.training` con el entorno del proyecto. El comando reconstruye los archivos "
            "con las copias de los adjuntos, las fichas verificadas y las decisiones documentadas en `data/imports/2026-11-25/`."
        ),
    ]
    snapshot = folder / "verificacion_geo.jsonl"
    if snapshot.exists():
        entries = [json.loads(line) for line in snapshot.read_text(encoding="utf8").splitlines() if line]
        retired = int(led.input_reason.eq("anuncio_retirado_en_ficha").sum())
        lines.insert(
            lines.index("### Lectura de los campos"),
            f"En la revisión dirigida se consultaron {len(entries)} fichas de Geo. "
            f"En {retired} de las filas del CSV la ficha indicaba que el anuncio estaba retirado. La fecha de captura del precio está "
            "en `price_date`. El estado del enlace en la consulta o en el CSV de origen se conserva en la auditoría.",
        )
    (stage / "informe.md").write_text("\n\n".join(lines) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Directorio de salida del corte integrado")
    parser.add_argument(
        "--historical", action="store_true", help="Reproduce el corte de referencia en otro directorio"
    )
    args = parser.parse_args()
    c = config()
    root = c["root"]
    if not args.historical:
        from .growth import db_snapshot, publish_growth

        if db_snapshot(c).exists():
            result = publish_growth(c, output=args.output)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
    folder = root / "data/imports" / VERSION
    output = (args.output or root / "data/training" / VERSION).resolve()
    if output == (root / "data/training" / VERSION).resolve() and (output / "manifest.json").exists():
        parser.error(
            "Para reproducir el corte de referencia, indica --historical --output con otro directorio"
        )
    if output.is_relative_to(folder) or (root / "data/final").resolve() in (output, *output.parents):
        raise ValueError("Usa un directorio separado de los insumos.")
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = FileLock(output.parent / f".{output.name}.integracion.lock")
    with lock, tempfile.TemporaryDirectory(dir=output.parent, prefix=".integracion-") as tmp:
        stage = Path(tmp)
        summary = produce(root, folder, stage)
        files = sorted(
            (p for p in stage.rglob("*") if p.is_file()),
            key=lambda p: (p.name == "manifest.json", p.as_posix()),
        )
        for p in files:
            target = output / p.relative_to(stage)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(p, target)
    print(
        json.dumps(
            {"output": str(output), "properties": summary["final_properties"], "splits": summary["splits"]},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
