"""Materializa un corte ampliado desde una instantánea local de SQLite."""

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from filelock import FileLock

from .common import config
from .exports import publish
from .growth_candidates import captured_candidates, previous_cut
from .growth_links import anchored_matches, cluster_new
from .growth_master import assemble
from .growth_reports import (
    dictionary,
    event_metrics,
    labeled_rows,
    precision_history,
    recovery_audit,
    report_text,
    summarize,
)
from .growth_review import BASE_CUT
from .training import sha256, write_csv, write_json
from .training_import import Territory, csv_rows
from .training_split import SPLITS, transform_features

CUT = "2026-11-25-ampliado"


def db_snapshot(c):
    return c["data_dir"] / "snapshots" / f"{CUT}.sqlite3"


def readonly(path):
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def freeze(c):
    target = db_snapshot(c)
    target.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + ".lock"):
        if target.exists():
            return target
        with TemporaryDirectory(dir=target.parent, prefix="sqlite-") as tmp:
            path = Path(tmp) / "capture.sqlite3"
            with closing(readonly(c["db"])) as live, closing(sqlite3.connect(path)) as copy:
                live.backup(copy)
                if copy.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                    raise ValueError("Instantánea SQLite con errores de integridad")
                running = copy.execute("SELECT count(*) FROM search_runs WHERE status='running'").fetchone()[
                    0
                ]
                if running:
                    raise ValueError(
                        f"Hay {running} corridas activas. Termínalas antes de congelar el corte."
                    )
                copy.execute("PRAGMA journal_mode=DELETE")
            os.replace(path, target)
    return target


def frozen_environment():
    freeze_cmd = [sys.executable, "-m", "pip", "--disable-pip-version-check", "freeze"]
    return {
        "python": sys.version.split()[0],
        "sqlite": sqlite3.sqlite_version,
        "pip_freeze": subprocess.check_output(freeze_cmd, text=True, encoding="utf-8").splitlines(),
    }


def write_funnel(path, traces):
    stages = (
        "identidad",
        "evidencia",
        "tipo",
        "venta",
        "precio",
        "unidad",
        "consistencia",
        "superficie",
        "ubicacion",
        "deduplicacion",
    )
    remaining = len(traces)
    stats = [{"stage": "fichas_o_alias_auditados", "before": remaining, "removed": 0, "remaining": remaining}]
    reason_counts = Counter(
        r["stage"] for r in traces if r["final_status"] in {"excluida", "duplicada", "reserva", "enlace_base"}
    )
    # Se informa la primera regla de salida de cada candidato. El flujo de red se informa aparte.
    for stage in stages:
        losses = reason_counts.pop(stage, 0)
        stats.append(
            {"stage": stage, "before": remaining, "removed": losses, "remaining": remaining - losses}
        )
        remaining -= losses
    if reason_counts or remaining != sum(r["final_status"] == "nueva" for r in traces):
        raise ValueError("El embudo de candidatos no reconcilia.")
    write_csv(path, pd.DataFrame(stats))


def verify_serialized(stage, master, spec):
    copy = pd.read_parquet(stage / "viviendas_limpias.parquet")
    pd.testing.assert_frame_equal(master, copy)
    predictors = set()
    for split in SPLITS:
        batch = copy[copy["split"].eq(split)].sort_values("matrix_row")
        expected = transform_features(batch, spec).reset_index(drop=True)
        expected["price_usd"] = batch["price_usd"].to_numpy()
        observed = pd.read_csv(stage / f"{split}.csv")
        pd.testing.assert_frame_equal(observed, expected, check_dtype=False, check_exact=False)
        hashes = set(pd.util.hash_pandas_object(observed.drop(columns="price_usd"), index=False))
        if predictors & hashes:
            raise ValueError("El CSV serializado repite predictores entre particiones")
        predictors.update(hashes)


def output_files(c, db, stage):
    root = c["root"]
    prior = root / "data/training" / BASE_CUT
    original = csv_rows(prior / "auditoria/filas_origen.csv")
    base, profiles, indexed, price_rows, reserves = previous_cut(c)
    candidates, traces = captured_candidates(db, c, indexed)
    matched, fresh, reserved, links = anchored_matches(candidates, profiles, indexed, reserves)
    groups, possible = cluster_new(fresh, reserved, links)
    spec = json.loads((prior / "preprocesamiento.json").read_text(encoding="utf8"))
    master, decisions = assemble(base, price_rows, matched, groups, possible, spec, reserved, Territory(c))
    trace = labeled_rows(traces, decisions, reserved, original)
    review = recovery_audit(c, db, base, master, price_rows, traces)
    history = precision_history(db, price_rows, original + traces, master)
    changed = history.groupby(["property_id", "url"])["price_usd"].nunique().reset_index()
    master["price_changed"] |= master["property_id"].isin(
        changed.loc[changed["price_usd"].gt(1), "property_id"]
    )
    yield_report, sources, runs = event_metrics(db, c, traces)
    counts = summarize(base, master, traces)
    pair_frame = pd.DataFrame(links)
    if not pair_frame.empty:
        for label in ("left", "right"):
            pair_frame[f"{label}_property_id"] = pair_frame[f"{label}_key"].map(
                lambda k: decisions.get(k, ("",))[0] or profiles.get(k, {}).get("anchor", "")
            )
    stage.mkdir(parents=True, exist_ok=True)
    audit = stage / "auditoria"
    audit.mkdir()
    write_csv(stage / "viviendas_limpias.csv", master)
    master.to_parquet(stage / "viviendas_limpias.parquet", index=False, compression="zstd")
    for split in SPLITS:
        batch = master[master["split"].eq(split)].sort_values("matrix_row")
        x = transform_features(batch, spec)
        x["price_usd"] = batch["price_usd"]
        write_csv(stage / f"{split}.csv", x)
    verify_serialized(stage, master, spec)
    write_json(stage / "preprocesamiento.json", spec)
    write_csv(audit / "filas_origen.csv", trace)
    write_csv(audit / "pares.csv", pair_frame)
    write_csv(audit / "recuperacion.csv", review)
    write_csv(audit / "corridas.csv", runs)
    write_csv(
        audit / "exclusiones.csv",
        pd.DataFrame(traces).loc[lambda d: d["final_status"].isin({"excluida", "reserva"})],
    )
    write_funnel(audit / "embudo.csv", traces)
    write_csv(stage / "price_history.csv", history)
    write_csv(stage / "data_dictionary.csv", dictionary(master, spec["features"]))
    write_csv(stage / "source_yield.csv", yield_report)
    write_csv(stage / "sources.csv", sources)
    (stage / "informe.md").write_text(
        report_text(counts, yield_report, sources, review, CUT), encoding="utf-8"
    )
    return counts


def publish_growth(c, source=None, output=None, report_dir=None):
    source = source or db_snapshot(c)
    output = (output or c["data_dir"] / "training" / CUT).resolve()
    historical = (c["data_dir"] / "training" / BASE_CUT).resolve()
    if historical in (output, *output.parents) or output in historical.parents:
        raise ValueError("El destino debe quedar separado del corte histórico.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock"), TemporaryDirectory(dir=output.parent, prefix=".ampliacion-") as tmp:
        temp = Path(tmp) / "corte"
        with closing(readonly(source.resolve())) as db:
            counts = output_files(c, db, temp)
        paths = [p for p in sorted(temp.rglob("*")) if p.is_file()]
        root = c["root"]
        before = root / "data/training" / BASE_CUT
        old = json.loads((before / "manifest.json").read_text(encoding="utf8"))
        inputs = [
            before / "manifest.json",
            *(before / k for k in old["outputs_sha256"]),
            *(root / k for k in old["inputs_sha256"] if not k.startswith("config/")),
            root / "requirements-lock.txt",
            *sorted((root / "config").glob("*.yaml")),
            *sorted((root / "config").glob("*.geojson")),
        ]

        def relative(path):
            return path.relative_to(root).as_posix() if path.is_relative_to(root) else path.as_posix()

        write_json(
            temp / "manifest.json",
            {
                "cut": CUT,
                "baseline": BASE_CUT,
                "sqlite": relative(source),
                "sqlite_sha256": sha256(source),
                "inputs_sha256": {relative(p): sha256(p) for p in inputs},
                "code_sha256": {
                    relative(p): sha256(p) for p in sorted((root / "quito_scraper").glob("*.py"))
                },
                "environment": frozen_environment(),
                "counts": counts,
                "outputs_sha256": {p.relative_to(temp).as_posix(): sha256(p) for p in paths},
            },
        )
        output.mkdir(exist_ok=True)
        for file in [*paths, temp / "manifest.json"]:
            dest = output / file.relative_to(temp)
            dest.parent.mkdir(exist_ok=True)
            os.replace(file, dest)
        if report_dir:
            mapping = {
                "informe.md": f"dataset_growth_{BASE_CUT}.md",
                "source_yield.csv": "source_yield.csv",
                "sources.csv": "sources.csv",
                "data_dictionary.csv": "data_dictionary.csv",
                "auditoria/exclusiones.csv": "excluded_records.csv",
            }
            report_dir.mkdir(parents=True, exist_ok=True)
            for file, destination in mapping.items():
                payload = (output / file).read_bytes()
                publish(report_dir / destination, lambda p, content=payload: p.write_bytes(content))
    return {"cut": CUT, "output": str(output), **counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--freeze", action="store_true", help="Congela SQLite y publica el corte.")
    group.add_argument("--preview", type=Path, help="Calcula un corte provisional fuera de la entrega.")
    args = parser.parse_args()
    c = config()
    if args.preview:
        with TemporaryDirectory(prefix="quito-preview-") as tmp:
            path = Path(tmp) / "preview.sqlite3"
            with closing(readonly(c["db"])) as db, closing(sqlite3.connect(path)) as copy:
                db.backup(copy)
            result = publish_growth(c, path, args.preview)
    else:
        source = freeze(c) if args.freeze else db_snapshot(c)
        result = publish_growth(c, source, report_dir=c["report_dir"])
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
