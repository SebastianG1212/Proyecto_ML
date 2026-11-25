import argparse
import importlib.metadata
import importlib.util
import json
import logging
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import requests
from filelock import FileLock, Timeout

from .adapters import ADAPTERS
from .common import config
from .crawl import SourceStop, do_run
from .dedup import deduplicate
from .exports import datasets
from .geography import boundaries
from .privacy import redact_snapshots
from .processing import normalize, validate
from .reporting import report
from .reviews import import_reviews
from .storage import connect, rows


def parser():
    p = argparse.ArgumentParser(description="Catálogo académico de oferta de vivienda al norte de La Y")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor").add_argument(
        "--offline", action="store_true", help="Omitir comprobación remota de robots"
    )
    for name in ("sources", "normalize", "validate", "deduplicate", "build", "report", "status"):
        sub.add_parser(name)
    for name in ("discover", "crawl", "all"):
        sp = sub.add_parser(name)
        if name == "all":
            sp.add_argument("--online", action="store_true", help="Ejecutar descubrimiento y captura en red")
        g = sp.add_mutually_exclusive_group(required=name != "all")
        g.add_argument("--source", help="Código de la fuente")
        g.add_argument("--all", action="store_true", dest="all_sources")
        sp.add_argument("--mode", choices=("dev", "full"), default=None)
        sp.add_argument(
            "--max-pages", type=int, help="Nuevas páginas por portal, 0 para usar la cola existente"
        )
        sp.add_argument("--limit", type=int, help="Máximo de fichas pendientes por portal")
        sp.add_argument(
            "--refresh", action="store_true", help="Revisitar páginas y fichas para una nueva medición"
        )
        sp.add_argument("--retry-errors", action="store_true", help="Reencolar trabajos con error")
    rev = sub.add_parser("import-reviews")
    rev.add_argument("file", type=Path)
    rev.add_argument("--pairs", action="store_true")
    audit = sub.add_parser(
        "audit", help="Releer la muestra real y contrastar campos mediante otra representación"
    )
    audit.add_argument("--limit", type=int, default=80)
    return p


def doctor(c, db, offline):
    packages = (
        "requests",
        "beautifulsoup4",
        "lxml",
        "protego",
        "shapely",
        "pyarrow",
        "pandas",
        "rapidfuzz",
        "matplotlib",
        "pytest",
    )
    shapes, line = boundaries(c["root"] / "config")
    result = {
        "python": sys.version.split()[0],
        "packages": {p: importlib.metadata.version(p) for p in packages},
        "sqlite": db.execute("PRAGMA quick_check").fetchone()[0],
        "root": str(c["root"]),
        "parishes": len(shapes),
        "southern_latitude": line,
        "renderer": "HTML estático",
        "directories": {k: str(c[k]) for k in ("data_dir", "log_dir", "report_dir")},
        "playwright_installed": bool(importlib.util.find_spec("playwright")),
        "sources": {},
    }
    if not offline:
        for source, spec in c["sources"].items():
            if spec["enabled"] and source in ADAPTERS:
                try:
                    r = requests.get(
                        spec["base"] + "/robots.txt",
                        headers={"User-Agent": c["scraping"]["user_agent"]},
                        timeout=c["scraping"]["timeout"],
                        allow_redirects=False,
                    )
                    result["sources"][source] = r.status_code
                except requests.RequestException as exc:
                    result["sources"][source] = type(exc).__name__
    return result


def status(db):
    return {
        "urls": rows(db, "SELECT source,state,count(*) n FROM discovered_urls GROUP BY source,state"),
        "pages": rows(
            db,
            "SELECT source,state,count(*) n FROM pages JOIN search_queries USING(query_id) GROUP BY source,state",
        ),
        "sources": rows(db, "SELECT source,count(*) fichas FROM listings GROUP BY source"),
        "errors": rows(db, "SELECT kind,count(*) n FROM extraction_errors GROUP BY kind"),
        "coverage": rows(
            db,
            "SELECT json_extract(payload,'$.sector_normalized') sector,count(*) n FROM unique_properties GROUP BY sector",
        ),
        "properties": db.execute("SELECT count(*) FROM unique_properties").fetchone()[0],
    }


def source_lock(c, source):
    return FileLock(str(c["data_dir"] / (source + ".lock")), timeout=0)


def process(c, db, command):
    # SQLite backup incluye el WAL. Los rastreadores pueden seguir guardando fichas posteriores al corte.
    with source_lock(c, "processing"), TemporaryDirectory(prefix="quito-build-") as tmp:
        path = Path(tmp) / "cut.sqlite3"
        derived = ["normalized"]
        with closing(connect({**c, "db": path})) as cut:
            db.backup(cut)
            redact_snapshots(cut)
            normalize(cut, c)
            if command != "normalize":
                validate(cut, c)
                derived.append("filter_decisions")
            if command not in ("normalize", "validate"):
                deduplicate(cut, c)
                derived.extend(("duplicate_candidates", "duplicate_groups", "unique_properties"))
            if command in ("report", "build", "all"):
                result = report(cut, c)
            else:
                datasets(cut, c, stage="final" if command == "deduplicate" else "normalized")
                result = status(cut)
        db.execute("ATTACH DATABASE ? AS cut", (str(path),))
        try:
            with db:
                for table in derived:
                    db.execute(f"DELETE FROM main.{table}")
                    db.execute(f"INSERT INTO main.{table} SELECT * FROM cut.{table}")
        finally:
            db.execute("DETACH DATABASE cut")
        return result


def main(argv=None):
    args = parser().parse_args(argv)
    c = config()
    logging.basicConfig(
        filename=c["log_dir"] / "requests.jsonl",
        encoding="utf-8",
        level=c["scraping"]["log_level"],
        format="%(message)s",
    )
    cmd = args.command
    if cmd == "all" and not args.online and not args.source and not args.all_sources:
        from .growth import db_snapshot, publish_growth

        if db_snapshot(c).exists():
            print(json.dumps(publish_growth(c, report_dir=c["report_dir"]), ensure_ascii=False, indent=2))
            return 0
        with closing(connect(c, True)) as db:
            print(json.dumps(process(c, db, cmd), ensure_ascii=False, indent=2))
        return 0
    errors = []
    with closing(connect(c, True)) as db:
        if cmd == "doctor":
            result = doctor(c, db, args.offline)
        elif cmd == "sources":
            result = [
                dict(
                    code=k,
                    implemented=k in ADAPTERS,
                    live_verified=bool(
                        db.execute("SELECT 1 FROM listings WHERE source=? LIMIT 1", (k,)).fetchone()
                    ),
                    **v,
                )
                for k, v in c["sources"].items()
            ]
        elif cmd == "status":
            result = status(db)
        elif cmd == "audit":
            from .audit import run_audit

            if args.limit <= 0:
                raise ValueError("El límite de auditoría debe ser positivo")
            result = run_audit(c, db, args.limit)
        elif cmd == "import-reviews":
            with source_lock(c, "processing"):
                result = {"imported": import_reviews(db, args.file, args.pairs)}
        elif cmd in ("discover", "crawl", "all"):
            names = [args.source] if args.source else [k for k, v in c["sources"].items() if v["enabled"]]
            if any(n not in c["sources"] for n in names):
                raise ValueError("Fuente desconocida")
            mode = args.mode or ("full" if cmd == "all" or args.all_sources else "dev")
            limits = c["scraping"]["development" if mode == "dev" else "full"]
            cap = args.max_pages if args.max_pages is not None else limits["max_pages"]
            limit = args.limit if args.limit is not None else limits["limit"]
            if any(n is not None and n < 0 for n in (cap, limit)):
                raise ValueError("Los límites deben ser no negativos")
            result = []
            for name in names:
                try:
                    with source_lock(c, name):
                        result.append(do_run(c, db, name, cmd, cap, limit, args.refresh, args.retry_errors))
                except (ValueError, SourceStop, requests.RequestException) as exc:
                    errors.append(f"{name}: {exc}")
            if cmd == "all":
                from .growth import db_snapshot

                if not db_snapshot(c).exists():
                    result.append(process(c, db, cmd))
        else:
            result = process(c, db, cmd)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 2
    return 0


def entry():
    try:
        return main()
    except (Timeout, ValueError, OSError, SourceStop) as exc:
        print(f"No se completó el comando. {exc}", file=sys.stderr)
        return 2
