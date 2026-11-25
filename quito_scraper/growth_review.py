"""Prepara la revisión dirigida a partir de las decisiones del corte anterior."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from .common import ROOT, canonical
from .training_import import csv_rows

BASE_CUT = "2026-11-25"
GEO_REVIEW = {"pin_repetido_sin_respaldo_parroquial", "sector_y_pin_incompatibles"}


def recovery_rows(root):
    base = root / "data/training" / BASE_CUT / "auditoria"
    trace = csv_rows(base / "filas_origen.csv")
    retained = {canonical(r["url"]): r["property_id"] for r in trace if r["property_id"]}
    links = defaultdict(list)
    for pair in csv_rows(base / "pares.csv"):
        for a, b in (("left", "right"), ("right", "left")):
            if pair["decision"] in ("confirmar", "reservar") and pair[f"{b}_property_id"]:
                links[pair[f"{a}_key"]].append((pair["decision"], pair[f"{b}_property_id"], pair["reason"]))
    result = []
    for row in trace:
        duplicate = row["final_status"] == "reserva_duplicado_probable"
        if not duplicate and row["reason"] not in GEO_REVIEW:
            continue
        exact = retained.get(canonical(row["url"]))
        peers = sorted(set(links[row["key"]]))
        result.append(
            {
                "input_file": row["input_file"],
                "input_row": row["input_row"],
                "url": row["url"],
                "decision_anterior": row["reason"],
                "sector_declarado": row["input_zone"],
                "decision": "duplicado_confirmado" if exact else "excluida_pendiente_de_evidencia",
                "property_id": exact or "",
                "evidencia": "misma URL canónica de una vivienda conservada"
                if exact
                else (
                    "identidad física sin resolver"
                    if duplicate
                    else "se requiere una ubicación independiente"
                ),
                "pares_retenidos": "|".join(f"{decision}:{pid}:{why}" for decision, pid, why in peers),
            }
        )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "reports/recovery_queue_2026-11-25.csv")
    args = p.parse_args()
    records = recovery_rows(ROOT)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(records[0]))
        out.writeheader()
        out.writerows(records)
    print(f"{len(records)} filas de revisión dirigida")


if __name__ == "__main__":
    main()
