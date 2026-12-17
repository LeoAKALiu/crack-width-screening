"""Evaluate one method per input file."""

import argparse
import csv
from pathlib import Path

from .screening import Observation, screen


def read_observations(path: Path):
    folds, rows = {}, []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = set(Observation._fields) | {"fold"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Expected columns: " + ", ".join(sorted(required)))
        for row in reader:
            if any(row[k] is None for k in required):
                raise ValueError(f"Incomplete record at line {reader.line_num}")
            c, j, f = (row[k].strip() for k in ("crack", "site", "fold"))
            if folds.setdefault(c, f) != f:
                raise ValueError(f"Crack {c} appears in multiple folds")
            value = row["estimate_mm"].strip()
            rows.append(
                Observation(
                    c,
                    j,
                    float(row["distance_m"]),
                    float(row["reference_mm"]),
                    float(value) if value else None,
                )
            )
    return rows, folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="New CSV file")
    parser.add_argument("--limit-mm", type=float, default=0.30)
    parser.add_argument("--calibration-m", type=float, default=0.50)
    parser.add_argument("--coverage", type=float, default=0.90)
    args = parser.parse_args()
    try:
        rows = screen(
            *read_observations(args.input),
            limit_mm=args.limit_mm,
            calibration_m=args.calibration_m,
            coverage=args.coverage,
        )
        with args.output.open("x", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))

    def total(field):
        return sum(row[field] for row in rows)

    print(
        f"Covered {total('covered')}/{total('measured')} measurable views. "
        f"Alerts {total('alert')}/{len(rows)}. Manual reviews {total('refer')}/{len(rows)}."
    )
    if any(row["rank"] > row["calibration_cracks"] for row in rows):
        print("Some folds have too few calibration cracks for a finite offset. See offset_mm.")


if __name__ == "__main__":
    main()
