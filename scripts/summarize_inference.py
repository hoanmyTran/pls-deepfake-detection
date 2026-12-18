#!/usr/bin/env python3
"""Report full-model score coverage against the evaluation protocols."""

import argparse
import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_DATASET_NAMES = {"sc_sdd": "sc"}


def count_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = (
            row for row in csv.reader(stream, strict=True)
            if any(field.strip() for field in row)
        )
        if next(rows, None) is None:
            raise ValueError("empty CSV")
        return sum(1 for _ in rows)


def discover_systems():
    systems = {path.name for path in (ROOT / "scores").glob("*") if path.is_dir()}
    for path in (ROOT / "results").glob("*"):
        if (path / "config.yaml").is_file() or (path / "model_weights.pt").is_file():
            systems.add(path.name)
    return sorted(systems)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("systems", nargs="*", help="System names (default: auto-discover)")
    parser.add_argument("--datasets", nargs="+", help="Dataset names (default: all protocols)")
    args = parser.parse_args()

    protocols = {}
    for path in sorted((ROOT / "protocols_eval").glob("*_eval.csv")):
        name = path.stem.removesuffix("_eval")
        protocols[PROTOCOL_DATASET_NAMES.get(name, name)] = path
    if not protocols:
        parser.error("no evaluation protocols found in protocols_eval")

    datasets = args.datasets or list(protocols)
    unknown = sorted(set(datasets) - protocols.keys())
    if unknown:
        parser.error(f"no evaluation protocol for {', '.join(unknown)}")
    systems = args.systems or discover_systems()
    if not systems:
        parser.error("no systems found in scores or results")

    expected_rows = {}
    for dataset in dict.fromkeys(datasets):
        path = protocols[dataset]
        try:
            expected_rows[dataset] = count_rows(path)
        except (OSError, ValueError, csv.Error) as error:
            parser.error(f"{path}: {error}")

    for system in systems:
        missing = []
        issues = []
        complete = 0
        for dataset, expected in expected_rows.items():
            path = ROOT / "scores" / system / dataset / "score_fp.csv"
            try:
                actual = count_rows(path)
            except FileNotFoundError:
                missing.append(dataset)
            except (OSError, ValueError, csv.Error) as error:
                issues.append(f"{dataset}: {error}")
            else:
                if actual == expected:
                    complete += 1
                else:
                    issues.append(f"{dataset}: {actual:,} rows, expected {expected:,}")

        print(f"{system}  {complete}/{len(expected_rows)} complete"
              f"  |  {len(missing)} missing  |  {len(issues)} with issues")
        if missing:
            print(f"  Missing: {', '.join(missing)}")
        for issue in issues:
            print(f"  {issue}")


if __name__ == "__main__":
    main()
