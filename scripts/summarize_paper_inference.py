#!/usr/bin/env python3
"""Print a Markdown table of inference coverage for the paper."""

import csv
import re
import sys
from collections import Counter

import yaml

from paper_tables import experiments
from summarize_inference import ROOT, count_rows


TABLE_LABELS = {
    1: "XLS-R 300M standard and aligned",
    2: "Static weight settings",
    3: "PLS",
    4: "Standard and PLS on 8 datasets",
    5: "Study setup",
    6: "Study setup",
    7: "Study setup",
    8: "Training corpus comparison",
    9: "Backbone comparison",
    30: "PLS decay sweep",
    31: "Static weight settings",
    32: "Equal and aligned-only supervision",
}


def table_pairs(spec):
    launcher = (ROOT / "scripts" / "submit_inf.sh").read_text()
    default_args = re.search(r"^\s+set -- ([^\n]+)$", launcher, re.MULTILINE)
    if default_args is None:
        raise ValueError("Could not find the default dataset list in scripts/submit_inf.sh")
    defaults = default_args[1].split()

    pairs = {}
    for table in spec["tables"].keys() | spec["backbones"].keys():
        datasets = spec["eval_datasets"].get(table, defaults)
        systems = {
            f"paper-{spec['backbones'][backbone][0]}-{kind}-rho{rho}-k{decay}-{corpus}"
            for backbone, kind, rho, decay, corpus in experiments(table, spec)
        }
        pairs[table] = {(system, dataset) for system in systems for dataset in datasets}
    return pairs


def logged_pairs(pairs):
    """Find dataset-specific logs and datasets named in grouped stdout."""
    logged = set()
    systems = {system for system, _ in pairs}
    scripts = ROOT / "scripts"
    for system in systems:
        prefix = f"log_inf_{system}_"
        for path in scripts.glob(f"{prefix}*"):
            group = path.name.removeprefix(prefix).removesuffix("_err")
            if (system, group) in pairs:
                logged.add((system, group))
            elif path.name == f"{prefix}other":
                datasets = re.findall(
                    r"^Evaluating\s+([^\s]+)", path.read_text(errors="replace"), re.MULTILINE
                )
                logged.update((system, dataset) for dataset in datasets)
    return logged


def check_score(system, dataset, expected):
    path = ROOT / "scores" / system / dataset / "score_fp.csv"
    try:
        actual = count_rows(path)
    except FileNotFoundError:
        return "missing"
    except (ValueError, csv.Error) as error:
        print(f"{path}: {error}", file=sys.stderr)
        return "mismatch"
    return "matching" if actual == expected else "mismatch"


def main():
    spec = yaml.safe_load((ROOT / "scripts" / "paper_tables.yaml").read_text())
    catalog = yaml.safe_load((ROOT / "datasets.yaml").read_text())["datasets"]
    per_table = table_pairs(spec)
    all_pairs = set().union(*per_table.values())
    logged = logged_pairs(all_pairs)
    expected = {
        dataset: count_rows(ROOT / catalog[dataset]["protocol_path"])
        for dataset in sorted({dataset for _, dataset in all_pairs})
    }
    statuses = {
        pair: check_score(*pair, expected[pair[1]])
        for pair in sorted(all_pairs)
    }

    print("| Paper table | Runs | Expected | Logged | Matching | Row mismatch | Missing |")
    print("|---:|---|---:|---:|---:|---:|---:|")
    for table in sorted(per_table.keys() | TABLE_LABELS.keys()):
        label = TABLE_LABELS[table] if table in TABLE_LABELS else spec["backbones"][table][0]
        pairs = per_table.get(table)
        if pairs is None:
            print(f"| {table} | {label} | — | — | — | — | — |")
            continue
        counts = Counter(statuses[pair] for pair in pairs)
        print(
            f"| {table} | {label} | {len(pairs)} | {len(pairs & logged)} | "
            f"{counts['matching']} | {counts['mismatch']} | {counts['missing']} |"
        )


if __name__ == "__main__":
    main()
