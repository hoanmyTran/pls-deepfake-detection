#!/usr/bin/env python3
"""Stage complete runs from results/ in result_hg/ for manual transfer."""

import argparse
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def run_files(run):
    pointer = run / "best_checkpoint.txt"
    if not pointer.is_file():
        raise ValueError("missing best_checkpoint.txt")

    reference = pointer.read_text(encoding="utf-8").strip()
    filename = Path(reference).name
    if not filename.endswith(".ckpt") or len(reference.splitlines()) != 1:
        raise ValueError("best_checkpoint.txt must name a single .ckpt file")

    # Training writes absolute paths. Use the filename within this run so the
    # upload also works after moving the checkout to another machine.
    checkpoint = run / filename
    if not checkpoint.is_file() or checkpoint.resolve().parent != run.resolve():
        raise ValueError(f"checkpoint listed in best_checkpoint.txt is missing from the run: {filename}")

    files = (pointer, checkpoint, run / "config.yaml", ROOT / "scripts" / f"log_{run.name}")
    for path in files:
        if not path.is_file():
            raise ValueError(f"missing {path.relative_to(ROOT)}")
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="List runs and copy size without writing")
    args = parser.parse_args()

    results = ROOT / "results"
    destination = ROOT / "result_hg"
    count = 0
    total_bytes = 0
    for directory, subdirs, filenames in os.walk(results):
        subdirs[:] = sorted(name for name in subdirs if name != "tmp")
        run = Path(directory)
        if not {"best_checkpoint.txt", "config.yaml"}.intersection(filenames):
            continue

        relative = run.relative_to(results)
        try:
            files = run_files(run)
            total_bytes += sum(path.stat().st_size for path in files)
        except (OSError, ValueError) as error:
            print(f"Skipping {relative}: {error}", file=sys.stderr)
            continue

        target = destination / relative
        print(f"  {target.relative_to(ROOT)}", flush=True)
        if not args.dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            # Finish all copies before publishing files to the run directory.
            with TemporaryDirectory(prefix=".stage-", dir=target.parent) as temporary:
                for source in files:
                    shutil.copy2(source, temporary)
                target.mkdir(exist_ok=True)
                # Publish the pointer last, after its checkpoint is available.
                for source in (*files[1:], files[0]):
                    (Path(temporary) / source.name).replace(target / source.name)
        count += 1

    if not count:
        parser.error(f"no complete runs found in {results}")
    action = "Would stage" if args.dry_run else "Staged"
    print(f"{action} {count} run(s), {total_bytes / 1024**3:.2f} GiB")


if __name__ == "__main__":
    main()
