#!/usr/bin/env python3
"""Archive ./scores and sync the archives to Hugging Face."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile


BUCKET = "hf://buckets/pls-deepfake-detection/pls-deepfake-detection-scores"


def raise_walk_error(error):
    raise error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-only", action="store_true", help="Skip bucket sync")
    args = parser.parse_args()

    source = Path("scores")
    destination = Path("scores_hg")
    if not source.is_dir():
        parser.error("Run from a directory containing ./scores.")
    if not args.archive_only and shutil.which("hf") is None:
        parser.error("Install the Hugging Face CLI with bucket support or use --archive-only.")

    count = 0
    with tempfile.TemporaryDirectory(prefix=".scores_hg-", dir=".") as staging:
        temporary_archive = Path(staging) / "score.tar.gz"
        for directory, _, filenames in os.walk(source, onerror=raise_walk_error):
            directory = Path(directory)
            output_dir = destination / directory.relative_to(source)
            output_dir.mkdir(parents=True, exist_ok=True)
            for filename in filenames:
                csv_path = directory / filename
                if csv_path.suffix != ".csv" or not csv_path.is_file():
                    continue
                with tarfile.open(temporary_archive, "w:gz", dereference=True) as archive:
                    archive.add(csv_path, arcname=filename)
                temporary_archive.replace(output_dir / f"{filename}.tar.gz")
                count += 1

    print(f"Created {count} archives in {destination}", flush=True)
    if not args.archive_only:
        subprocess.run(
            ["hf", "buckets", "sync", str(destination), BUCKET, "--include", "*.csv.tar.gz"],
            check=True,
        )


if __name__ == "__main__":
    main()
