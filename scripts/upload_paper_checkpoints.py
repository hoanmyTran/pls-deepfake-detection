#!/usr/bin/env python3
"""Upload the contents of result_hg/ to a Hugging Face model repository."""

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_id", help="Hugging Face model repository, e.g. owner/pls-checkpoints")
    parser.add_argument("--upload", action="store_true", help="Upload files (default: preview only)")
    args = parser.parse_args()

    parts = args.repo_id.split("/")
    if len(parts) != 2 or not all(parts):
        parser.error("expected a repository ID in OWNER/REPO form")

    folder = ROOT / "result_hg"
    if not folder.is_dir() or not any(path.is_file() for path in folder.rglob("*")):
        parser.error(f"{folder} has no files. Run scripts/stage_checkpoints.py first.")

    print(f"{folder} -> {args.repo_id} (repository root)", flush=True)
    if not args.upload:
        return

    try:
        from huggingface_hub import HfApi
    except ImportError:
        parser.error("--upload requires huggingface_hub in the active Python environment")

    api = HfApi(token=True)
    api.create_repo(args.repo_id, repo_type="model", private=True, exist_ok=True)
    commit = api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=folder,
        commit_message="Upload staged checkpoints",
    )
    print(commit.commit_url)


if __name__ == "__main__":
    main()
