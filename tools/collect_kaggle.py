"""Verify a downloaded Kaggle output, then place new runs in the agreed local tree."""

import argparse
import shutil

from fakeddit_v3.common import safe_path, verify_files


def collect(source, destination):
    source, destination = safe_path(source), safe_path(destination)
    candidates = sorted((source / "results").glob("*/*/*/*"))
    candidates += sorted((source / "artifacts/fakeddit_v3/studies").glob("*"))
    moves = []
    for folder in candidates:
        if not folder.is_dir() or not folder.resolve().is_relative_to(source):
            raise ValueError("Invalid returned run path")
        verify_files(folder)
        target = destination / folder.relative_to(source)
        if target.exists():
            raise FileExistsError(target)
        moves.append((folder, target))
    if not moves:
        raise ValueError("No v3 study results in the downloaded output")
    # Validate every run and collision before moving any directory.
    for folder, target in moves:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(folder), str(target))
        print(target)
    return len(moves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--destination", default=".")
    args = parser.parse_args()
    collect(args.input, args.destination)
