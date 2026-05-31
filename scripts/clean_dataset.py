"""
clean_dataset.py - Safely clean all generated dataset folders
=============================================================
Clears all auto-generated files while keeping:
  - data/raw/     (your original images, never touched)
  - corpus/       (your text corpus)
  - scripts/      (all Python scripts)
  - README.md, requirements.txt

Folders that will be cleared:
  - data/cover/
  - data/stego/
  - dataset/train/cover/
  - dataset/train/stego/
  - dataset/val/cover/
  - dataset/val/stego/
  - dataset/test/cover/
  - dataset/test/stego/
  - logs/
  - labels.json  (deleted)

Usage:
  python scripts/clean_dataset.py
  python scripts/clean_dataset.py --yes   (skip confirmation prompt)
"""

import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).parent.parent

FOLDERS_TO_CLEAN = [
    ROOT / "data" / "cover",
    ROOT / "data" / "stego",
    ROOT / "dataset" / "train" / "cover",
    ROOT / "dataset" / "train" / "stego",
    ROOT / "dataset" / "val"   / "cover",
    ROOT / "dataset" / "val"   / "stego",
    ROOT / "dataset" / "test"  / "cover",
    ROOT / "dataset" / "test"  / "stego",
    ROOT / "logs",
]

FILES_TO_DELETE = [
    ROOT / "labels.json",
]


def count_files(folders: list, files: list) -> int:
    total = 0
    for folder in folders:
        if folder.exists():
            total += sum(1 for f in folder.iterdir() if f.is_file() and f.name != ".gitkeep")
    for f in files:
        if f.exists():
            total += 1
    return total


def clean(skip_confirm: bool = False, include_raw: bool = False) -> None:
    print("Dataset Clean Tool")
    print("-" * 50)
    folders = list(FOLDERS_TO_CLEAN)
    if include_raw:
        folders = [ROOT / "data" / "raw"] + folders
        print("The following will be cleared (INCLUDING data/raw/):")
    else:
        print("The following will be cleared (data/raw/ is NOT touched):")
    print()

    total = 0
    for folder in folders:
        if folder.exists():
            count = sum(1 for f in folder.iterdir() if f.is_file() and f.name != ".gitkeep")
            print(f"  {folder.relative_to(ROOT)}  ({count} files)")
            total += count
        else:
            print(f"  {folder.relative_to(ROOT)}  (folder not found, skipping)")

    for f in FILES_TO_DELETE:
        if f.exists():
            print(f"  {f.relative_to(ROOT)}  (will be deleted)")
            total += 1

    print()
    print(f"Total: {total} files will be removed.")
    print()

    if total == 0:
        print("Nothing to clean. All folders are already empty.")
        return

    if not skip_confirm:
        answer = input("Proceed? Type 'yes' to confirm: ").strip().lower()
        if answer != "yes":
            print("Cancelled. Nothing was deleted.")
            return

    # Clear folders
    deleted = 0
    for folder in folders:
        if not folder.exists():
            continue
        for f in folder.iterdir():
            if f.is_file() and f.name != ".gitkeep":
                f.unlink()
                deleted += 1

    # Delete files
    for f in FILES_TO_DELETE:
        if f.exists():
            f.unlink()
            deleted += 1
            print(f"Deleted: {f.relative_to(ROOT)}")

    print()
    print(f"Done. {deleted} files removed.")
    if not include_raw:
        print("data/raw/ was not touched.")
    print()
    print("Next steps:")
    print("  python scripts/generate_synthetic.py --count 2500")
    print("  python scripts/prepare_dataset.py --bits 1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean generated dataset folders")
    parser.add_argument("--yes", action="store_true", help="Skip confirmation prompt")
    parser.add_argument("--include-raw", action="store_true",
                        help="Also clear data/raw/ (synthetic images can be regenerated)")
    args = parser.parse_args()
    clean(skip_confirm=args.yes, include_raw=args.include_raw)
