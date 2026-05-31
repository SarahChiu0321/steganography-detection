"""
verify_dataset.py - Dataset integrity verification
"""

import json
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from embed_lsb import extract as lsb_extract

ROOT       = Path(__file__).parent.parent
LABELS_OUT = ROOT / "labels.json"


def verify(sample_n=5):
    print("Dataset verification started")
    print("-" * 50)

    if not LABELS_OUT.exists():
        print(f"ERROR: {LABELS_OUT} not found. Run prepare_dataset.py first.")
        return

    with open(LABELS_OUT, encoding="utf-8") as f:
        labels = json.load(f)

    meta = labels.get("metadata", {})
    bits = meta.get("lsb_bits_per_channel", 2)
    mode = meta.get("lsb_embed_mode", "sequential")
    print(f"Created at  : {meta.get('created_at', 'N/A')}")
    print(f"Total images: {meta.get('total_images', 'N/A')}")
    print(f"LSB settings: {bits}-bit, mode={mode}\n")

    total_ok = total_missing = 0
    for split in ["train", "val", "test"]:
        entries = labels.get(split, [])
        if not entries:
            continue
        n_cover = sum(1 for e in entries if e["label"] == 0)
        n_stego = sum(1 for e in entries if e["label"] == 1)
        missing = [e for e in entries if not (ROOT / e["filename"]).exists()]
        total_ok += len(entries) - len(missing)
        total_missing += len(missing)
        balance = abs(n_cover - n_stego) / max(n_cover + n_stego, 1)
        print(f"[{split.upper()}]")
        print(f"  Cover: {n_cover} | Stego: {n_stego} | Total: {len(entries)}")
        print(f"  Balance: {'OK' if balance < 0.05 else 'IMBALANCED'}")
        if missing:
            print(f"  MISSING: {len(missing)} files")
        print()

    print(f"Summary: {total_ok} OK / {total_missing} missing")

    if sample_n > 0:
        import random
        print(f"\nSpot-checking LSB extraction on {sample_n} stego images...")
        stego_entries = [e for split in ["train", "val", "test"]
                         for e in labels.get(split, [])
                         if e["label"] == 1 and (ROOT / e["filename"]).exists()]
        random.shuffle(stego_entries)
        ok = fail = 0
        for entry in stego_entries[:sample_n]:
            path = ROOT / entry["filename"]
            result = lsb_extract(path, bits_per_channel=bits, mode=mode)
            if result["success"] and result["text"]:
                ok += 1
                print(f"  OK   {path.name}: \"{result['text'][:60]}\"")
            else:
                fail += 1
                print(f"  FAIL {path.name}: {result['error']}")
        print(f"\nExtraction: {ok}/{min(sample_n, len(stego_entries))} successful")

    print("\n" + "-" * 50)
    print("Verification passed." if total_missing == 0 else "Verification failed. Re-run prepare_dataset.py.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extract-sample", type=int, default=5)
    args = parser.parse_args()
    verify(sample_n=args.extract_sample)
