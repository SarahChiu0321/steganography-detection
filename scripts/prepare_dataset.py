"""
prepare_dataset.py - Dataset generation, splitting, and label output
"""

import json
import random
import shutil
import argparse
import logging
import sys
from pathlib import Path
from datetime import datetime
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from embed_lsb import embed, get_capacity

ROOT        = Path(__file__).parent.parent
DATA_RAW    = ROOT / "data" / "raw"
DATA_COVER  = ROOT / "data" / "cover"
DATA_STEGO  = ROOT / "data" / "stego"
CORPUS_FILE = ROOT / "corpus" / "corpus.txt"
DATASET_DIR = ROOT / "dataset"
LABELS_OUT  = ROOT / "labels.json"
LOG_DIR     = ROOT / "logs"

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

DEFAULT_CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "Steganography is the practice of concealing messages within other data.",
    "In cryptography we trust, in steganography we hide.",
    "Every pixel tells a story that only the trained eye can read.",
    "Machine learning models can detect subtle statistical anomalies in images.",
    "The LSB method replaces the least significant bit of each color channel.",
    "A stego image looks identical to the original to the human eye.",
    "Neural networks excel at detecting patterns invisible to human observers.",
    "The boundary between security and privacy is often blurred.",
    "Data concealment has been used since ancient times in various forms.",
]


def setup_logger():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOG_DIR / f"prepare_{timestamp}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf-8"), logging.StreamHandler()]
    )
    return logging.getLogger(__name__)


def load_corpus():
    if CORPUS_FILE.exists():
        sentences = [l.strip() for l in CORPUS_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
        if sentences:
            return sentences
    return DEFAULT_CORPUS


def pick_text_for_image(image_path, corpus):
    capacity = get_capacity(image_path)
    random.shuffle(corpus)
    text_parts, total_len = [], 0
    for sentence in corpus:
        if total_len + len(sentence) + 1 > capacity:
            break
        text_parts.append(sentence)
        total_len += len(sentence) + 1
    if not text_parts and corpus:
        text_parts.append(corpus[0][:capacity - 10])
    return " ".join(text_parts)


def is_valid_image(path, min_pixels=1024):
    try:
        img = Image.open(path)
        w, h = img.size
        return w * h >= min_pixels
    except Exception:
        return False


def split_indices(n, train_r, val_r):
    indices = list(range(n))
    random.shuffle(indices)
    train_end = int(n * train_r)
    val_end = train_end + int(n * val_r)
    return indices[:train_end], indices[train_end:val_end], indices[val_end:]


def prepare_dataset(raw_dir=DATA_RAW, train_ratio=0.70, val_ratio=0.15, seed=42, skip_existing=True,
                    bits_per_channel=None, embed_mode=None):
    logger = setup_logger()
    random.seed(seed)
    logger.info("Dataset preparation started")

    all_images = sorted([p for p in Path(raw_dir).iterdir() if p.suffix.lower() in SUPPORTED_EXTS])
    if not all_images:
        logger.error(f"No images found in {raw_dir}")
        return

    valid_images = [p for p in tqdm(all_images, desc="Validating") if is_valid_image(p)]
    logger.info(f"Valid images: {len(valid_images)}")

    if len(valid_images) < 2:
        logger.error("Need at least 2 valid images.")
        return

    corpus = load_corpus()
    random.shuffle(valid_images)
    mid = len(valid_images) // 2
    cover_sources = valid_images[:mid]
    stego_sources = valid_images[mid:mid + len(cover_sources)]

    DATA_COVER.mkdir(parents=True, exist_ok=True)
    DATA_STEGO.mkdir(parents=True, exist_ok=True)

    cover_paths = []
    for src in tqdm(cover_sources, desc="Generating covers"):
        dst = DATA_COVER / (src.stem + ".png")
        if skip_existing and dst.exists():
            cover_paths.append(dst)
            continue
        try:
            Image.open(src).convert("RGB").save(str(dst), format="PNG")
            cover_paths.append(dst)
        except Exception as e:
            logger.warning(f"Skipping {src.name}: {e}")

    stego_paths = []
    for src in tqdm(stego_sources, desc="LSB embedding"):
        dst = DATA_STEGO / (src.stem + "_stego.png")
        if skip_existing and dst.exists():
            stego_paths.append(dst)
            continue
        result = embed(src, dst, pick_text_for_image(src, corpus.copy()),
                       bits_per_channel=bits_per_channel, mode=embed_mode)
        if result["success"]:
            stego_paths.append(dst)
        else:
            logger.warning(f"Embed failed for {src.name}: {result['error']}")

    n = min(len(cover_paths), len(stego_paths))
    cover_paths, stego_paths = cover_paths[:n], stego_paths[:n]
    logger.info(f"Balanced: {n} cover + {n} stego = {n * 2} total")

    c_train, c_val, c_test = split_indices(n, train_ratio, val_ratio)
    s_train, s_val, s_test = split_indices(n, train_ratio, val_ratio)
    splits = {"train": (c_train, s_train), "val": (c_val, s_val), "test": (c_test, s_test)}

    labels = {
        "metadata": {
            "created_at": datetime.now().isoformat(), "seed": seed,
            "total_images": n * 2, "cover_count": n, "stego_count": n,
            "split_ratio": {"train": train_ratio, "val": val_ratio, "test": round(1 - train_ratio - val_ratio, 2)},
            "lsb_bits_per_channel": bits_per_channel or 2,
            "lsb_embed_mode": embed_mode or "sequential",
            "label_map": {"cover": 0, "stego": 1},
        },
        "train": [], "val": [], "test": []
    }

    for split_name, (cidx, sidx) in splits.items():
        cover_dir = DATASET_DIR / split_name / "cover"
        stego_dir = DATASET_DIR / split_name / "stego"
        cover_dir.mkdir(parents=True, exist_ok=True)
        stego_dir.mkdir(parents=True, exist_ok=True)
        entries = []
        for i in cidx:
            src = cover_paths[i]
            dst = cover_dir / src.name
            shutil.copy2(src, dst)
            entries.append({"filename": str(dst.relative_to(ROOT)), "label": 0, "label_name": "cover", "split": split_name, "source": src.name})
        for i in sidx:
            src = stego_paths[i]
            dst = stego_dir / src.name
            shutil.copy2(src, dst)
            entries.append({"filename": str(dst.relative_to(ROOT)), "label": 1, "label_name": "stego", "split": split_name, "source": src.name})
        labels[split_name] = entries
        logger.info(f"  {split_name}: {sum(1 for e in entries if e['label']==0)} cover + {sum(1 for e in entries if e['label']==1)} stego")

    LABELS_OUT.write_text(json.dumps(labels, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info(f"labels.json saved to: {LABELS_OUT}")
    logger.info("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=str, default=str(DATA_RAW))
    parser.add_argument("--ratio", type=float, nargs=3, default=[0.70, 0.15, 0.15])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-skip", action="store_true")
    parser.add_argument("--bits", type=int, default=None, choices=[1, 2],
                        help="Bits per channel (1 or 2, default: uses embed_lsb.py setting)")
    parser.add_argument("--mode", type=str, default=None,
                        choices=["sequential", "uniform", "row"],
                        help="Embed mode (default: uses embed_lsb.py setting)")
    args = parser.parse_args()
    train_r, val_r, test_r = args.ratio
    if abs(train_r + val_r + test_r - 1.0) > 0.01:
        print("Error: ratios must sum to 1.0")
        sys.exit(1)
    prepare_dataset(raw_dir=Path(args.raw), train_ratio=train_r, val_ratio=val_r,
                    seed=args.seed, skip_existing=not args.no_skip,
                    bits_per_channel=args.bits, embed_mode=args.mode)
