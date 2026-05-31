"""
generate_synthetic.py - Generate synthetic flat-color images
============================================================
Creates random geometric shapes (rectangles, circles, triangles, polygons)
on flat backgrounds. Every region is filled with an exact, constant color,
so the least significant bit is clean (all zeros) before any LSB embedding.

This is useful for verifying that the detection model and pipeline work:
on synthetic images, the only LSB variation comes from the embedded data,
making the steganography signal easy to learn.

NOTE: A model trained only on synthetic images will NOT generalize to real
photos, because real photos have natural sensor/compression noise in the LSB.
Use synthetic images as a controlled sanity check, not as the final dataset.

Usage:
  python scripts/generate_synthetic.py
  python scripts/generate_synthetic.py --count 2500
  python scripts/generate_synthetic.py --count 2500 --size 256 --shapes 6
"""

import random
import argparse
from pathlib import Path

from PIL import Image, ImageDraw
from tqdm import tqdm

ROOT     = Path(__file__).parent.parent
DATA_RAW = ROOT / "data" / "raw"


def random_color():
    """Return a random RGB tuple with exact integer values."""
    return (random.randint(0, 255),
            random.randint(0, 255),
            random.randint(0, 255))


def draw_random_shape(draw, w, h):
    """Draw one random shape with a flat fill color."""
    shape_type = random.choice(["rectangle", "ellipse", "triangle", "polygon"])
    color = random_color()

    # Random bounding box
    x0 = random.randint(0, w - 2)
    y0 = random.randint(0, h - 2)
    x1 = random.randint(x0 + 1, w - 1)
    y1 = random.randint(y0 + 1, h - 1)

    if shape_type == "rectangle":
        draw.rectangle([x0, y0, x1, y1], fill=color)

    elif shape_type == "ellipse":
        draw.ellipse([x0, y0, x1, y1], fill=color)

    elif shape_type == "triangle":
        pts = [
            (random.randint(0, w - 1), random.randint(0, h - 1)),
            (random.randint(0, w - 1), random.randint(0, h - 1)),
            (random.randint(0, w - 1), random.randint(0, h - 1)),
        ]
        draw.polygon(pts, fill=color)

    elif shape_type == "polygon":
        n_pts = random.randint(4, 7)
        pts = [
            (random.randint(0, w - 1), random.randint(0, h - 1))
            for _ in range(n_pts)
        ]
        draw.polygon(pts, fill=color)


def generate_one(path, w, h, n_shapes):
    """Generate a single synthetic image and save it as PNG."""
    bg = random_color()
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)
    for _ in range(n_shapes):
        draw_random_shape(draw, w, h)
    img.save(str(path), format="PNG")


def generate(count, size, max_shapes, seed, out_dir):
    random.seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating {count} synthetic images")
    print(f"  Size       : {size}x{size}")
    print(f"  Max shapes : {max_shapes} per image")
    print(f"  Output dir : {out_dir}")
    print(f"  Seed       : {seed}")
    print("-" * 50)

    for i in tqdm(range(count), desc="Generating"):
        n_shapes = random.randint(1, max_shapes)
        path = out_dir / f"synth_{i:05d}.png"
        generate_one(path, size, size, n_shapes)

    print("-" * 50)
    print(f"Done. {count} images saved to {out_dir}")
    print()
    print("Next steps:")
    print("  python scripts/prepare_dataset.py --bits 1")
    print("  python scripts/verify_dataset.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic flat-color images")
    parser.add_argument("--count",  type=int, default=2500,
                        help="Number of images to generate (default: 2500)")
    parser.add_argument("--size",   type=int, default=128,
                        help="Image width and height in pixels (default: 128)")
    parser.add_argument("--shapes", type=int, default=5,
                        help="Maximum number of shapes per image (default: 5)")
    parser.add_argument("--seed",   type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--output", type=str, default=str(DATA_RAW),
                        help="Output directory (default: data/raw)")
    args = parser.parse_args()

    generate(
        count=args.count,
        size=args.size,
        max_shapes=args.shapes,
        seed=args.seed,
        out_dir=args.output,
    )
