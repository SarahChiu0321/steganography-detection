"""
Round-trip test for scripts/embed_lsb.py.

Embeds a text into a random RGB image and extracts it again, for every
combination of bits per channel (1, 2) and embed mode (sequential, uniform,
row). The extracted text must match the original exactly.

Run with either:
    python tests/test_roundtrip.py
    pytest tests/
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import embed_lsb  # noqa: E402

BITS = (1, 2)
MODES = ("sequential", "uniform", "row")
TEXT = "The quick brown fox jumps over the lazy dog. 0123456789 " * 10


def _make_cover(path, size=128, seed=0):
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    Image.fromarray(pixels, "RGB").save(path, format="PNG")


def run_roundtrip(bits, mode, workdir):
    cover = Path(workdir) / "cover.png"
    stego = Path(workdir) / f"stego_{bits}_{mode}.png"
    if not cover.exists():
        _make_cover(cover)

    emb = embed_lsb.embed(str(cover), str(stego), TEXT,
                          bits_per_channel=bits, mode=mode)
    assert emb["success"], f"embed failed ({bits}-bit, {mode}): {emb['error']}"

    ext = embed_lsb.extract(str(stego), bits_per_channel=bits, mode=mode)
    assert ext["success"], f"extract failed ({bits}-bit, {mode}): {ext['error']}"
    assert ext["text"] == TEXT, f"text mismatch ({bits}-bit, {mode})"

    # Each channel value may change by at most 2**bits - 1
    diff = np.abs(np.asarray(Image.open(cover), dtype=int)
                  - np.asarray(Image.open(stego), dtype=int))
    assert diff.max() <= (1 << bits) - 1, f"pixel change too large ({bits}-bit, {mode})"


def test_all_combinations():
    with tempfile.TemporaryDirectory() as d:
        for bits in BITS:
            for mode in MODES:
                run_roundtrip(bits, mode, d)


if __name__ == "__main__":
    failed = 0
    with tempfile.TemporaryDirectory() as d:
        for bits in BITS:
            for mode in MODES:
                try:
                    run_roundtrip(bits, mode, d)
                    print(f"PASS  {bits}-bit  {mode}")
                except AssertionError as e:
                    failed += 1
                    print(f"FAIL  {e}")
    print(f"\n{6 - failed}/6 passed")
    sys.exit(1 if failed else 0)
