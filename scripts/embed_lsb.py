"""
embed_lsb.py - LSB steganography core module
=============================================

Top-level defaults (change these to affect all calls):
  BITS_PER_CHANNEL = 1 or 2
  EMBED_MODE       = "sequential" | "uniform" | "row"

Per-call overrides via keyword arguments are also supported.

EMBED_MODE options:
  sequential - fill pixels from top-left corner onwards
  uniform    - spread bits evenly across the entire image
  row        - cycle through rows, distributing bits one row at a time
"""

import numpy as np
from PIL import Image
from pathlib import Path

# ── Default configuration ─────────────────────────────────────────────────────
BITS_PER_CHANNEL = 2
EMBED_MODE       = "sequential"
DELIMITER        = "<<END>>"

# For uniform/row modes, the first 32 bits store the total number of
# payload bits (as a big-endian uint32). This is written at sequential
# slot indices 0..31 so extract() can reconstruct the same slot spacing.
_HEADER_BITS = 32


# ── Bit conversion ────────────────────────────────────────────────────────────

def _text_to_bits(text):
    bits = []
    for byte in text.encode("ascii", errors="replace"):
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)
    return bits


def _bits_to_text(bits):
    chars = []
    for i in range(0, len(bits) - 7, 8):
        byte = 0
        for j in range(8):
            byte = (byte << 1) | bits[i + j]
        chars.append(chr(byte))
    return "".join(chars)


def _int_to_bits32(n):
    """Convert an integer to a 32-bit big-endian bit list."""
    return [(n >> (31 - i)) & 1 for i in range(32)]


def _bits32_to_int(bits):
    """Convert a 32-bit bit list to an integer."""
    n = 0
    for b in bits[:32]:
        n = (n << 1) | int(b)
    return n


# ── Index generation ──────────────────────────────────────────────────────────

def _get_slots(n_slots, total_slots, h, w, mode):
    """
    Return a list of n_slots channel-slot indices.

    sequential : 0, 1, 2, ... (top-left first)
    uniform    : evenly spaced, step = total_slots / n_slots
    row        : cycle through rows, one slot per row per pass
    """
    if mode == "sequential":
        return list(range(n_slots))

    elif mode == "uniform":
        if n_slots >= total_slots:
            return list(range(total_slots))
        step = total_slots / n_slots
        return [int(i * step) for i in range(n_slots)]

    elif mode == "row":
        channels_per_row = w * 3
        indices  = []
        row      = 0
        col_slot = 0
        for _ in range(n_slots):
            indices.append(row * channels_per_row + col_slot)
            row = (row + 1) % h
            if row == 0:
                col_slot += 1
        return indices

    else:
        raise ValueError(
            f"Unknown mode '{mode}'. Choose: sequential | uniform | row"
        )


# ── Low-level read / write ────────────────────────────────────────────────────

def _write_bits_at(flat, bits, slots, bpc):
    if bpc == 1:
        for slot, bit in zip(slots, bits):
            flat[slot] = (flat[slot] & 0b11111110) | bit
    elif bpc == 2:
        if len(bits) % 2 != 0:
            bits = bits + [0]
        for pair_i, slot in enumerate(slots):
            idx = pair_i * 2
            if idx + 1 >= len(bits):
                break
            flat[slot] = (flat[slot] & 0b11111100) | (bits[idx] << 1) | bits[idx + 1]
    else:
        raise ValueError(f"bpc must be 1 or 2, got {bpc}")


def _read_bits_at(flat, slots, bpc):
    bits = []
    if bpc == 1:
        for slot in slots:
            bits.append(int(flat[slot] & 1))
    elif bpc == 2:
        for slot in slots:
            bits.append(int((flat[slot] >> 1) & 1))
            bits.append(int(flat[slot] & 1))
    else:
        raise ValueError(f"bpc must be 1 or 2, got {bpc}")
    return bits


# ── Public API ────────────────────────────────────────────────────────────────

def get_capacity(image_path, bits_per_channel=None):
    """Return the maximum number of characters that can be embedded."""
    bpc = bits_per_channel if bits_per_channel is not None else BITS_PER_CHANNEL
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    return (w * h * 3 * bpc) // 8 - len(DELIMITER)


def embed(image_path, output_path, text,
          bits_per_channel=None, mode=None):
    """
    Embed text into a cover image.

    For uniform and row modes, a 32-bit header is prepended to store
    the payload length, so extract() can reconstruct the exact slot spacing.

    Args:
        image_path       : path to the cover image
        output_path      : path to save the stego PNG
        text             : the secret text to embed
        bits_per_channel : 1 or 2  (default: BITS_PER_CHANNEL)
        mode             : sequential | uniform | row  (default: EMBED_MODE)

    Returns dict:
        success, chars_embedded, capacity, image_size,
        bits_per_channel, mode, error
    """
    bpc   = bits_per_channel if bits_per_channel is not None else BITS_PER_CHANNEL
    emode = mode             if mode             is not None else EMBED_MODE

    try:
        img    = Image.open(image_path).convert("RGB")
        pixels = np.array(img, dtype=np.uint8)
        h, w, _ = pixels.shape
        total_slots   = h * w * 3
        capacity_bits = total_slots * bpc

        payload_bits  = _text_to_bits(text + DELIMITER)
        n_payload_bits = len(payload_bits)

        if emode == "sequential":
            # No header needed; extraction reads sequentially until delimiter
            all_bits    = payload_bits
            n_slots     = (len(all_bits) + bpc - 1) // bpc
            if n_payload_bits > capacity_bits:
                raise ValueError("Text too long for this image")
            slots = _get_slots(n_slots, total_slots, h, w, emode)
            flat  = pixels.flatten().astype(np.uint8)
            _write_bits_at(flat, all_bits, slots, bpc)

        else:
            # uniform / row: embed a 32-bit header at sequential slots 0..N
            # then embed payload at mode-distributed slots starting after header
            header_bits   = _int_to_bits32(n_payload_bits)
            header_slots  = _get_slots(
                (len(header_bits) + bpc - 1) // bpc,
                total_slots, h, w, "sequential"
            )
            header_slot_count = len(header_slots)

            # Payload slots start after the header slots
            remaining_slots = total_slots - header_slot_count
            n_payload_slots = (n_payload_bits + bpc - 1) // bpc

            if n_payload_bits > remaining_slots * bpc:
                raise ValueError("Text too long for this image")

            # Generate payload slots from the non-header region
            payload_slots_raw = _get_slots(
                n_payload_slots, remaining_slots, h, w, emode
            )
            # Offset by header_slot_count so they don't overlap
            payload_slots = [s + header_slot_count for s in payload_slots_raw]

            flat = pixels.flatten().astype(np.uint8)
            _write_bits_at(flat, header_bits,   header_slots,  bpc)
            _write_bits_at(flat, payload_bits,  payload_slots, bpc)

        stego = Image.fromarray(flat.reshape(h, w, 3).astype(np.uint8), "RGB")
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        stego.save(str(output_path), format="PNG")

        return {
            "success": True, "chars_embedded": len(text),
            "capacity": capacity_bits // 8,
            "image_size": (w, h), "bits_per_channel": bpc,
            "mode": emode, "error": None
        }

    except Exception as e:
        return {
            "success": False, "chars_embedded": 0, "capacity": 0,
            "image_size": (0, 0), "bits_per_channel": bpc,
            "mode": emode, "error": str(e)
        }


def extract(image_path, bits_per_channel=None, mode=None):
    """
    Extract hidden text from a stego image.

    bits_per_channel and mode MUST match what was used during embed.

    Returns dict:
        success, text, error
    """
    bpc   = bits_per_channel if bits_per_channel is not None else BITS_PER_CHANNEL
    emode = mode             if mode             is not None else EMBED_MODE

    try:
        img    = Image.open(image_path).convert("RGB")
        pixels = np.array(img, dtype=np.uint8)
        h, w, _ = pixels.shape
        flat        = pixels.flatten().astype(np.uint8)
        total_slots = h * w * 3

        if emode == "sequential":
            # Read all bits sequentially, delimiter marks the end
            all_slots = _get_slots(total_slots, total_slots, h, w, "sequential")
            all_bits  = _read_bits_at(flat, all_slots, bpc)
            raw_text  = _bits_to_text(all_bits)

        else:
            # Read 32-bit header from sequential slots to get payload length
            header_slot_count = (32 + bpc - 1) // bpc
            header_slots = _get_slots(
                header_slot_count, total_slots, h, w, "sequential"
            )
            header_bits    = _read_bits_at(flat, header_slots, bpc)
            n_payload_bits = _bits32_to_int(header_bits[:32])

            # Sanity check
            if n_payload_bits <= 0 or n_payload_bits > total_slots * bpc:
                return {"success": False, "text": None,
                        "error": "Invalid header. Wrong mode or bits_per_channel?"}

            n_payload_slots    = (n_payload_bits + bpc - 1) // bpc
            remaining_slots    = total_slots - header_slot_count
            payload_slots_raw  = _get_slots(
                n_payload_slots, remaining_slots, h, w, emode
            )
            payload_slots = [s + header_slot_count for s in payload_slots_raw]
            payload_bits  = _read_bits_at(flat, payload_slots, bpc)
            raw_text      = _bits_to_text(payload_bits[:n_payload_bits])

        if DELIMITER in raw_text:
            return {"success": True, "text": raw_text.split(DELIMITER)[0], "error": None}
        else:
            return {"success": False, "text": None, "error": "Delimiter not found."}

    except Exception as e:
        return {"success": False, "text": None, "error": str(e)}


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import argparse

    parser = argparse.ArgumentParser(description="LSB Steganography Tool")
    parser.add_argument("action", choices=["embed", "extract", "capacity"])
    parser.add_argument("input",  help="Input image path")
    parser.add_argument("output", nargs="?", help="Output image path (embed only)")
    parser.add_argument("--text", "-t", help="Text to embed")
    parser.add_argument("--bits", "-b", type=int, default=BITS_PER_CHANNEL,
                        choices=[1, 2], help="Bits per channel (default: %(default)s)")
    parser.add_argument("--mode", "-m", default=EMBED_MODE,
                        choices=["sequential", "uniform", "row"],
                        help="Embed mode (default: %(default)s)")
    args = parser.parse_args()

    if args.action == "capacity":
        cap = get_capacity(args.input, bits_per_channel=args.bits)
        print(f"Capacity ({args.bits}-bit): {cap} characters")

    elif args.action == "embed":
        if not args.output or not args.text:
            print("Usage: embed_lsb.py embed <input> <output> --text <text> [--bits 1|2] [--mode sequential|uniform|row]")
            sys.exit(1)
        result = embed(args.input, args.output, args.text,
                       bits_per_channel=args.bits, mode=args.mode)
        if result["success"]:
            print(f"OK  {result['chars_embedded']} chars  bits={result['bits_per_channel']}  mode={result['mode']}")
        else:
            print(f"FAILED: {result['error']}")

    elif args.action == "extract":
        result = extract(args.input, bits_per_channel=args.bits, mode=args.mode)
        if result["success"]:
            print(f"OK  extracted:\n{result['text'][:300]}")
        else:
            print(f"FAILED: {result['error']}")
