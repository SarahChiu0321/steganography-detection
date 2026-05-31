"""
fetch_corpus.py - Download English corpus from Project Gutenberg
================================================================
Downloads public domain books and extracts clean sentences
to be used as LSB embedding material.

Usage:
  python scripts/fetch_corpus.py
  python scripts/fetch_corpus.py --sentences 600
  python scripts/fetch_corpus.py --sentences 1000 --output corpus/corpus.txt
"""

import re
import sys
import time
import random
import argparse
import urllib.request
from pathlib import Path

ROOT        = Path(__file__).parent.parent
CORPUS_FILE = ROOT / "corpus" / "corpus.txt"

# Project Gutenberg public domain book IDs
# These are stable, well-known plain text books
BOOK_IDS = [
    1342,   # Pride and Prejudice - Jane Austen
    11,     # Alice's Adventures in Wonderland - Lewis Carroll
    1661,   # The Adventures of Sherlock Holmes - Arthur Conan Doyle
    74,     # The Adventures of Tom Sawyer - Mark Twain
    98,     # A Tale of Two Cities - Charles Dickens
    1260,   # Jane Eyre - Charlotte Bronte
    2701,   # Moby Dick - Herman Melville
    345,    # Dracula - Bram Stoker
    84,     # Frankenstein - Mary Shelley
    1232,   # The Prince - Niccolo Machiavelli
    2554,   # Crime and Punishment - Fyodor Dostoyevsky
    1400,   # Great Expectations - Charles Dickens
    174,    # The Picture of Dorian Gray - Oscar Wilde
    76,     # Adventures of Huckleberry Finn - Mark Twain
    5200,   # Metamorphosis - Franz Kafka
]

GUTENBERG_URLS = [
    "https://www.gutenberg.org/cache/epub/{id}/pg{id}.txt",
    "https://gutenberg.org/files/{id}/{id}-0.txt",
    "https://gutenberg.org/files/{id}/{id}.txt",
]


def fetch_book(book_id: int) -> str | None:
    """Try to download a book by ID, return raw text or None."""
    for url_template in GUTENBERG_URLS:
        url = url_template.format(id=book_id)
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (corpus-fetcher/1.0)"}
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read()
                try:
                    return raw.decode("utf-8")
                except UnicodeDecodeError:
                    return raw.decode("latin-1")
        except Exception:
            continue
    return None


def strip_gutenberg_header_footer(text: str) -> str:
    """Remove Project Gutenberg boilerplate from the beginning and end."""
    start_markers = [
        "*** START OF THE PROJECT GUTENBERG",
        "*** START OF THIS PROJECT GUTENBERG",
        "*END*THE SMALL PRINT",
    ]
    end_markers = [
        "*** END OF THE PROJECT GUTENBERG",
        "*** END OF THIS PROJECT GUTENBERG",
        "End of the Project Gutenberg",
        "End of Project Gutenberg",
    ]

    start_pos = 0
    for marker in start_markers:
        idx = text.find(marker)
        if idx != -1:
            start_pos = text.find("\n", idx) + 1
            break

    end_pos = len(text)
    for marker in end_markers:
        idx = text.find(marker)
        if idx != -1:
            end_pos = idx
            break

    return text[start_pos:end_pos]


def extract_sentences(text: str, min_len: int = 40, max_len: int = 180) -> list[str]:
    """
    Extract clean sentences from raw book text.
    Filters out chapter headings, short lines, and lines with special characters.
    """
    text = strip_gutenberg_header_footer(text)

    # Normalize whitespace
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)

    # Split into rough sentences by punctuation
    raw_sentences = re.split(r"(?<=[.!?])\s+", text)

    clean = []
    for s in raw_sentences:
        s = s.strip()

        # Length filter
        if len(s) < min_len or len(s) > max_len:
            continue

        # Must be mostly ASCII letters and common punctuation
        non_ascii = sum(1 for c in s if ord(c) > 127)
        if non_ascii > 3:
            continue

        # Skip lines that look like headings or metadata
        if re.match(r"^(chapter|part|book|volume|section|appendix|note)", s, re.IGNORECASE):
            continue

        # Skip lines with too many uppercase letters (likely headings)
        upper_ratio = sum(1 for c in s if c.isalpha() and c.isupper()) / max(sum(1 for c in s if c.isalpha()), 1)
        if upper_ratio > 0.4:
            continue

        # Skip lines with underscores, brackets, or asterisks (formatting)
        if any(c in s for c in ["_", "[", "]", "*", "{"]):
            continue

        # Must contain at least one verb-like word (rough heuristic)
        words = s.split()
        if len(words) < 6:
            continue

        clean.append(s)

    return clean


def fetch_corpus(target_sentences: int = 600, output_path: Path = CORPUS_FILE) -> None:
    print(f"Target: {target_sentences} sentences -> {output_path}")
    print("-" * 50)

    all_sentences = []
    seen = set()
    books_tried = 0

    random.shuffle(BOOK_IDS)

    for book_id in BOOK_IDS:
        if len(all_sentences) >= target_sentences:
            break

        books_tried += 1
        print(f"Downloading book {book_id}... ", end="", flush=True)

        text = fetch_book(book_id)
        if text is None:
            print("FAILED (skipping)")
            continue

        sentences = extract_sentences(text)
        new_count = 0
        for s in sentences:
            if s not in seen:
                seen.add(s)
                all_sentences.append(s)
                new_count += 1

        print(f"OK  (+{new_count} sentences, total: {len(all_sentences)})")

        # Be polite to Gutenberg servers
        time.sleep(1.5)

    if not all_sentences:
        print("\nERROR: Could not download any books. Check your internet connection.")
        print("The existing corpus.txt has been left unchanged.")
        return

    # Shuffle and trim to target
    random.shuffle(all_sentences)
    final = all_sentences[:target_sentences]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(final), encoding="utf-8")

    print("-" * 50)
    print(f"Done. {len(final)} sentences saved to {output_path}")
    print(f"Books downloaded: {books_tried}")

    if len(final) < target_sentences:
        print(f"WARNING: Only got {len(final)} sentences (target was {target_sentences}).")
        print("Try running again or increase the book list.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch English corpus from Project Gutenberg")
    parser.add_argument("--sentences", type=int, default=600,
                        help="Target number of sentences (default: 600)")
    parser.add_argument("--output", type=str, default=str(CORPUS_FILE),
                        help="Output path for corpus.txt")
    args = parser.parse_args()

    fetch_corpus(
        target_sentences=args.sentences,
        output_path=Path(args.output)
    )
