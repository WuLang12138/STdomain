"""Extract text from a PDF while preserving per-page anchors."""

from __future__ import annotations

import argparse
from pathlib import Path

from pypdf import PdfReader


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    reader = PdfReader(args.pdf)
    parts: list[str] = []
    for page_number, page in enumerate(reader.pages, start=1):
        parts.append(f"\n\n===== PAGE {page_number} =====\n\n")
        parts.append(page.extract_text() or "")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(parts), encoding="utf-8")
    print(f"pages={len(reader.pages)} output={args.output}")


if __name__ == "__main__":
    main()
