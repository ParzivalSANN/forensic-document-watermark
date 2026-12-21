"""CLI to generate page-split synthetic document blocks on disk."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forensic_watermark.data.synthetic_docs import SyntheticDocumentGenerator


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic off-white document dataset")
    parser.add_argument("--output-dir", type=str, default="data/synthetic_docs")
    parser.add_argument("--num-pages", type=int, default=100)
    parser.add_argument("--blocks-per-page", type=int, default=16)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--multi-domain", action="store_true", help="Include multi-domain document themes")
    args = parser.parse_args()

    gen = SyntheticDocumentGenerator()
    counts = gen.generate_dataset_to_disk(
        output_dir=args.output_dir,
        num_pages=args.num_pages,
        blocks_per_page=args.blocks_per_page,
        tile_size=args.tile_size,
        seed=args.seed,
        multi_domain=args.multi_domain,
    )
    print(f"Generated dataset in {args.output_dir}: {counts}")


if __name__ == "__main__":
    main()
