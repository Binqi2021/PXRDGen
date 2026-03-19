#!/usr/bin/env python
"""
Assemble per-sample PNG files into a comparison grid image.

Layout: each row = one sample, columns = gt | baseline | rag_generated | rank1 | rank2 | rank3
Produces one grid per category (improved / non_improved).

Usage:
    python make_comparison_grid.py --png_dir rag_comparison_png --output_dir rag_comparison_grids
"""

import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

COLUMNS = [
    "gt",
    "baseline_generated",
    "rag_generated",
    "retrieved_rank1",
    "retrieved_rank2",
    "retrieved_rank3",
]


def make_grid(sample_dirs: list[Path], output_path: Path, cell_size: int = 300) -> None:
    n_rows = len(sample_dirs)
    n_cols = len(COLUMNS)
    dpi = 300
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(n_cols * cell_size / dpi, n_rows * cell_size / dpi),
        dpi=dpi,
    )
    # Ensure axes is always 2D
    if n_rows == 1:
        axes = [axes]
    if n_cols == 1:
        axes = [[ax] for ax in axes]

    for row, sample_dir in enumerate(sorted(sample_dirs)):
        for col, name in enumerate(COLUMNS):
            ax = axes[row][col]
            ax.axis("off")
            img_path = sample_dir / f"{name}.png"
            if img_path.exists():
                img = mpimg.imread(str(img_path))
                ax.imshow(img)

    plt.subplots_adjust(wspace=0, hspace=0, left=0, right=1, top=1, bottom=0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(output_path), dpi=dpi, bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    print(f"Saved {output_path}  ({n_cols * cell_size}x{n_rows * cell_size})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--png_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--cell_size", type=int, default=300)
    args = parser.parse_args()

    for category in ("improved", "non_improved"):
        cat_dir = args.png_dir / category
        if not cat_dir.exists():
            print(f"Skipping {category} (not found)")
            continue
        sample_dirs = sorted(cat_dir.iterdir())
        make_grid(sample_dirs, args.output_dir / f"{category}.png", args.cell_size)


if __name__ == "__main__":
    main()
