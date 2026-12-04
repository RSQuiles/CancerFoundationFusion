"""The joint category colors of the representation figures.

Every UMAP / PCA / alignment figure colors a category from one stored palette per obs
column, ``results/representation/_palettes/<column>.json`` (``render.PaletteRegistry``):
a category keeps its color forever, a new one takes the next free color. The first
figure that meets a category stores it, so the order of the first runs decides which
color each gets; ``seed`` registers every category of some files first, in natural
order, so the colors do not depend on which figure ran first.

    python -m evaluate.representation.palette show [--column tissue_general]
    python -m evaluate.representation.palette seed --column tissue_general \\
        --h5ad data/single_cell/single_cell.h5ad data/bulk/BULK_pretraining.h5ad

``show`` prints the colors and writes a swatch ``_palettes/<column>.png``. To start a
column over, delete its json (every figure then recolors on its next run). Colors pinned
by hand go in a ``--palette-file`` YAML of the plotting scripts, not here.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.layout import ExperimentLayout  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Show or seed the joint category colors.")
    parser.add_argument("--root", type=Path, default=None, help="Experiments root")
    sub = parser.add_subparsers(dest="command", required=True)
    show = sub.add_parser("show", help="Print the stored colors and write a swatch per column")
    show.add_argument("--column", nargs="*", default=None, help="Columns (default: every stored one)")
    seed = sub.add_parser("seed", help="Store every category of these files, in natural order")
    seed.add_argument("--column", required=True, help="obs column, e.g. tissue_general")
    seed.add_argument("--h5ad", nargs="+", type=Path, required=True, help="h5ad files (only obs is read)")
    return parser


def swatch(column: str, colors: dict[str, str], path: Path) -> Path:
    """One row per category: its color and its name."""
    from evaluate.representation.render import natural_key, plt

    cats = sorted(colors, key=natural_key)
    n_col = max(1, -(-len(cats) // 30))
    fig, ax = plt.subplots(figsize=(3.2 * n_col, 0.22 * min(len(cats), 30) + 0.6))
    for i, cat in enumerate(cats):
        x, y = (i // 30) * 3.2, -(i % 30)
        ax.add_patch(plt.Rectangle((x, y - 0.4), 0.35, 0.8, color=colors[cat]))
        ax.text(x + 0.5, y, cat, va="center", fontsize=8)
    ax.set_xlim(0, 3.2 * n_col)
    ax.set_ylim(-min(len(cats), 30), 1)
    ax.set_axis_off()
    ax.set_title(f"{column}: {len(cats)} stored colors", fontsize=9, loc="left")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    from evaluate.representation.render import PaletteRegistry

    args = build_parser().parse_args(argv)
    layout = ExperimentLayout.from_root(args.root)
    registry = PaletteRegistry(layout.palettes_dir)

    if args.command == "seed":
        from data_preprocess.h5ad_io import SourceReader

        values: list[str] = []
        for path in args.h5ad:
            with SourceReader(path) as reader:
                if args.column not in reader.obs.columns:
                    print(f"  [warn] {path}: no obs column '{args.column}'; skipped")
                    continue
                values += list(reader.obs[args.column].astype(str).unique())
        added = registry.register(args.column, values)
        print(f"{args.column}: {len(added)} new of {len(set(values))} categories -> {registry.path(args.column)}")
        return 0

    columns = args.column or sorted(p.stem for p in layout.palettes_dir.glob("*.json"))
    if not columns:
        print(f"no stored palettes in {layout.palettes_dir}")
        return 0
    for column in columns:
        colors = registry.stored(column)
        print(f"{column}: {len(colors)} colors")
        for cat, color in colors.items():
            print(f"  {color}  {cat}")
        if colors:
            print(f"  swatch -> {swatch(column, colors, layout.palettes_dir / f'{column}.png')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
