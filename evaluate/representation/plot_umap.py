"""UMAP of one modality's embeddings, per model.

Reads ``embeddings/<model>/<modality>_<part>.h5ad`` (written by ``embed/embed_splits.py``),
filters rows by obs fields, draws a stratified subsample, fits a UMAP and colours
it by each ``--color`` column. Filtering comes first, so the sample budget is
spent inside the selection. Writes, per model::

    results/representation/<model>/umap_<modality>_<part>[_<filter tag>].png
    results/representation/<model>/umap_<modality>_<part>[_<filter tag>].parquet   coords + obs

    python -m evaluate.representation.plot_umap --models m1 m2 pca --modality sc --part test \\
        --filter tissue_general=lung,breast --subsample 20000 --stratify-by tissue_general \\
        --color tissue_general cancer_type assay --skip-unknown \\
        --title "{model}: {modality_name} ({part})" --labels tissue_general=Tissue assay=Assay

Any h5ad outside the layout works too (``--input file.h5ad --obsm-key X_pca``);
the figure then goes next to it unless ``--out-dir`` says otherwise.

Colors and legends (``render.add_color_args``, shared with plot_pca and plot_alignment):
categories take their joint color from ``results/representation/_palettes/<column>.json``
(``--palette local`` for per-figure colors); ``--no-legend`` draws the panels alone
(``..._nolegend.png``); ``--legend-only`` draws no UMAP, only one wide legend per ``--color``
key of the rows every listed model would plot, in ``results/representation/_legends/<name>/``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate._cli import (  # noqa: E402
    add_row_labels_arg, display_name, format_title, parse_mapping, parse_with_config, row_labels_or_exit,
)
from experiments.layout import ExperimentLayout, canonical_modality  # noqa: E402
from utils.sampling import filter_mask, filter_tag, parse_filter_specs, parse_label_caps, STRATIFY_MODES, stratified_subsample  # noqa: E402
from evaluate.io import EMB_KEY, load_embedding, load_external  # noqa: E402
from evaluate.modalities import DISPLAY_NAMES  # noqa: E402
from evaluate.representation.render import (  # noqa: E402
    ColorOptions, add_color_args, compute_umap, draw_umap_panels, palettes_dir_for, save_coords, save_figure,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Per-model UMAPs of one modality's embeddings.")
    parser.add_argument("--root", type=Path, default=None, help="Experiments root")
    parser.add_argument("--models", nargs="+", default=None, help="Model names (embeddings/<model>/)")
    parser.add_argument("--modality", default="sc", help="sc | bulk | pseudobulk")
    parser.add_argument("--part", default="test", choices=["test", "train_subset"])
    parser.add_argument("--variant", default=None,
                        help="Embedding variant: read embeddings/<model>/<variant>/ (e.g. own_panel) "
                             "and write the figures under <variant>/ (default: the model's own files)")
    parser.add_argument("--input", type=Path, default=None, help="Any h5ad instead of --models")
    parser.add_argument("--obsm-key", default=EMB_KEY, help="obsm key holding the embedding (with --input)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output directory (default: results/representation/<model>/)")
    parser.add_argument("--filter", nargs="*", default=[], metavar="COL=V1,V2",
                        help="Keep rows whose COL is one of the values (repeatable, AND across columns)")
    parser.add_argument("--subsample", type=int, default=20_000, help="Rows to plot (0 or less = all)")
    parser.add_argument("--stratify-by", nargs="*", default=["tissue_general"],
                        help="obs columns the subsample is stratified on (missing ones are skipped)")
    parser.add_argument("--min-per-stratum", type=int, default=1)
    parser.add_argument("--stratify-mode", default="proportional", choices=list(STRATIFY_MODES),
                        help="How the subsample is shared among strata: proportional to their sizes, "
                             "balanced (equal per stratum, capped at its size) or sqrt.")
    parser.add_argument("--unknown-frac", type=float, default=None,
                        help="At most this share of the subsample for unknown strata (0 = none).")
    parser.add_argument("--cap-labels", nargs="*", default=[], metavar="LABEL=FRACTION",
                        help="At most this share of the subset for strata carrying LABEL (e.g. "
                             "paired=0.05 \"cell line=0.05\"); YAML may give a mapping. The freed share "
                             "goes to the other strata.")
    parser.add_argument("--color", nargs="+", default=["tissue_general"], help="obs columns to colour by")
    parser.add_argument("--skip-unknown", action="store_true", help="Grey out unknown/NaN labels")
    parser.add_argument("--max-legend-entries", type=int, default=None,
                        help="Cap a category legend to its N most frequent values plus a \"+K more\" line "
                             "(default: every category is listed)")
    parser.add_argument("--title", default=None,
                        help="Figure title; may use {model}, {label}, {modality}, {modality_name}, {part}, {filter} "
                             "(default: '<label>: <modality> <part> [<filter>]', label from --row-labels)")
    add_row_labels_arg(parser)
    parser.add_argument("--labels", nargs="*", default=None, metavar="COL=LABEL",
                        help="Readable names for obs columns in panel and legend titles "
                             "(e.g. tissue_general=Tissue); a mapping in --config")
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dpi", type=int, default=200)
    add_color_args(parser)
    from evaluate._recompute import add_recompute_arg

    add_recompute_arg(parser)
    return parser


def prepare(adata, filters, args, label: str):
    """Filter, then stratified subsample; returns the selected AnnData view copy."""
    mask = filter_mask(adata.obs, filters, label=label)
    sub = adata[mask].copy()
    strata = [c for c in args.stratify_by if c in sub.obs.columns]
    n = args.subsample if args.subsample and args.subsample > 0 else None
    keep = stratified_subsample(sub.obs, n, strata, args.min_per_stratum, args.seed,
                                mode=args.stratify_mode, unknown_frac=args.unknown_frac,
                                caps=parse_label_caps(args.cap_labels))
    sub = sub[sub.obs_names.isin(keep)].copy()
    print(f"  {label}: plotting {sub.n_obs} rows" + (f" (stratified on {strata})" if strata and n else ""))
    return sub


def plot_one(adata, out_stem: Path, title: str, args, labels: dict[str, str],
             colors: ColorOptions | None = None, model: str | None = None) -> None:
    if adata.n_obs < 3:
        print(f"  [skip] {title}: only {adata.n_obs} rows")
        return
    if colors is not None and colors.legend_only:
        colors.collector.add(adata.obs, model)
        return
    coords = compute_umap(adata.obsm[EMB_KEY], args.n_neighbors, args.min_dist, args.seed)
    modality_col = "modality" if "modality" in adata.obs.columns else None
    fig = draw_umap_panels(coords, adata.obs, args.color, modality_col=modality_col,
                           skip_unknown=args.skip_unknown, title=title, labels=labels,
                           max_legend_entries=args.max_legend_entries,
                           registry=colors.registry if colors else None,
                           show_legend=colors.show_legend if colors else True)
    save_figure(fig, out_stem.with_suffix(".png"), dpi=args.dpi)
    save_coords(adata.obs, coords, out_stem.with_suffix(".parquet"))


def legend_name(script: str, what: str, part: str, tag: str) -> str:
    """Default ``--legend-name``: ``<script>_<modality>_<part>[_<filter>]``."""
    return "_".join(x for x in (script, what, part, tag) if x)


def write_legends(colors: ColorOptions, out_dir: Path, args, labels: dict[str, str], marker_style=None,
                  **manifest) -> None:
    """The ``--legend-only`` figures of what ``colors.collector`` gathered."""
    try:
        colors.collector.write(out_dir, colors.registry, labels, args.skip_unknown, args.max_legend_entries,
                               args.legend_columns, marker_style, args.dpi,
                               {"filter": list(args.filter or []), **manifest})
    except ValueError as exc:
        sys.exit(f"Error: --legend-only: {exc}")


def legend_dir(layout: ExperimentLayout, name: str) -> Path:
    try:
        return layout.representation_legend_dir(name)
    except ValueError as exc:
        sys.exit(f"Error: --legend-name: {exc}")


def main(argv: list[str] | None = None) -> None:
    args = parse_with_config(build_parser(), "umap", argv)
    filters = parse_filter_specs(args.filter)
    tag = filter_tag(filters)
    suffix = f"_{tag}" if tag else ""
    labels = parse_mapping(args.labels)
    row_labels = row_labels_or_exit(args, args.models or None)
    layout = ExperimentLayout.from_root(args.root)
    colors = ColorOptions(args, palettes_dir_for(layout))
    suffix += colors.suffix

    if args.input is not None:
        adata = load_external(args.input, args.obsm_key)
        out_dir = args.out_dir or args.input.parent
        stem = out_dir / f"umap_{args.input.stem}{suffix}"
        title = format_title(args.title, args.input.stem + (f" [{tag}]" if tag else ""),
                             model=args.input.stem, label=display_name(args.input.stem, row_labels), modality="", modality_name="", part="", filter=tag,
                             variant="")
        plot_one(prepare(adata, filters, args, args.input.name), stem, title, args, labels, colors,
                 args.input.stem)
        if colors.legend_only:
            name = args.legend_name or legend_name("umap", args.input.stem, "", tag)
            write_legends(colors, out_dir / f"legend_{name}", args, labels, script="umap", name=name,
                          input=str(args.input))
        return

    if not args.models:
        sys.exit("Error: give --models (or --input)")
    label = canonical_modality(args.modality)
    from evaluate._recompute import skip_existing

    for model in args.models:
        out_dir = args.out_dir or layout.representation_dir(model, args.variant)
        stem = out_dir / f"umap_{label}_{args.part}{suffix}"
        if not colors.legend_only and skip_existing(f"{model}: {stem.name}.png", [stem.with_suffix(".png")],
                                                    args.recompute):
            continue
        print(f"[{model}] {label} {args.part}")
        adata = load_embedding(layout, model, label, args.part, args.variant)
        shown = display_name(model, row_labels)
        title = format_title(args.title, f"{shown}: {label} {args.part}" + (f" [{tag}]" if tag else ""),
                             model=model, label=shown, modality=label, modality_name=DISPLAY_NAMES.get(label, label),
                             part=args.part, filter=tag, variant=args.variant or "")
        plot_one(prepare(adata, filters, args, f"{model}/{label}_{args.part}"), stem, title, args, labels,
                 colors, model)
    if colors.legend_only:
        name = args.legend_name or legend_name("umap", label, args.part, tag)
        write_legends(colors, legend_dir(layout, name), args, labels, script="umap", name=name,
                      modality=label, part=args.part, variant=args.variant)


if __name__ == "__main__":
    main()
