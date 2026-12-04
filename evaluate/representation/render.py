"""UMAP computation and drawing, shared by ``plot_umap.py`` and ``plot_alignment.py``.

Ported from ``evaluate_old/plot/umap_render.py`` and ``evaluate_old/plot/umaps.py``,
with two changes: palettes cycle through tab20/tab20b/tab20c instead of repeating
colours past 20 categories, and modality is read from the canonical labels only.

Category colors are joint by default: ``PaletteRegistry`` stores one color per category
and obs column (``results/representation/_palettes/<column>.json``), so a category looks
the same in every figure. ``draw_umap_panels(show_legend=False)`` and
``draw_legend_figure`` / ``LegendCollector`` give panels without legends and the one
legend that goes under them (``add_color_args``: ``--no-legend``, ``--legend-only``).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate.modalities import DISPLAY_NAMES, DRAW_ORDER

# Label values treated as "no value" when colouring.
UNKNOWN_LABELS: frozenset[str] = frozenset({"unknown", "nan", "none", "n/a", ""})
GREY = (0.75, 0.75, 0.75, 0.15)
LEGEND_ROWS_PER_COLUMN = 30  # a categorical legend wraps into a new column past this
PANEL_INCHES = 5.0            # width of one scatter panel
LEGEND_PAD_INCHES = 0.15      # gap between a panel and its legend column
Y_LABEL_INCHES = 0.4          # room for a panel's y-axis label
PANEL_HEIGHT_INCHES = 4.6     # height of the scatter axes

# Per-modality marker styling. Colour is used only when a panel is coloured by
# modality; other panels recolour per point and keep the marker shape.
MODALITY_COLORS: dict[str, str] = {
    "sc": "#2166ac",          # blue
    "bulk": "#d6604d",        # red
    "pseudobulk": "#4dac26",  # green
    "cell_mean": "black",
}
_CELL_MEAN = dict(color="black", s=70, marker="*", linewidths=0.5, edgecolors="black", alpha=1.0)
# Several modalities in one figure (plot_alignment): one shape per modality, sizes chosen
# so circle, square and triangle look about equally large.
JOINT_STYLE: dict[str, dict] = {
    "sc":         dict(color=MODALITY_COLORS["sc"], s=8, marker="o", linewidths=0),
    "bulk":       dict(color=MODALITY_COLORS["bulk"], s=7, marker="s", linewidths=0),
    "pseudobulk": dict(color=MODALITY_COLORS["pseudobulk"], s=12, marker="^", linewidths=0),
    "cell_mean":  _CELL_MEAN,
}
# One modality in the figure (plot_umap, plot_pca): circles; pseudobulks a little larger.
SINGLE_STYLE: dict[str, dict] = {
    "sc":         dict(color=MODALITY_COLORS["sc"], s=4, marker="o", linewidths=0),
    "bulk":       dict(color=MODALITY_COLORS["bulk"], s=6, marker="o", linewidths=0),
    "pseudobulk": dict(color=MODALITY_COLORS["pseudobulk"], s=10, marker="o", linewidths=0),
    "cell_mean":  _CELL_MEAN,
}
# Paired rows only (plot_alignment --paired-only): the joint shapes, with bulk and
# pseudobulk larger than the cells and outlined in bold, so each pair's two bulk-level
# points stand out among its cells.
PAIRED_STYLE: dict[str, dict] = {
    "sc":         dict(color=MODALITY_COLORS["sc"], s=10, marker="o", linewidths=0),
    "bulk":       dict(color=MODALITY_COLORS["bulk"], s=45, marker="s", linewidths=1.2,
                       edgecolors="black", alpha=0.9),
    "pseudobulk": dict(color=MODALITY_COLORS["pseudobulk"], s=60, marker="^", linewidths=1.2,
                       edgecolors="black", alpha=0.9),
    "cell_mean":  dict(_CELL_MEAN, s=90),
}
MODALITY_STYLE = JOINT_STYLE  # the name other modules import
MARKER_STYLES = {"single": SINGLE_STYLE, "joint": JOINT_STYLE, "paired": PAIRED_STYLE}
_PLAIN_STYLE = dict(s=6, marker="o", linewidths=0)


def _style_for(modality: np.ndarray | None, scheme: str | None = None) -> dict[str, dict]:
    """The marker table: ``scheme`` (single, joint, paired) when given; else ``SINGLE_STYLE``
    when the rows hold one data modality (cell means not counted), ``JOINT_STYLE`` otherwise."""
    if scheme is not None:
        return MARKER_STYLES[scheme]
    if modality is None:
        return JOINT_STYLE
    data = {m for m in np.unique(modality) if m != "cell_mean"}
    return SINGLE_STYLE if len(data) <= 1 else JOINT_STYLE


def compute_umap(
    emb: np.ndarray,
    n_neighbors: int = 15,
    min_dist: float = 0.5,
    seed: int = 0,
) -> np.ndarray:
    """2-D UMAP coordinates of ``emb`` (scanpy neighbors + umap)."""
    import anndata as ad
    import scanpy as sc

    tmp = ad.AnnData(obs=pd.DataFrame(index=[str(i) for i in range(len(emb))]),
                     obsm={"X_emb": np.asarray(emb, dtype=np.float32)})
    sc.pp.neighbors(tmp, use_rep="X_emb", n_neighbors=min(n_neighbors, max(2, len(emb) - 1)),
                    random_state=seed)
    sc.tl.umap(tmp, min_dist=min_dist, random_state=seed)
    return np.asarray(tmp.obsm["X_umap"])


def categorical_palette(categories: list[str]) -> dict[str, tuple]:
    """Distinct colours, never grey (grey means unknown/unpaired in these figures).

    tab10 for up to 9 categories, then tab20 -> tab20b -> tab20c (54 colours). Past
    that, the remaining categories get evenly spaced hues (``gist_ncar``, skipping its
    near-white and near-black ends), so no two categories of one legend share a colour.
    """
    if len(categories) <= 9:
        colors = [plt.get_cmap("tab10")(i) for i in range(10) if i != 7]
    else:
        colors = [plt.get_cmap("tab20")(i) for i in range(20) if i not in (14, 15)]
        colors += [plt.get_cmap(name)(i) for name in ("tab20b", "tab20c") for i in range(20)
                   if not (name == "tab20c" and i >= 16)]
    extra = len(categories) - len(colors)
    if extra > 0:
        cmap = plt.get_cmap("gist_ncar")
        colors += [cmap(x) for x in np.linspace(0.05, 0.9, extra)]
    return {c: colors[i] for i, c in enumerate(categories)}


def natural_key(value: str):
    """Natural order, so pair ids read 1, 2, ..., 10 rather than 1, 10, 2."""
    return (0, int(value), "") if value.isdigit() else (1, 0, value.lower())


# ---- joint palette ---------------------------------------------------------------------
# One color per category, the same in every figure: each obs column has an append-only
# file results/representation/_palettes/<column>.json. A new category takes the next color
# of PALETTE_SEQUENCE not used yet in that file, so stored colors never change.

def _sequence_base() -> list[str]:
    """54 distinct colors in a fixed order: the dark shades first, then the light ones."""
    from matplotlib.colors import to_hex

    tab20 = [plt.get_cmap("tab20")(i) for i in range(20) if i not in (14, 15)]   # no greys
    out = tab20[0::2] + tab20[1::2]
    for name, n in (("tab20b", 20), ("tab20c", 16)):                           # tab20c 16+: greys
        cmap = plt.get_cmap(name)
        out += [cmap(i) for shade in range(4) for i in range(shade, n, 4)]
    return [to_hex(c) for c in out]


PALETTE_BASE = _sequence_base()
UNKNOWN_COLOR = "#a6a6a6"     # an unknown label drawn as a category (not skipped): mid grey


def palette_color(index: int) -> str:
    """Color ``index`` of the joint sequence: ``PALETTE_BASE``, then golden-ratio hue steps
    with alternating saturation and value. Depends on the index only, never grey."""
    import colorsys

    from matplotlib.colors import to_hex

    if index < len(PALETTE_BASE):
        return PALETTE_BASE[index]
    j = index - len(PALETTE_BASE)
    rgb = colorsys.hsv_to_rgb((0.11 + 0.618034 * j) % 1.0, (0.55, 0.75, 0.9)[j % 3],
                              (0.85, 0.65, 0.75)[(j // 3) % 3])
    return to_hex(rgb)


def _safe_column(column: str) -> str:
    import re

    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(column)) or "_"


class PaletteRegistry:
    """Stored category colors per obs column (``<directory>/<column>.json``).

    ``colors(column, categories)`` gives every category its stored color and appends the
    missing ones, in natural order, with the next unused color of the sequence. ``pinned``
    (``{column: {category: color}}``, from ``--palette-file``) overrides the stored colors
    and is never written. Unknown labels are never stored: they are drawn mid grey. Without
    a directory the colors live in memory only (one call).
    """

    LOCK_TIMEOUT_S = 60.0

    def __init__(self, directory: Path | None, pinned: dict | None = None):
        from matplotlib.colors import to_hex

        self.directory = Path(directory) if directory is not None else None
        self.pinned = {str(col): {str(c): to_hex(v) for c, v in (cats or {}).items()}
                       for col, cats in (pinned or {}).items()}
        self._memory: dict[str, dict[str, str]] = {}

    def path(self, column: str) -> Path:
        return self.directory / f"{_safe_column(column)}.json"

    def stored(self, column: str) -> dict[str, str]:
        """``{category: hex}`` as stored for ``column`` (empty when none yet)."""
        import json

        if self.directory is None:
            return dict(self._memory.get(column, {}))
        path = self.path(column)
        if not path.exists():
            return {}
        return dict(json.loads(path.read_text(encoding="utf-8")).get("colors", {}))

    def _lock(self):
        import os
        import time
        from contextlib import contextmanager

        @contextmanager
        def held():
            self.directory.mkdir(parents=True, exist_ok=True)
            lock = self.directory / ".lock"
            start = time.monotonic()
            while True:
                try:
                    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    break
                except FileExistsError:
                    try:   # a lock left by a killed process
                        if time.time() - lock.stat().st_mtime > self.LOCK_TIMEOUT_S:
                            lock.unlink(missing_ok=True)
                            continue
                    except FileNotFoundError:
                        continue
                    if time.monotonic() - start > self.LOCK_TIMEOUT_S:
                        raise TimeoutError(f"palette lock {lock} held for over {self.LOCK_TIMEOUT_S:.0f}s")
                    time.sleep(0.05)
            try:
                yield
            finally:
                os.close(fd)
                lock.unlink(missing_ok=True)
        return held()

    def _assign(self, column: str, stored: dict[str, str], missing: list[str]) -> dict[str, str]:
        used = set(stored.values()) | set(self.pinned.get(column, {}).values())
        index = 0
        for cat in sorted(missing, key=natural_key):
            while palette_color(index) in used:
                index += 1
            stored[cat] = palette_color(index)
            used.add(stored[cat])
        return stored

    def _write(self, column: str, stored: dict[str, str]) -> None:
        import json
        import os
        from datetime import datetime, timezone

        path = self.path(column)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps({"column": column, "colors": stored,
                                   "updated": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                                  indent=1), encoding="utf-8")
        os.replace(tmp, path)

    def register(self, column: str, categories) -> list[str]:
        """Store colors for the ``categories`` not stored yet; returns those added."""
        pinned = self.pinned.get(column, {})
        wanted = [c for c in dict.fromkeys(map(str, categories))
                  if c.lower() not in UNKNOWN_LABELS and c not in pinned]
        if not [c for c in wanted if c not in self.stored(column)]:
            return []
        if self.directory is None:
            stored = self.stored(column)
            missing = [c for c in wanted if c not in stored]
            self._memory[column] = self._assign(column, stored, missing)
            return missing
        with self._lock():
            stored = self.stored(column)              # re-read under the lock
            missing = [c for c in wanted if c not in stored]
            if missing:
                self._write(column, self._assign(column, stored, missing))
        if missing:
            print(f"  [palette] {column}: {len(missing)} new categor{'y' if len(missing) == 1 else 'ies'} "
                  f"stored in {self.path(column)}")
        return missing

    def colors(self, column: str, categories) -> dict[str, str]:
        """``{category: hex}`` for ``categories``: pinned, else stored (missing ones added)."""
        self.register(column, categories)
        stored, pinned = self.stored(column), self.pinned.get(column, {})
        return {c: pinned.get(c) or (UNKNOWN_COLOR if c.lower() in UNKNOWN_LABELS else stored[c])
                for c in map(str, categories)}


def assign_colors(
    col: pd.Series,
    skip_unknown: bool = False,
    alpha: float = 0.6,
    registry: PaletteRegistry | None = None,
    key: str | None = None,
) -> tuple[np.ndarray, dict[str, tuple] | None, list[str] | None]:
    """RGBA per value; categories (or a viridis scale for >20 numeric values).

    Returns the colours, the category -> colour mapping and the category order
    (both None for continuous data). ``skip_unknown`` greys out unknown labels. With a
    ``registry`` the colors are the joint ones of column ``key`` (default the series name);
    without, each figure numbers its own categories (``--palette local``).
    """
    if _is_continuous(col):
        print(f"  [note] {col.name}: numeric with {col.nunique()} values, drawn as a continuous "
              f"scale (colour bar, no category legend)")
        vals = col.to_numpy(dtype=float)
        vmin, vmax = np.nanmin(vals), np.nanmax(vals)
        norm = plt.Normalize(vmin, vmax) if vmin != vmax else plt.Normalize(0, 1)
        return plt.get_cmap("viridis")(norm(vals)).astype(np.float32), None, None

    from matplotlib.colors import to_rgb

    values = col.astype(str)
    categories = sorted(values.unique(), key=natural_key)
    if skip_unknown:
        categories = [c for c in categories if c.lower() not in UNKNOWN_LABELS]
    if registry is not None:
        base = {c: to_rgb(h) for c, h in registry.colors(str(key or col.name), categories).items()}
    else:
        base = categorical_palette(categories)
    palette = {c: (*rgb[:3], alpha) for c, rgb in base.items()}
    rgba = np.array([palette.get(v, GREY) for v in values], dtype=np.float32)
    return rgba, palette, categories


def _style_axes(ax, title: str, axis_labels: tuple[str, str] = ("UMAP 1", "UMAP 2")) -> None:
    ax.set_xlabel(axis_labels[0], fontsize=9)
    ax.set_ylabel(axis_labels[1], fontsize=9)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    ax.set_title(title, fontsize=10, fontweight="bold")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def resolve_draw_order(listed=None) -> tuple[str, ...]:
    """``DRAW_ORDER`` with the ``listed`` modalities put in the given order (first drawn
    first, so the last is on top) in the slots they hold there; the others keep their
    place. ``["bulk", "pseudobulk"]`` gives sc, bulk, pseudobulk, cell_mean."""
    if not listed:
        return DRAW_ORDER
    listed = list(dict.fromkeys(listed))
    unknown = [m for m in listed if m not in DRAW_ORDER]
    if unknown:
        raise ValueError(f"unknown modalities in the draw order: {unknown} (known: {list(DRAW_ORDER)})")
    queue = iter(listed)
    return tuple(next(queue) if m in listed else m for m in DRAW_ORDER)


def _scatter(ax, coords, modality, colors=None, order=None, scheme: str | None = None) -> None:
    """Draw points, with per-modality marker shapes when ``modality`` is given."""
    if modality is None:
        ax.scatter(coords[:, 0], coords[:, 1], c=colors, alpha=None if colors is not None else 0.5,
                   rasterized=True, **_PLAIN_STYLE)
        return
    styles = _style_for(modality, scheme)
    for mod in order or DRAW_ORDER:
        mask = modality == mod
        if not mask.any():
            continue
        style = dict(styles.get(mod, _PLAIN_STYLE))
        if colors is not None:
            style.pop("color", None)
            style["c"] = colors[mask]
        alpha = style.pop("alpha", 0.5)
        ax.scatter(coords[mask, 0], coords[mask, 1], alpha=alpha, rasterized=True, **style)


def _modality_handles(modality: np.ndarray, colored: bool, scheme: str | None = None) -> list:
    handles = []
    styles = _style_for(modality, scheme)
    for mod in DRAW_ORDER:
        if not (modality == mod).any():
            continue
        style = styles[mod]
        color = style["color"] if colored else "dimgrey"
        edged = style.get("linewidths", 0) >= 1
        handles.append(mlines.Line2D(
            [], [], linestyle="None", markersize=9 if mod == "cell_mean" else 7 if edged else 6,
            marker=style["marker"], color=color, label=DISPLAY_NAMES[mod],
            markeredgecolor=style.get("edgecolors", color) if edged else color,
            markeredgewidth=style["linewidths"] if edged else 1.0,
        ))
    return handles


def legend_categories(values: pd.Series, categories: list[str], max_entries: int | None) -> tuple[list[str], int]:
    """The categories shown in the legend and how many are left out.

    Every category, unless ``max_entries`` caps it: then the most frequent ones (kept in
    their natural order) and the count of the rest, shown as one "+K more" line.
    """
    if not max_entries or len(categories) <= max_entries:
        return list(categories), 0
    counts = values.astype(str).value_counts()
    top = set(sorted(categories, key=lambda c: -int(counts.get(c, 0)))[:max_entries])
    return [c for c in categories if c in top], len(categories) - len(top)


def legend_columns(n_entries: int) -> int:
    return max(1, int(np.ceil(n_entries / LEGEND_ROWS_PER_COLUMN)))


def _category_legend(ax, palette, categories, title, n_more: int = 0) -> None:
    """The colour legend, always drawn: wraps into columns and shrinks its font with size.

    ``ax`` is the panel's legend column, so the layout reserves the legend's width.
    """
    handles = [mpatches.Patch(color=palette[c], label=c) for c in categories]
    if n_more:
        handles.append(mpatches.Patch(color=GREY[:3], label=f"+{n_more} more"))
    n = len(handles)
    legend = ax.legend(
        handles=handles, title=title, fontsize=7 if n <= 20 else 6 if n <= 60 else 5,
        title_fontsize=8, loc="center left", bbox_to_anchor=(0.0, 0.5), frameon=False,
        ncol=legend_columns(n), handlelength=1.0, labelspacing=0.3, columnspacing=0.8,
    )
    ax.add_artist(legend)


def _is_continuous(col: pd.Series) -> bool:
    return (pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)
            and col.nunique() > 20)


COLORBAR_LABEL = "colorbar"  # label of a colour-bar axes, so callers can find it


def _colorbar(fig, lax, values: pd.Series, title: str) -> None:
    """A viridis colour bar in the panel's legend column."""
    import matplotlib.cm as cm

    vals = values.to_numpy(dtype=float)
    vmin, vmax = np.nanmin(vals), np.nanmax(vals)
    norm = plt.Normalize(vmin, vmax) if vmin != vmax else plt.Normalize(0, 1)
    cax = lax.inset_axes([0.0, 0.1, 0.12, 0.8])
    cax.set_label(COLORBAR_LABEL)
    bar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap="viridis"), cax=cax)
    bar.set_label(title, fontsize=8)
    bar.ax.tick_params(labelsize=7)


def _legend_column_inches(fig, lax, renderer) -> float:
    """Width the legend column needs: its legend or colour bar as drawn, else nothing."""
    from matplotlib.legend import Legend

    boxes = [c.get_window_extent(renderer) for c in lax.get_children() if isinstance(c, Legend)]
    boxes += [c.get_tightbbox(renderer) for c in lax.child_axes]
    if not boxes:
        return 0.05
    left = lax.get_window_extent(renderer).x0
    return max(b.x1 for b in boxes if b is not None) / fig.dpi - left / fig.dpi + LEGEND_PAD_INCHES


# Link kinds of plot_alignment's segments: (line style, legend label). Same color for all.
LINK_STYLES = {
    "cells_pb": ("solid", "cells mean - pseudobulk"),
    "pb_bulk": ((0, (5, 3)), "pseudobulk - bulk"),
    "sc_bulk": ((0, (1, 1.5)), "cells - bulk"),
}


def panel_values(obs: pd.DataFrame, key: str, highlight: dict[str, np.ndarray] | None = None
                 ) -> tuple[pd.Series, bool]:
    """The values a panel colors by, and whether a highlight mask greyed some out (rows
    outside it read ``unknown``). Shared by the panels and the legend-only figures."""
    values = obs[key]
    mask = highlight.get(key) if highlight else None
    if mask is not None:
        values = values.astype(str).where(mask, "unknown")
    return values, mask is not None


def draw_umap_panels(
    coords: np.ndarray,
    obs: pd.DataFrame,
    color_keys: list[str],
    modality_col: str | None = None,
    skip_unknown: bool = False,
    title: str | None = None,
    segments: list[np.ndarray] | None = None,
    highlight: dict[str, np.ndarray] | None = None,
    labels: dict[str, str] | None = None,
    axis_labels: tuple[str, str] = ("UMAP 1", "UMAP 2"),
    max_legend_entries: int | None = None,
    marker_style: str | None = None,
    registry: PaletteRegistry | None = None,
    show_legend: bool = True,
    draw_order: tuple[str, ...] | None = None,
) -> plt.Figure:
    """One panel per colour key; marker shape encodes modality when ``modality_col`` is set.

    ``color_keys`` may include ``modality_col`` itself, which colours by the fixed
    modality palette. ``segments`` (each a (2, 2) array) are drawn faintly under the
    points of every panel; a dict ``{kind: segments}`` draws each kind with its
    ``LINK_STYLES`` line style (cells mean -> pseudobulk solid, pseudobulk -> bulk dashed)
    and adds a "Links" legend to the first panel. ``highlight`` maps a colour key to a boolean mask; rows
    outside it are drawn grey in that panel (e.g. unpaired rows on the pair panel).
    ``labels`` maps an obs column to the name shown in panel and legend titles
    (``{"tissue_general": "Tissue"}``); category values are drawn as they are.
    ``axis_labels`` names the two axes (``plot_pca`` passes ``"PC1 (12.3%)"`` and so on).
    A categorical panel always gets its legend, wrapped into columns, with the panel
    widened to fit; ``max_legend_entries`` caps it to the most frequent categories plus a
    "+K more" line. A numeric column with more than 20 values gets a colour bar instead.
    ``marker_style`` (single, joint, paired) fixes the marker table; by default it follows
    how many modalities the rows hold. ``registry`` gives the joint category colors (see
    ``PaletteRegistry``); without it each figure numbers its own. ``show_legend=False``
    draws no legend, colour bar, modality inset or links legend, and gives the legend
    columns no width (``--no-legend``, for panels combined under one ``--legend-only``).
    ``draw_order`` (``resolve_draw_order``) sets which modality is drawn over which; by
    default ``DRAW_ORDER`` (cells under pseudobulk under bulk, cell means on top).
    """
    labels = labels or {}
    if isinstance(segments, dict):
        segment_kinds = {k: v for k, v in segments.items() if v}
    else:
        segment_kinds = {"": segments} if segments else {}
    modality_label = labels.get(modality_col or "modality", "Modality")
    modality = (
        obs[modality_col].astype(str).to_numpy()
        if modality_col is not None and modality_col in obs.columns else None
    )
    keys = [k for k in color_keys if k in obs.columns] or [None]
    missing = sorted(set(color_keys) - set(obs.columns))
    if missing:
        print(f"  [warn] colour keys not in obs, skipped: {missing}")

    # Each panel is a scatter axes plus an axis-off legend column, sized after drawing to
    # the legend it holds: tight_layout does not count a legend placed outside its axes,
    # which is how a long (single-cell tissue) legend used to run into the next panel.
    fig = plt.figure(figsize=(len(keys) * (PANEL_INCHES + 2.0), 5.5))
    grid = fig.add_gridspec(1, 2 * len(keys), width_ratios=[PANEL_INCHES, 2.0] * len(keys), wspace=0.0)
    axes, legend_axes = [], []
    for i in range(len(keys)):
        axes.append(fig.add_subplot(grid[0, 2 * i]))
        lax = fig.add_subplot(grid[0, 2 * i + 1])
        lax.set_axis_off()
        legend_axes.append(lax)
    for ax, lax, key in zip(axes, legend_axes, keys):
        for kind, segs in segment_kinds.items():
            from matplotlib.collections import LineCollection

            typed = kind in LINK_STYLES     # thicker, so a dash pattern can be seen
            ax.add_collection(LineCollection(segs, colors="black", linewidths=0.7 if typed else 0.3,
                                             alpha=0.4 if typed else 0.25, zorder=0,
                                             linestyles=LINK_STYLES.get(kind, ("solid", kind))[0]))
        if key is None:
            _scatter(ax, coords, modality, order=draw_order, scheme=marker_style)
            _style_axes(ax, "embedding", axis_labels)
        elif modality is not None and key == modality_col:
            _scatter(ax, coords, modality, order=draw_order, scheme=marker_style)
            _style_axes(ax, modality_label, axis_labels)
            if show_legend:
                lax.legend(handles=_modality_handles(modality, colored=True, scheme=marker_style), title=modality_label,
                           fontsize=8, title_fontsize=8, loc="center left", bbox_to_anchor=(0.0, 0.5),
                           frameon=False)
        else:
            values, masked = panel_values(obs, key, highlight)
            colors, palette, categories = assign_colors(
                values, skip_unknown=skip_unknown or masked, registry=registry, key=key
            )
            _scatter(ax, coords, modality, colors=colors, order=draw_order, scheme=marker_style)
            _style_axes(ax, labels.get(key, key), axis_labels)
            if show_legend and palette is not None:
                shown, n_more = legend_categories(values, categories, max_legend_entries)
                _category_legend(lax, palette, shown, labels.get(key, key), n_more)
            elif show_legend:
                _colorbar(fig, lax, values, labels.get(key, key))
            if show_legend and modality is not None and len(np.unique(modality)) > 1:
                ax.legend(handles=_modality_handles(modality, colored=False, scheme=marker_style), title=modality_label,
                          fontsize=7, title_fontsize=7, loc="lower left", frameon=True, framealpha=0.85)
    if show_legend and (len(segment_kinds) > 1 or any(k in LINK_STYLES for k in segment_kinds)):
        from matplotlib.lines import Line2D

        handles = [Line2D([], [], color="black", linewidth=0.8, alpha=0.6,
                          linestyle=LINK_STYLES.get(k, ("solid", k))[0],
                          label=LINK_STYLES.get(k, ("solid", k))[1]) for k in segment_kinds]
        old = axes[0].get_legend()
        axes[0].legend(handles=handles, title="Links", fontsize=7, title_fontsize=7, loc="best",
                       frameon=True, framealpha=0.85)
        if old is not None:
            axes[0].add_artist(old)
    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    # Lay the columns out in inches (no tight_layout, which would rescale them): each
    # legend column is as wide as what it holds, plus room for the next panel's y label.
    renderer = fig.canvas.get_renderer()
    legend_inches = [_legend_column_inches(fig, lax, renderer) for lax in legend_axes]
    widths = []
    for i, li in enumerate(legend_inches):
        widths += [PANEL_INCHES, li + (Y_LABEL_INCHES if i < len(keys) - 1 else 0.0)]
    left, right, bottom = Y_LABEL_INCHES, 0.1, 0.35
    top = 0.75 if title else 0.4
    width, height = left + sum(widths) + right, PANEL_HEIGHT_INCHES + top + bottom
    fig.set_size_inches(width, height)
    grid.set_width_ratios(widths)
    grid.update(left=left / width, right=1 - right / width, bottom=bottom / height,
                top=1 - top / height, wspace=0.0)
    if title:
        fig._suptitle.set_y(1 - 0.12 / height)
        fig._suptitle.set_va("top")
    return fig


# ---- legend-only figures ---------------------------------------------------------------

LEGEND_FORMATS = ("png", "pdf")


def draw_legend_figure(
    values: pd.Series,
    key: str,
    title: str,
    registry: PaletteRegistry | None,
    skip_unknown: bool = False,
    max_legend_entries: int | None = None,
    ncol: int | None = None,
    modality: np.ndarray | None = None,
    modality_col: str | None = None,
    modality_label: str = "Modality",
    marker_style: str | None = None,
) -> plt.Figure:
    """A legend alone, wide and in several rows (``ncol`` columns, default up to 6), to go
    under a figure combined from ``--no-legend`` panels.

    ``key == modality_col`` draws the modality markers in their colors; a numeric column
    with more than 20 values a horizontal colour bar over ``values``' range; any other
    column its categories, colored as ``draw_umap_panels`` colors them (same registry, same
    ``skip_unknown`` / ``max_legend_entries``). When ``modality`` holds several modalities,
    a second legend gives their marker shapes, as the panels' inset does.
    """
    fig = plt.figure()
    shapes = None
    if modality is not None and len({m for m in np.unique(modality) if m != "cell_mean"}) > 1:
        shapes = _modality_handles(modality, colored=False, scheme=marker_style)
    if modality_col is not None and key == modality_col and modality is not None:
        handles, shapes = _modality_handles(modality, colored=True, scheme=marker_style), None
    elif _is_continuous(values):
        import matplotlib.cm as cm

        vals = values.to_numpy(dtype=float)
        vmin, vmax = np.nanmin(vals), np.nanmax(vals)
        norm = plt.Normalize(vmin, vmax) if vmin != vmax else plt.Normalize(0, 1)
        fig.set_size_inches(5.0, 0.9)
        cax = fig.add_axes([0.05, 0.45, 0.9, 0.25])
        bar = fig.colorbar(cm.ScalarMappable(norm=norm, cmap="viridis"), cax=cax, orientation="horizontal")
        bar.set_label(title, fontsize=9)
        bar.ax.tick_params(labelsize=8)
        return fig
    else:
        _, palette, categories = assign_colors(values, skip_unknown=skip_unknown, alpha=1.0,
                                               registry=registry, key=key)
        shown, n_more = legend_categories(values, categories, max_legend_entries)
        handles = [mpatches.Patch(color=palette[c], label=c) for c in shown]
        if n_more:
            handles.append(mpatches.Patch(color=GREY[:3], label=f"+{n_more} more"))
    n = max(1, len(handles))
    ncol = max(1, min(ncol or 6, n))
    rows = int(np.ceil(n / ncol))
    # matplotlib fills a legend column by column (the first columns take the extra rows);
    # reorder so the entries read left to right, row by row.
    handles = [handles[r * ncol + c] for c in range(ncol) for r in range(rows) if r * ncol + c < len(handles)]
    longest = max((len(h.get_label()) for h in handles), default=4)
    fig.set_size_inches(max(2.0, ncol * (0.45 + 0.065 * longest)), 0.45 + 0.24 * rows + (0.6 if shapes else 0))
    legend = fig.legend(handles=handles, title=title, ncol=ncol, loc="upper center", bbox_to_anchor=(0.5, 1.0),
                        frameon=False, fontsize=8, title_fontsize=9, handlelength=1.2, labelspacing=0.35,
                        columnspacing=1.2)
    if shapes:
        # right under the category legend, as measured (the figure is cropped when saved)
        box = legend.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        fig.legend(handles=shapes, title=modality_label, ncol=len(shapes), loc="upper center",
                   bbox_to_anchor=(0.5, box.y0 - 0.02), frameon=False, fontsize=8, title_fontsize=8)
    return fig


def save_legend(fig: plt.Figure, stem: Path, formats=LEGEND_FORMATS, dpi: int = 200) -> list[str]:
    """``<stem>.<fmt>`` for each format, cropped to the legends; returns the file names."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    extra = list(fig.legends)
    written = []
    for fmt in formats:
        path = stem.with_suffix(f".{fmt}")
        fig.savefig(path, dpi=dpi, bbox_inches="tight", bbox_extra_artists=extra or None)
        written.append(path.name)
        print(f"  wrote {path}")
    plt.close(fig)
    return written


class LegendCollector:
    """The rows a ``--legend-only`` call would plot, gathered over its models; ``write``
    draws one legend figure per color key from their union."""

    def __init__(self, color_keys: list[str], modality_col: str | None = "modality"):
        self.color_keys = list(color_keys)
        self.modality_col = modality_col
        self.frames: list[pd.DataFrame] = []
        self.masked: set[str] = set()
        self.models: list[str] = []

    def add(self, obs: pd.DataFrame, model: str | None = None,
            highlight: dict[str, np.ndarray] | None = None) -> None:
        cols = {}
        for key in self.color_keys:
            if key in obs.columns:
                values, masked = panel_values(obs, key, highlight)
                cols[key] = values.to_numpy()
                if masked:
                    self.masked.add(key)
        if self.modality_col and self.modality_col in obs.columns and self.modality_col not in cols:
            cols[self.modality_col] = obs[self.modality_col].astype(str).to_numpy()
        self.frames.append(pd.DataFrame(cols))
        if model is not None and model not in self.models:
            self.models.append(model)
        print(f"  [legend-only] {model or 'input'}: {len(obs)} rows collected, no embedding drawn")

    def write(self, out_dir: Path, registry: PaletteRegistry | None, labels: dict[str, str] | None = None,
              skip_unknown: bool = False, max_legend_entries: int | None = None, ncol: int | None = None,
              marker_style: str | None = None, dpi: int = 200, manifest: dict | None = None) -> Path:
        import json
        from datetime import datetime, timezone

        if not self.frames:
            raise ValueError("no rows collected; nothing to draw a legend of")
        labels = labels or {}
        rows = pd.concat(self.frames, ignore_index=True)
        modality = (rows[self.modality_col].astype(str).to_numpy()
                    if self.modality_col and self.modality_col in rows.columns else None)
        files, categories = {}, {}
        missing = [k for k in self.color_keys if k not in rows.columns]
        if missing:
            print(f"  [warn] colour keys not in obs, skipped: {missing}")
        for key in [k for k in self.color_keys if k in rows.columns]:
            values = rows[key]
            values = values.astype(str) if values.dtype == object else values
            values.name = key
            skip = skip_unknown or key in self.masked
            fig = draw_legend_figure(values, key, labels.get(key, key), registry, skip, max_legend_entries,
                                     ncol, modality, self.modality_col,
                                     labels.get(self.modality_col or "modality", "Modality"), marker_style)
            files[key] = save_legend(fig, out_dir / f"legend_{_safe_column(key)}", dpi=dpi)
            if not _is_continuous(values):
                cats = sorted(values.astype(str).unique(), key=natural_key)
                categories[key] = [c for c in cats if not (skip and c.lower() in UNKNOWN_LABELS)]
        (out_dir / "manifest.json").write_text(json.dumps({
            "analysis": "representation_legend", **(manifest or {}), "models": self.models,
            "color_keys": self.color_keys, "categories": categories, "files": files,
            "palette": "joint" if registry is not None else "local",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }, indent=2), encoding="utf-8")
        print(f"wrote {out_dir}")
        return out_dir


# ---- shared options of plot_umap / plot_pca / plot_alignment ----------------------------

def add_color_args(parser) -> None:
    group = parser.add_argument_group(
        "colors and legends",
        "Category colors come from one stored palette per obs column "
        "(results/representation/_palettes/<column>.json), so a category has the same color "
        "in every figure. --no-legend and --legend-only make panels and one shared legend "
        "for a figure combined from several of them.")
    group.add_argument("--palette", default="joint", choices=["joint", "local"],
                       help="joint (default): the stored colors; local: each figure numbers its own "
                            "categories (the figures before the joint palette)")
    group.add_argument("--palette-file", type=Path, default=None,
                       help="YAML {column: {category: color}} pinning chosen colors (never written)")
    group.add_argument("--no-legend", action="store_true",
                       help="Draw the panels without any legend; files get '_nolegend'")
    group.add_argument("--legend-only", action="store_true",
                       help="Draw no embedding: one wide legend per --color key of the rows the call "
                            "would plot (all its models), under results/representation/_legends/<name>/")
    group.add_argument("--legend-name", default=None,
                       help="Folder of --legend-only (default: <script>_<modality>_<part>[_<filter>])")
    group.add_argument("--legend-columns", type=int, default=None,
                       help="Columns of a --legend-only legend (default: up to 6, so several rows)")


class ColorOptions:
    """What ``add_color_args`` asked for: the registry, legends on/off, the file suffix and,
    for ``--legend-only``, the collector."""

    def __init__(self, args, palettes_dir: Path | None, modality_col: str | None = "modality"):
        import sys

        if args.legend_only and args.no_legend:
            sys.exit("Error: --legend-only and --no-legend exclude each other")
        if args.palette == "local" and args.palette_file is not None:
            sys.exit("Error: --palette-file pins joint colors; drop --palette local")
        pinned = None
        if args.palette_file is not None:
            import yaml

            pinned = yaml.safe_load(Path(args.palette_file).read_text(encoding="utf-8")) or {}
            if not isinstance(pinned, dict) or not all(isinstance(v, dict) for v in pinned.values()):
                sys.exit(f"Error: --palette-file {args.palette_file} must map columns to {{category: color}}")
        self.registry = PaletteRegistry(palettes_dir, pinned) if args.palette == "joint" else None
        self.show_legend = not args.no_legend
        self.legend_only = bool(args.legend_only)
        self.suffix = "_nolegend" if args.no_legend else ""
        self.collector = LegendCollector(args.color or [], modality_col) if self.legend_only else None
        if self.registry is not None and palettes_dir is not None:
            print(f"[palette] joint colors from {palettes_dir}")


def palettes_dir_for(layout) -> Path | None:
    """The layout's palette directory, or None (colors for this call only, with a note)
    when the experiments root does not exist here (e.g. ``--input`` on a laptop)."""
    if layout.root.exists():
        return layout.palettes_dir
    print(f"  [note] experiments root {layout.root} not found: joint colors kept for this call only")
    return None


def save_figure(fig: plt.Figure, path: Path, dpi: int = 200) -> None:
    from matplotlib.legend import Legend

    path.parent.mkdir(parents=True, exist_ok=True)
    # Legends may reach past their axes and are not part of the tight bbox by default;
    # without this the last panel's legend could be cut off.
    extra = [c for ax in fig.axes for c in ax.get_children() if isinstance(c, Legend)]
    if fig._suptitle is not None:
        extra.append(fig._suptitle)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", bbox_extra_artists=extra)
    plt.close(fig)
    print(f"  wrote {path}")


def save_coords(
    obs: pd.DataFrame,
    coords: np.ndarray,
    path: Path,
    columns: tuple[str, str] = ("umap_1", "umap_2"),
) -> Path:
    """Coordinates plus obs, so a figure can be restyled without refitting the UMAP."""
    table = obs.copy()
    table[columns[0]] = coords[:, 0]
    table[columns[1]] = coords[:, 1]
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        table.to_parquet(path)
    except (ImportError, ValueError):
        path = path.with_suffix(".csv.gz")
        table.to_csv(path)
    print(f"  wrote {path}")
    return path
