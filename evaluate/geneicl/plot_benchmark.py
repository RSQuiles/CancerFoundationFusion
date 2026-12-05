"""Figures comparing models on a GeneICL task suite.

    python -m evaluate.geneicl.plot_benchmark --name main [--models unified_v1 pca] \\
        [--plots summary_table heatmap_auroc] [--suite benchmark] [--reference scfoundation en] [--config cfg.yaml]

Reads the ``run_probe`` results of the selected models (``--models``; default every model
with results on the suite). ``--name`` (required) names the comparison, so one suite can
hold several comparisons of different models. The script computes the per-task and summary
tables with ``compare.py``'s own functions, so the numbers are those of ``compare`` run on
the same models. ``--reference`` adds GeneICL's own result files as ``ref:<tag>`` columns, as in
``compare``.

Plots (``--plots``; default all):

- ``heatmap_<metric>``: task x model heatmap of one metric, the best value of each task in
  bold, plus a mean row. Metrics: auroc, auprc, balanced_accuracy, mcc, f1_macro
  (classification), spearman, pearson, r2, r2_pooled_oof (regression). ``heatmaps``
  selects all of them.
- ``summary_table``: the ``compare`` summary table, the best value of each metric shaded
  and in bold (lowest for the mean ranks).
- ``cv_barplot``: one panel per metric, one bar per row = the mean over the shared tasks,
  error bar = SD over the CV folds of the per-fold suite value (fold k's value is the mean
  over tasks of fold k's score). ``--cv-metrics`` picks the metrics and their panel order
  (default: those of ``compare.METRICS``); the bars follow the ``--models`` order, then the
  ``--reference`` rows. Pooled out-of-fold R2 and the ranks have no per-fold value.

Writes ``results/geneicl_<suite>/_plots/<name>/``, next to the per-model
``run_probe`` results: one ``.png`` / ``.pdf`` per plot, the plotted numbers as
``per_task.csv``, ``summary.csv`` and ``cv_folds.csv``, and ``manifest.json`` (``"models"``,
references, plots). Rerunning a name overwrites its figures.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate._cli import add_row_labels_arg, display_name, parse_with_config, row_labels_or_exit  # noqa: E402
from evaluate._plot_style import (  # noqa: E402
    DEFAULT_HIGHLIGHT_TOP, HAIRLINE, INK, INK_2, MISSING, MUTED, SEQ_RAMP, SURFACE, Col,
    draw_metric_table, highlight_note, is_best, pyplot, save, series_colors,
)
from evaluate.geneicl import compare as C  # noqa: E402
from evaluate.geneicl import suite as S  # noqa: E402
from evaluate.geneicl.run_probe import task_name  # noqa: E402


# metric -> (task type, display name); every one is higher-is-better.
HEATMAP_METRICS: dict[str, tuple[str, str]] = {
    "auroc": ("classification", "AUROC"),
    "auprc": ("classification", "AUPRC"),
    "balanced_accuracy": ("classification", "Balanced accuracy"),
    "mcc": ("classification", "MCC"),
    "f1_macro": ("classification", "Macro F1"),
    "spearman": ("regression", "Spearman"),
    "pearson": ("regression", "Pearson"),
    "r2": ("regression", "R² (mean of folds)"),
    "r2_pooled_oof": ("regression", "R² (pooled out-of-fold)"),
}
HEATMAP_PLOTS = [f"heatmap_{m}" for m in HEATMAP_METRICS]
SUMMARY_PLOT = "summary_table"
CV_BARPLOT = "cv_barplot"
# Metrics with a per-fold value (no pooled OOF R2), the default of --cv-metrics, in order.
CV_METRICS = [m for tt in ("classification", "regression") for m in HEATMAP_METRICS
              if HEATMAP_METRICS[m][0] == tt and m != "r2_pooled_oof"]
PLOTS = [*HEATMAP_PLOTS, SUMMARY_PLOT, CV_BARPLOT]
PLOT_GROUPS = {"heatmaps": HEATMAP_PLOTS, "all": PLOTS}

# Summary-table columns, grouped by task type; rank columns are lower-is-better.
SUMMARY_COLUMNS = [
    Col("n_classification_tasks", "Tasks", "classification", None),
    Col("cla_auroc", "AUROC", "classification"),
    Col("cla_auprc", "AUPRC", "classification"),
    Col("cla_balanced_accuracy", "Bal. acc.", "classification"),
    Col("cla_mcc", "MCC", "classification"),
    Col("cla_f1_macro", "Macro F1", "classification"),
    Col("cla_rank_auroc", "Rank AUROC", "classification", "min", "{:.2f}"),
    Col("n_regression_tasks", "Tasks", "regression", None),
    Col("reg_n_constant", "Constant", "regression", None, "{:.0f}"),
    Col("reg_spearman", "Spearman", "regression"),
    Col("reg_pearson", "Pearson", "regression"),
    Col("reg_r2", "R²", "regression"),
    Col("reg_r2_pooled_oof", "R² pooled", "regression"),
    Col("reg_rank_spearman", "Rank Spearman", "regression", "min", "{:.2f}"),
]

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Figures comparing models on a GeneICL task suite.")
    parser.add_argument("--root", type=Path, default=None, help="Experiments root")
    parser.add_argument("--geneicl-repo", type=Path, default=None,
                        help=f"GeneICL checkout, for --reference (default: ${S.GENEICL_ENV_VAR}, else ../GeneICL)")
    parser.add_argument("--geneicl-results", type=Path, default=None,
                        help="Directory of GeneICL's <tag>_<task_type>.csv (default: <geneicl>/eval/benchmark/results)")
    parser.add_argument("--extra-results", type=Path, nargs="*", default=[],
                        help="More directories of <tag>_<task_type>.csv, searched after --geneicl-results")
    parser.add_argument("--suite", default="benchmark", choices=list(S.SUITES))
    parser.add_argument("--name", default=None,
                        help="Name of this comparison (required): results/geneicl_<suite>/_plots/<name>/")
    parser.add_argument("--models", nargs="*", default=[],
                        help="Models to plot (default: every model with run_probe results on the suite)")
    parser.add_argument("--reference", nargs="*", default=[],
                        help="GeneICL result tags shown alongside (e.g. scfoundation en); "
                             "NAME=TAG1+TAG2 is the row ref:NAME, the per-fold mean of those runs")
    parser.add_argument("--plots", nargs="*", default=[],
                        help=f"Plots to draw (default: all): {', '.join(PLOTS)}; or the groups "
                             f"{', '.join(PLOT_GROUPS)}")
    parser.add_argument("--cv-metrics", nargs="+", default=None,
                        help=f"cv_barplot: the metrics drawn, one panel each, in this order "
                             f"(default: {' '.join(CV_METRICS)})")
    parser.add_argument("--cv-columns", type=int, default=None,
                        help="cv_barplot: panels per row (default: as many as fit in about 18 inches)")
    parser.add_argument("--highlight-top", type=int, default=DEFAULT_HIGHLIGHT_TOP,
                        help="Metric tables: shade the top N values of each column, darker = better (0 = no shading; the best stays bold)")
    parser.add_argument("--formats", nargs="+", default=["png", "pdf"], help="Figure file formats")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--list", action="store_true", help="Print the available models and plots, then exit")
    from evaluate._recompute import add_recompute_arg

    add_row_labels_arg(parser)
    add_recompute_arg(parser, comparison=True)
    return parser


def select_models(requested: list[str], available: list[str], has_run=None) -> list[str]:
    """The models to plot, in order (default: every model with results on the suite).

    A requested ``model@tag`` row (``run_probe --run-tag`` / ``--probe tuned``) is accepted
    when ``has_run(row)`` finds its probe files.
    """
    if not available:
        sys.exit("Error: no model has GeneICL results; run evaluate.geneicl.run_probe first")
    if not requested:
        return list(available)
    models = list(dict.fromkeys(requested))
    unknown = [m for m in models if m not in available
               and not (has_run is not None and "@" in m and has_run(m))]
    if unknown:
        sys.exit(f"Error: no GeneICL results for {unknown}; available: {available}")
    return models


def select_cv_metrics(requested: list[str] | None) -> list[str]:
    """The cv_barplot metrics, in the given order (default: every ``CV_METRICS``)."""
    if not requested:
        return list(CV_METRICS)
    metrics = list(dict.fromkeys(requested))
    unknown = [m for m in metrics if m not in CV_METRICS]
    if unknown:
        hint = " (pooled OOF R2 has no per-fold value)" if "r2_pooled_oof" in unknown else ""
        sys.exit(f"Error: --cv-metrics: unknown {unknown}{hint}; choose from {CV_METRICS}")
    return metrics


def select_plots(requested: list[str]) -> list[str]:
    if not requested:
        return list(PLOTS)
    out: list[str] = []
    for name in requested:
        expanded = PLOT_GROUPS.get(name, [name])
        for p in expanded:
            if p not in PLOTS:
                sys.exit(f"Error: unknown plot {name!r}; choose from {PLOTS} or {list(PLOT_GROUPS)}")
            out.append(p)
    return list(dict.fromkeys(out))


# ---- drawing ----------------------------------------------------------------

def _label(row: str, labels: dict[str, str] | None = None) -> str:
    """Drawn name of a row (``--row-labels``; ``ref:<tag>`` -> ``<tag> (GeneICL)``)."""
    return display_name(row, labels)


def heatmap_matrix(table: pd.DataFrame, metric: str, rows: list[str]) -> pd.DataFrame:
    """Tasks (sorted by dataset, then task) x rows of one metric; empty when absent."""
    tt = HEATMAP_METRICS[metric][0]
    sub = table[table["task_type"] == tt] if len(table) else table
    if sub.empty or metric not in sub.columns or sub[metric].isna().all():
        return pd.DataFrame()
    mat = sub.pivot_table(index=["dataset", "task_id"], columns="row", values=metric, aggfunc="first")
    mat = mat.sort_index().reindex(columns=rows)
    mat.index = mat.index.get_level_values("task_id")
    return mat


def plot_heatmap(mat: pd.DataFrame, metric: str, suite: str, labels: dict[str, str] | None = None):
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    plt = pyplot()
    tt, display = HEATMAP_METRICS[metric]
    values = mat.to_numpy(float)
    means = np.nanmean(np.where(np.isfinite(values), values, np.nan), axis=0) \
        if np.isfinite(values).any() else np.full(values.shape[1], np.nan)
    n_tasks, n_cols = values.shape

    finite = values[np.isfinite(values)]
    vmin, vmax = (np.percentile(finite, 2), np.percentile(finite, 98)) if finite.size else (0.0, 1.0)
    if np.isclose(vmin, vmax):
        vmin, vmax = vmin - 0.5, vmax + 0.5
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_RAMP)
    def norm_value(v: float) -> float:
        return float((np.clip(v, vmin, vmax) - vmin) / (vmax - vmin))

    col_chars = max(len(_label(c, labels)) for c in mat.columns)
    width = 0.75 * n_cols + 1.6
    height = 0.26 * (n_tasks + 1.6) + 0.012 * col_chars * 9 + 0.9
    fig, ax = plt.subplots(figsize=(width, height))

    gap = 0.4  # blank band between the tasks and the mean row
    rows_y = list(range(n_tasks)) + [n_tasks + gap]
    all_values = np.vstack([values, means[None, :]])
    for i, y in enumerate(rows_y):
        best = is_best(all_values[i], "max")
        for j in range(n_cols):
            v = all_values[i, j]
            if np.isfinite(v):
                frac = float(norm_value(v))
                face = cmap(frac)
                text_color = "#ffffff" if frac > 0.55 else INK
                text = f"{v + 0.0:.2f}".replace("-0.00", "0.00")
            else:
                face, text_color, text = MISSING, MUTED, "n/a"
            ax.add_patch(Rectangle((j, y), 1, 1, facecolor=face, edgecolor=SURFACE, linewidth=1.5))
            ax.text(j + 0.5, y + 0.5, text, ha="center", va="center", fontsize=7, color=text_color,
                    fontweight="bold" if best[j] else "normal")

    ax.set_xlim(0, n_cols)
    ax.set_ylim(rows_y[-1] + 1, 0)
    ax.set_xticks(np.arange(n_cols) + 0.5, [_label(c, labels) for c in mat.columns], rotation=35, ha="left",
                  rotation_mode="anchor")
    ax.set_yticks(np.array(rows_y) + 0.5, [*mat.index, f"Mean ({n_tasks} tasks)"])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(length=0, labelsize=8)
    ax.xaxis.tick_top()
    for spine in ax.spines.values():
        spine.set_visible(False)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin, vmax))
    cbar = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.02, aspect=30,
                        extend="both" if finite.size and (finite.min() < vmin or finite.max() > vmax) else "neither")
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=7, length=0, colors=INK_2)
    cbar.set_label(display, fontsize=8, color=INK_2)
    ax.set_title(f"GeneICL {suite}: {display} per {tt} task", fontsize=10, color=INK, pad=10, loc="left")
    how = "All folds' predictions pooled" if metric == "r2_pooled_oof" else "Mean over folds"
    fig.text(0.0, 0.0, f"Bold: best per task. {how}; colors clipped to the 2nd-98th percentile.",
             fontsize=7, color=MUTED, ha="left", va="top", transform=ax.transAxes)
    return fig


def plot_summary_table(summary: pd.DataFrame, suite: str, highlight_top: int = DEFAULT_HIGHLIGHT_TOP,
                       labels: dict[str, str] | None = None):
    present = [tt for tt in C.TASK_TYPES
               if f"n_{tt}_tasks" in summary.columns and (summary[f"n_{tt}_tasks"] > 0).any()]
    cols = [Col(c.key, c.header, c.group.capitalize(), c.best, c.fmt) for c in SUMMARY_COLUMNS
            if c.group in present and c.key in summary.columns]
    note = f"{highlight_note(highlight_top)} Rank: mean per-task rank, 1 = best."
    if "regression" in present and "reg_n_corr_tasks" in summary.columns:
        n_reg = int(summary["n_regression_tasks"].max())
        n_corr = int(summary["reg_n_corr_tasks"].iloc[0])
        note += (f" Constant: regression tasks where the row predicts a constant (no Spearman)."
                 f" Spearman, Pearson and their rank: mean over the {n_corr} of {n_reg} regression"
                 " tasks where every row has a value.")
    return draw_metric_table(
        summary, [_label(r, labels) for r in summary["row"]], cols,
        f"GeneICL {suite}: mean over the tasks every row scored", note,
        highlight_top=highlight_top)


def fold_summary(runs: dict[str, dict], table: pd.DataFrame, rows: list[str],
                 metrics: list[str] | None = None) -> pd.DataFrame:
    """Per row and metric: mean and SD over the CV folds of the per-fold suite value.

    Fold k's suite value is the mean over the shared tasks of fold k's score: the tasks of
    ``table`` where every row has a finite fold-mean of the metric (``compare.complete_tasks``,
    the tasks the summary table averages). ``metrics`` (default every ``CV_METRICS``) sets which metrics and their order. A row
    whose probe file has no ``fold`` column is left out with a warning.
    Columns: row, task_type, metric, mean, sd (ddof=1), n_folds, n_tasks.
    """
    columns = ["row", "task_type", "metric", "mean", "sd", "n_folds", "n_tasks"]
    out = []
    if table.empty:
        return pd.DataFrame(columns=columns)
    warned: set[tuple[str, str]] = set()
    for metric in metrics or CV_METRICS:
        tt = HEATMAP_METRICS[metric][0]
        shared = set(C.complete_tasks(table, rows, tt, metric))
        if not shared:
            continue
        for row in rows:
            df = runs[row][tt]
            if df is None or "fold" not in df.columns:
                if (row, tt) not in warned:
                    print(f"  [warn] {row}: no per-fold {tt} scores; left out of {CV_BARPLOT}")
                    warned.add((row, tt))
                continue
            if metric not in df.columns:
                continue
            sub = df[df["task_id"].astype(str).isin(shared)]
            per_fold = sub.groupby("fold")[metric].mean().dropna()
            out.append({
                "row": row, "task_type": tt, "metric": metric,
                "mean": float(per_fold.mean()) if len(per_fold) else np.nan,
                "sd": float(per_fold.std(ddof=1)) if len(per_fold) > 1 else np.nan,
                "n_folds": int(len(per_fold)), "n_tasks": int(sub["task_id"].nunique()),
            })
    return pd.DataFrame(out, columns=columns)


def plot_cv_barplot(folds: pd.DataFrame, rows: list[str], suite: str, max_width: float = 18.0,
                    labels: dict[str, str] | None = None, n_cols: int | None = None):
    """One panel per metric, in the order of ``folds``, bars = ``rows`` in the given order,
    error bars = SD over folds. Panels wrap to stay within about ``max_width`` inches, or
    ``n_cols`` per row when given (``--cv-columns``)."""
    from matplotlib.patches import Patch

    plt = pyplot()
    metrics = list(dict.fromkeys(folds["metric"]))
    colors = dict(zip(rows, series_colors(len(rows))))
    panel_w = max(2.2, 0.3 * len(rows) + 0.8)
    n_cols = min(len(metrics), n_cols) if n_cols else max(1, min(len(metrics), int(max_width // panel_w)))
    n_lines = -(-len(metrics) // n_cols)
    fig, axes = plt.subplots(n_lines, n_cols, figsize=(panel_w * n_cols, 3.0 * n_lines + 0.4),
                             squeeze=False)
    x = np.arange(len(rows))
    vertical = len(rows) > 10          # values rotated, else neighbouring numbers merge
    value_size = 6 if len(rows) <= 8 else 5.5
    for ax in axes.flat[len(metrics):]:
        ax.set_visible(False)
    for ax, metric in zip(axes.flat, metrics):
        tt, display = HEATMAP_METRICS[metric]
        sub = folds[folds["metric"] == metric].set_index("row")
        mean = sub["mean"].reindex(rows).to_numpy(float)
        sd = sub["sd"].reindex(rows).to_numpy(float)
        err = np.where(np.isfinite(sd), sd, 0.0)
        ax.bar(x, np.nan_to_num(mean), width=0.75, color=[colors[r] for r in rows], yerr=err, capsize=2.5,
               error_kw={"elinewidth": 0.8, "ecolor": INK_2, "capthick": 0.8})
        finite = np.isfinite(mean)
        lo = float(np.min(np.r_[(mean - err)[finite], 0.0]))
        hi = float(np.max(np.r_[(mean + err)[finite], 0.0]))
        ymin, ymax = (0.0, 1.0) if lo >= 0 and hi <= 1 else (min(lo, 0.0), hi)
        pad = (0.22 if vertical else 0.12) * ((ymax - ymin) or 1.0)
        ax.set_ylim(ymin - (pad if ymin < 0 else 0), ymax + pad)
        if (ymin, ymax) == (0.0, 1.0):    # bounded: no tick in the padding above 1
            ax.set_yticks(np.linspace(0, 1, 6))
        best = is_best(mean, "max")
        for k, (m, e) in enumerate(zip(mean, err)):
            if not np.isfinite(m):
                ax.text(x[k], 0, "n/a", ha="center", va="bottom", fontsize=value_size, color=MUTED,
                        rotation=90 if vertical else 0)
                continue
            up = m >= 0
            ax.text(x[k], m + e if up else m - e, f" {m:.2f} " if vertical else f"{m:.2f}", ha="center",
                    va="bottom" if up else "top", fontsize=value_size, color=INK,
                    rotation=90 if vertical else 0, fontweight="bold" if best[k] else "normal")
        ax.axhline(0, color=HAIRLINE, linewidth=0.8)
        ax.set_xticks([])
        n_tasks = int(sub["n_tasks"].max())
        ax.set_title(f"{display}\n{tt}, {n_tasks} tasks", fontsize=9, color=INK)
        ax.tick_params(labelsize=7, length=2)
        ax.grid(axis="y", color=HAIRLINE, linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    n_leg = max(1, min(len(rows), int(panel_w * n_cols // 2.6)))
    leg_lines = -(-len(rows) // n_leg)
    bottom = 0.02 + 0.22 * leg_lines / fig.get_figheight()
    fig.legend(handles=[Patch(facecolor=colors[r], label=_label(r, labels)) for r in rows], loc="lower center",
               ncol=n_leg, fontsize=7.5, frameon=False, bbox_to_anchor=(0.5, 0.0))
    n_folds = sorted(set(folds["n_folds"].astype(int)))
    folds_txt = str(n_folds[0]) if len(n_folds) == 1 else f"{n_folds[0]}-{n_folds[-1]}"
    fig.suptitle(f"GeneICL {suite}: mean over the tasks every row scored, error bars = SD over "
                 f"{folds_txt} CV folds", fontsize=10, color=INK, x=0.01, ha="left")
    fig.text(0.01, -0.01, "Fold k's value is the mean over tasks of fold k's score. Bold: best mean "
             "per metric. Pooled out-of-fold R² and the ranks have no per-fold value.",
             fontsize=7, color=MUTED, ha="left", va="top")
    fig.tight_layout(rect=(0, bottom, 1, 0.96))
    return fig


# ---- main -------------------------------------------------------------------

def main(argv: list[str] | None = None) -> Path | None:
    from experiments.layout import ASSESSMENT_MANIFEST, ExperimentLayout

    args = parse_with_config(build_parser(), "geneicl_plot", argv)
    from evaluate._recompute import note_comparison

    note_comparison(args)
    if not args.name and not args.list:
        sys.exit("Error: give --name (the comparison's folder under results/geneicl_<suite>/_plots/)")
    layout = ExperimentLayout.from_root(args.root)
    available = C.available_models(layout, args.suite)
    if args.list:
        print(f"models with GeneICL {args.suite} results: {available or 'none'}")
        print(f"plots: {PLOTS} (groups: {list(PLOT_GROUPS)})")
        return None
    try:
        out_dir = layout.task_plot_dir(task_name(args.suite), args.name)
    except ValueError as exc:
        sys.exit(f"Error: --name: {exc}")
    models = select_models(args.models, available, lambda r: C.has_probe(layout, args.suite, r))
    plots = select_plots(args.plots)
    cv_metrics = select_cv_metrics(args.cv_metrics)
    if args.cv_columns is not None and args.cv_columns < 1:
        sys.exit(f"Error: --cv-columns must be at least 1, got {args.cv_columns}")

    runs, references = C.load_runs(layout, args.suite, models, args.reference,
                                   args.geneicl_repo, args.geneicl_results, args.extra_results)
    table, dropped = C.per_task_table(runs)
    rows = list(runs)
    labels = row_labels_or_exit(args, rows)
    summary = C.summarize(table, rows)

    if (out_dir / ASSESSMENT_MANIFEST).exists():
        print(f"  [note] comparison '{args.name}' exists; its figures are overwritten")
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "per_task.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    folds = fold_summary(runs, table, rows, cv_metrics) if CV_BARPLOT in plots else None
    if folds is not None:
        folds.to_csv(out_dir / "cv_folds.csv", index=False)
    print(f"plotting {rows} -> {out_dir}")

    written: dict[str, list[str]] = {}
    skipped: dict[str, str] = {}
    for plot in plots:
        if plot == SUMMARY_PLOT:
            if table.empty:
                skipped[plot] = "no shared tasks"
                continue
            fig = plot_summary_table(summary, args.suite, args.highlight_top, labels)
        elif plot == CV_BARPLOT:
            plotted = [r for r in rows if folds is not None and (folds["row"] == r).any()]
            if not plotted:
                skipped[plot] = "no per-fold scores on the shared tasks"
                print(f"  [skip] {plot}: no per-fold scores on the shared tasks")
                continue
            fig = plot_cv_barplot(folds, plotted, args.suite, labels=labels, n_cols=args.cv_columns)
        else:
            metric = plot[len("heatmap_"):]
            mat = heatmap_matrix(table, metric, rows)
            if mat.empty:
                skipped[plot] = f"no {metric} values"
                print(f"  [skip] {plot}: no {metric} values on the shared tasks")
                continue
            fig = plot_heatmap(mat, metric, args.suite, labels)
        written[plot] = save(fig, out_dir / plot, args.formats, args.dpi)

    (out_dir / ASSESSMENT_MANIFEST).write_text(json.dumps({
        "analysis": "geneicl_plot", "suite": args.suite, "name": args.name,
        "models": C.plain_models(models), "rows": models, "references": references,
        "reference_sources": C.reference_sources(runs),
        "plots": written, "skipped": skipped, "n_tasks_dropped": dropped,
        "highlight_top": args.highlight_top, "row_labels": labels,
        **({"cv_metrics": list(dict.fromkeys(folds["metric"])), "cv_columns": args.cv_columns}
           if CV_BARPLOT in written else {}),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")
    print(f"wrote {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()
