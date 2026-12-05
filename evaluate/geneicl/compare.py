"""Compare models on a GeneICL task suite, optionally next to GeneICL's own result files.

    python -m evaluate.geneicl.compare --models unified_v1 pca [--suite benchmark] [--name main] \\
        [--reference scfoundation bulkformer en geneicl_trm_s0]

Reads ``results/geneicl_<suite>/<model>/probe_*.csv`` (``run_probe.py``) per model and,
for every ``--reference`` tag, ``<tag>_{classification,regression}.csv`` from GeneICL's
results directory (``--geneicl-results``, default ``<geneicl>/eval/benchmark/results``);
a missing reference is reported and skipped. ``--extra-results DIR ...`` adds directories
searched after that one (the first holding a tag's files wins), e.g. GeneICL runs shared
apart from the checkout. A reference ``NAME=TAG1+TAG2+...`` is the row ``ref:NAME``, the
mean of those runs (e.g. checkpoint seeds): per task and fold the metrics are averaged over
the members, which must share their folds; its pooled out-of-fold R2 is the mean of the
members' and a task counts as constant only when it is in every member. Rows are compared
on the tasks every row scored. Per task the fold metrics are averaged, then the tasks:

- classification: AUROC, AUPRC, balanced accuracy, MCC, macro F1;
- regression: Spearman, Pearson, mean-of-folds R2 and pooled out-of-fold R2 (all folds'
  predictions of a task pooled, the GeneICL paper's protocol; needs ``*.oof.csv``);
- the mean rank over tasks of AUROC / Spearman (1 = best).

Each suite mean is taken over the tasks where **every** row has a finite value of that
metric, so all rows are averaged over the same tasks. A row that predicts a constant on a
regression task (GeneICL's untuned probe does so where its fixed penalty zeroes every
coefficient) has no Spearman / Pearson there; without this rule its correlation mean
would cover only the tasks it did not give up on. ``reg_n_corr_tasks`` is the number of
regression tasks the correlation means use and ``reg_n_constant`` the tasks where that row
predicted a constant (``pred_constant`` in ``per_task.csv``).

Writes ``results/geneicl_<suite>/_compare/<name>/`` (``--name``, default ``default``): ``summary.csv`` (one row per
model or reference), ``per_task.csv`` and ``manifest.json`` (``"models"`` = the models of
this repository, ``"rows"`` = the rows as given, e.g. ``model@tuned``; the references are
listed apart, since they are GeneICL's files).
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

from evaluate._cli import parse_with_config  # noqa: E402
from evaluate.geneicl import suite as S  # noqa: E402
from evaluate.geneicl.run_probe import OUT_STEM, probe_dir, split_row, task_name  # noqa: E402

TASK_TYPES = ("classification", "regression")
METRICS = {
    "classification": ["auroc", "auprc", "balanced_accuracy", "mcc", "f1_macro"],
    "regression": ["spearman", "pearson", "r2"],
}
RANK_METRIC = {"classification": "auroc", "regression": "spearman"}
REFERENCE_PREFIX = "ref:"
CORR_METRICS = ("spearman", "pearson")
# A prediction counts as constant when its SD is below this share of the target's SD.
CONSTANT_TOL = 1e-9


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Compare models on a GeneICL task suite.")
    parser.add_argument("--root", type=Path, default=None, help="Experiments root")
    parser.add_argument("--geneicl-repo", type=Path, default=None,
                        help=f"GeneICL checkout, for --reference (default: ${S.GENEICL_ENV_VAR}, else ../GeneICL)")
    parser.add_argument("--geneicl-results", type=Path, default=None,
                        help="Directory of GeneICL's <tag>_<task_type>.csv (default: <geneicl>/eval/benchmark/results)")
    parser.add_argument("--extra-results", type=Path, nargs="*", default=[],
                        help="More directories of <tag>_<task_type>.csv, searched after --geneicl-results")
    parser.add_argument("--suite", default="benchmark", choices=list(S.SUITES))
    parser.add_argument("--models", nargs="*", default=[], help="Models scored by run_probe")
    parser.add_argument("--reference", nargs="*", default=[],
                        help="GeneICL result tags shown alongside (e.g. scfoundation en geneicl_trm_s0); "
                             "NAME=TAG1+TAG2 is the row ref:NAME, the per-fold mean of those runs")
    parser.add_argument("--name", default=None,
                        help="Name of this comparison: results/geneicl_<suite>/_compare/<name>/ (default: default)")
    from evaluate._recompute import add_recompute_arg

    add_recompute_arg(parser, comparison=True)
    return parser


def read_run(prefix: Path) -> dict[str, pd.DataFrame | None]:
    """``<prefix>_<task_type>.csv`` and ``<prefix>_regression.oof.csv``; None when absent."""
    out: dict[str, pd.DataFrame | None] = {}
    for tt in TASK_TYPES:
        path = prefix.parent / f"{prefix.name}_{tt}.csv"
        out[tt] = pd.read_csv(path) if path.exists() else None
    oof = prefix.parent / f"{prefix.name}_regression.oof.csv"
    out["oof"] = pd.read_csv(oof) if oof.exists() else None
    return out


def oof_members(run: dict) -> list[pd.DataFrame]:
    """The out-of-fold prediction tables of a run (several for a merged reference)."""
    if "oof_members" in run:
        return [m for m in run["oof_members"] if m is not None]
    return [run["oof"]] if run.get("oof") is not None else []


def run_pooled_r2(run: dict) -> dict[str, float]:
    """Per task: pooled out-of-fold R2, the mean over the run's members."""
    per = [pooled_r2(m) for m in oof_members(run)]
    tasks = set().union(*per) if per else set()
    return {t: float(np.nanmean([d.get(t, np.nan) for d in per])) for t in tasks}


def run_constant_tasks(run: dict) -> set[str]:
    """Tasks whose out-of-fold predictions are constant in every member of the run."""
    sets = [constant_tasks(m) for m in oof_members(run)]
    return set.intersection(*sets) if sets else set()


def pooled_r2(oof: pd.DataFrame | None) -> dict[str, float]:
    """Per task: R2 of all folds' out-of-fold predictions pooled."""
    if oof is None or oof.empty:
        return {}
    out = {}
    for task, g in oof.groupby("task_id"):
        y, p = g["y_true"].to_numpy(float), g["pred"].to_numpy(float)
        ss_tot = float(((y - y.mean()) ** 2).sum())
        out[str(task)] = 1.0 - float(((y - p) ** 2).sum()) / ss_tot if ss_tot > 0 else np.nan
    return out


def constant_tasks(oof: pd.DataFrame | None) -> set[str]:
    """Tasks where every fold's out-of-fold prediction is constant (from ``*.oof.csv``)."""
    if oof is None or oof.empty:
        return set()
    out = set()
    for task, g in oof.groupby("task_id"):
        y_sd = float(g["y_true"].std(ddof=0))
        pred_sd = g.groupby("fold")["pred"].std(ddof=0).fillna(0.0)
        if (pred_sd <= CONSTANT_TOL * max(y_sd, 1e-300)).all():
            out.add(str(task))
    return out


def has_probe(layout, suite: str, row: str) -> bool:
    """Whether ``row`` (a model, or ``model@tag``) has probe CSVs on ``suite``."""
    prefix = probe_dir(layout, suite, *split_row(row)) / OUT_STEM
    return any((prefix.parent / f"{prefix.name}_{tt}.csv").exists() for tt in TASK_TYPES)


def plain_models(rows) -> list[str]:
    """The model names of rows (``model@tag`` -> ``model``), in order, without repeats."""
    return list(dict.fromkeys(split_row(r)[0] for r in rows))


def per_task_table(runs: dict[str, dict]) -> tuple[pd.DataFrame, dict[str, int]]:
    """Fold-averaged metrics on the tasks every row scored; ``{task_type: n dropped}``.

    Regression rows get ``pred_constant``: no fold has a Spearman (benchmark.py leaves it
    NaN when the prediction is constant), or the OOF predictions are constant in every fold.
    """
    frames, dropped = [], {}
    for tt in TASK_TYPES:
        present = {label: run[tt] for label, run in runs.items() if run[tt] is not None and len(run[tt])}
        if len(present) < len(runs):
            absent = sorted(set(runs) - set(present))
            print(f"  [{tt}] no results for {absent}; {tt} is left out of the comparison")
            continue
        shared = set.intersection(*(set(df["task_id"]) for df in present.values()))
        everywhere = set.union(*(set(df["task_id"]) for df in present.values()))
        dropped[tt] = len(everywhere - shared)
        if dropped[tt]:
            print(f"  [{tt}] {dropped[tt]} tasks not scored by every row are left out")
        for label, df in present.items():
            cols = [c for c in METRICS[tt] if c in df.columns]
            sub = df[df["task_id"].isin(shared)]
            agg = sub.groupby(["task_id", "dataset"], as_index=False)[cols].mean()
            agg["n_folds"] = sub.groupby(["task_id", "dataset"])["fold"].nunique().to_numpy()
            if tt == "regression":
                agg["r2_pooled_oof"] = agg["task_id"].map(run_pooled_r2(runs[label]))
                const = run_constant_tasks(runs[label])
                no_corr = agg["spearman"].isna() if "spearman" in agg.columns else False
                agg["pred_constant"] = agg["task_id"].astype(str).isin(const) | no_corr
            agg.insert(0, "task_type", tt)
            agg.insert(0, "row", label)
            frames.append(agg)
    if not frames:
        return pd.DataFrame(), dropped
    table = pd.concat(frames, ignore_index=True)
    for tt, metric in RANK_METRIC.items():
        mask = table["task_type"] == tt
        if mask.any():
            table.loc[mask, f"rank_{metric}"] = (
                table[mask].groupby("task_id")[metric].rank(ascending=False, method="average"))
    return table, dropped


def summary_columns(tt: str) -> list[str]:
    return METRICS[tt] + (["r2_pooled_oof"] if tt == "regression" else []) + [f"rank_{RANK_METRIC[tt]}"]


def complete_tasks(table: pd.DataFrame, labels: list[str], tt: str, metric: str) -> list[str]:
    """The ``tt`` tasks where every row of ``labels`` has a finite ``metric``."""
    if table.empty or metric not in table.columns:
        return []
    sub = table[(table["task_type"] == tt) & table["row"].isin(labels)]
    if sub.empty:
        return []
    wide = sub.pivot_table(index="task_id", columns="row", values=metric, aggfunc="first", dropna=False)
    wide = wide.reindex(columns=[lab for lab in labels if lab in set(sub["row"])])
    return sorted(wide.index[wide.notna().all(axis=1)].astype(str))


def summarize(table: pd.DataFrame, labels: list[str], verbose: bool = True) -> pd.DataFrame:
    """Suite means per row, each over the tasks where every row has that metric."""
    keep: dict[tuple[str, str], list[str]] = {}
    for tt in TASK_TYPES:
        n_all = int(table.loc[table["task_type"] == tt, "task_id"].nunique()) if len(table) else 0
        for c in summary_columns(tt):
            keep[tt, c] = complete_tasks(table, labels, tt, c)
        if verbose and n_all:
            corr = keep[tt, "spearman"] if tt == "regression" else keep[tt, RANK_METRIC[tt]]
            if len(corr) < n_all:
                left = sorted(set(table.loc[table["task_type"] == tt, "task_id"].astype(str)) - set(corr))
                what = "Spearman / Pearson" if tt == "regression" else RANK_METRIC[tt]
                print(f"  [warn] {tt}: {len(left)} of {n_all} tasks lack a {what} for some row "
                      f"(constant predictions) and are left out of its mean, which uses the other "
                      f"{len(corr)}: {left}")
    rows = []
    for label in labels:
        row = {"row": label}
        for tt in TASK_TYPES:
            sub = table[(table["row"] == label) & (table["task_type"] == tt)] if len(table) else table
            row[f"n_{tt}_tasks"] = len(sub)
            for c in summary_columns(tt):
                vals = sub.loc[sub["task_id"].astype(str).isin(keep[tt, c]), c] if c in sub.columns else []
                row[f"{tt[:3]}_{c}"] = float(np.mean(vals)) if len(vals) else np.nan
            if tt == "regression":
                row["reg_n_corr_tasks"] = len(keep[tt, "spearman"])
                row["reg_n_constant"] = (int(sub["pred_constant"].sum())
                                         if "pred_constant" in sub.columns else 0)
        rows.append(row)
    return pd.DataFrame(rows)


def available_models(layout, suite: str) -> list[str]:
    """Models with ``run_probe`` results on ``suite`` (a ``probe_*.csv`` in their task directory)."""
    from experiments.layout import validate_model_name

    root = layout.task_root(task_name(suite))
    if not root.is_dir():
        return []
    out = []
    for d in sorted(root.iterdir()):
        if not d.is_dir() or d.name.startswith(("_", ".")):
            continue
        try:
            validate_model_name(d.name)
        except ValueError:
            continue
        if any((d / f"{OUT_STEM}_{tt}.csv").exists() for tt in TASK_TYPES):
            out.append(d.name)
    return out


def parse_reference(spec: str) -> tuple[str, list[str]]:
    """``TAG`` -> ``(TAG, [TAG])``; ``NAME=TAG1+TAG2`` -> ``(NAME, [TAG1, TAG2])``."""
    if "=" not in spec:
        return spec, [spec]
    name, _, tags = spec.partition("=")
    members = [t.strip() for t in tags.split("+") if t.strip()]
    if not name.strip() or not members:
        raise ValueError(f"bad --reference '{spec}': use TAG or NAME=TAG1+TAG2")
    return name.strip(), members


def find_reference(tag: str, dirs) -> tuple[dict | None, Path | None]:
    """The run of ``tag`` from the first directory of ``dirs`` holding its files."""
    for d in dirs:
        run = read_run(Path(d) / tag)
        if any(run[tt] is not None for tt in TASK_TYPES):
            return run, Path(d)
    return None, None


FOLD_KEYS = ["dataset", "task_id", "task_type", "fold"]


def merge_runs(name: str, members: dict[str, dict]) -> dict:
    """One run whose per-fold metrics are the mean of ``members`` (which must share folds)."""
    out: dict = {}
    for tt in TASK_TYPES:
        frames = {tag: run[tt] for tag, run in members.items() if run[tt] is not None}
        if not frames:
            out[tt] = None
            continue
        if len(frames) < len(members):
            sys.exit(f"Error: --reference {name}: {sorted(set(members) - set(frames))} have no {tt} results")
        keys = [c for c in ["task_id", "fold", "n_test"] if all(c in df.columns for df in frames.values())]
        folds = {tag: set(map(tuple, df[keys].astype(str).to_numpy())) for tag, df in frames.items()}
        first_tag = next(iter(folds))
        bad = [tag for tag, f in folds.items() if f != folds[first_tag]]
        if bad:
            sys.exit(f"Error: --reference {name}: {bad} do not have the same {tt} folds "
                     f"({'/'.join(keys)}) as {first_tag}; their per-fold mean would mix folds")
        df = pd.concat(frames.values(), ignore_index=True)
        group = [k for k in FOLD_KEYS if k in df.columns]
        num = [c for c in df.select_dtypes("number").columns if c not in group]
        merged = df.groupby(group, as_index=False, sort=False)[num].mean()
        merged.insert(0, "model", name)
        out[tt] = merged
    out["oof"] = None
    out["oof_members"] = [run["oof"] for run in members.values()]
    out["members"] = list(members)
    return out


def load_runs(layout, suite: str, models: list[str], reference: list[str] = (),
              geneicl_repo: Path | None = None, geneicl_results: Path | None = None,
              extra_results=(),
              ) -> tuple[dict[str, dict], list[str]]:
    """``{row label: run}`` for ``models`` then the found ``reference`` entries (``ref:<name>``).

    A reference is a tag, or ``NAME=TAG1+TAG2`` (the per-fold mean of those runs). Its tags
    are looked up in ``geneicl_results`` (default: the checkout's results), then in each
    ``extra_results`` directory. Each reference run records ``sources`` (tag -> directory).
    """
    runs: dict[str, dict] = {}
    for model in models:              # a row is a model, or model@tag (run_probe --run-tag)
        prefix = probe_dir(layout, suite, *split_row(model)) / OUT_STEM
        run = read_run(prefix)
        if all(run[tt] is None for tt in TASK_TYPES):
            sys.exit(f"Error: no {prefix}_*.csv; run evaluate.geneicl.run_probe for '{model}' first")
        runs[model] = run
    references = []
    if reference:
        main_dir = geneicl_results or S.resolve_geneicl(geneicl_repo) / "eval" / "benchmark" / "results"
        dirs = [Path(main_dir), *map(Path, extra_results or ())]
        for spec in reference:
            try:
                name, tags = parse_reference(spec)
            except ValueError as exc:
                sys.exit(f"Error: {exc}")
            found, sources = {}, {}
            for tag in tags:
                run, where = find_reference(tag, dirs)
                if run is None:
                    print(f"  [warn] no GeneICL results for '{tag}' in {[str(d) for d in dirs]}")
                    continue
                found[tag], sources[tag] = run, str(where)
            if len(found) < len(tags):
                print(f"  [warn] reference '{spec}' skipped (missing results)")
                continue
            run = found[tags[0]] if spec == name else merge_runs(name, found)
            run["sources"] = sources
            runs[REFERENCE_PREFIX + name] = run
            references.append(spec)
    return runs, references


def reference_sources(runs: dict[str, dict]) -> dict[str, str]:
    """Tag -> directory it was read from, over every reference row."""
    out: dict[str, str] = {}
    for run in runs.values():
        out.update(run.get("sources", {}))
    return out


def main(argv: list[str] | None = None) -> pd.DataFrame:
    from experiments.layout import ExperimentLayout

    args = parse_with_config(build_parser(), "geneicl_compare", argv)
    from evaluate._recompute import note_comparison

    note_comparison(args)
    if not (args.models or args.reference):
        sys.exit("Error: give --models and/or --reference")
    layout = ExperimentLayout.from_root(args.root)

    runs, references = load_runs(layout, args.suite, args.models, args.reference,
                                 args.geneicl_repo, args.geneicl_results, args.extra_results)
    if not runs:
        sys.exit("Error: nothing to compare")

    table, dropped = per_task_table(runs)
    summary = summarize(table, list(runs))
    from experiments.layout import DEFAULT_COMPARISON

    try:
        out_dir = layout.task_compare_dir(task_name(args.suite), args.name or DEFAULT_COMPARISON)
    except ValueError as exc:
        sys.exit(f"Error: --name: {exc}")
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "per_task.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    (out_dir / "manifest.json").write_text(json.dumps({
        "analysis": "geneicl", "suite": args.suite, "models": plain_models(args.models),
        "rows": list(args.models), "references": references,
        "reference_sources": reference_sources(runs),
        "n_tasks": {tt: int((table["task_type"] == tt).sum() // max(len(runs), 1)) if len(table) else 0
                    for tt in TASK_TYPES},
        "n_tasks_dropped": dropped,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")
    show = ["row", "n_classification_tasks", "cla_auroc", "cla_rank_auroc",
            "n_regression_tasks", "reg_n_corr_tasks", "reg_n_constant", "reg_spearman",
            "reg_r2_pooled_oof", "reg_rank_spearman"]
    with pd.option_context("display.width", 180, "display.max_columns", 14, "display.precision", 3):
        print(summary[[c for c in show if c in summary.columns]].to_string(index=False))
    print(f"wrote {out_dir}")
    return summary


if __name__ == "__main__":
    main()
