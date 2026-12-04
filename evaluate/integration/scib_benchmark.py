"""scIB integration benchmark of several models' embeddings across modalities.

Reads ``embeddings/<model>/<modality>_<part>.h5ad`` (``embed/embed_splits.py``) for each
model, keeps the rows every model embedded, filters and subsamples them ONCE (so every
model is scored on the same rows), and runs ``scib_metrics``' Benchmarker with the
modality as batch and a biological label (e.g. tissue) as label.

    python -m evaluate.integration.scib_benchmark --name tissue_s0_test \\
        --models unified_v1 bulkformer --pre-integrated pca \\
        --modalities bulk pseudobulk --per-modality bulk=all pseudobulk=all --label-key tissue_general

Writes ``results/scib_benchmark/<name>/``: ``scib.csv`` (``get_results(min_max_scale=False,
clean_names=True)``, the trailing ``Metric Type`` row included), ``scib_minmax.csv``,
``label_batch.csv`` (the pre-flight crosstab), ``meta.json``, ``manifest.json`` listing the
models, and the classical scIB results table (``scib_plot.py``) as
``scib_results.{png,pdf,svg}`` (raw values) and ``scib_results_minmax.*`` (min-max scaled).

The table's rows are the model names unless ``--row-labels MODEL=LABEL ...`` renames them
(a YAML mapping in the config works too); the CSVs keep the model names. To change the
labels later without rerunning the benchmark:

    python -m evaluate.integration.scib_benchmark --name tissue_s0_test --plot-only \
        --row-labels unified_v1="CF unified" bulkformer=BulkFormer

**XLA autotuning is off by default.** scib_metrics runs on JAX; on the GPU nodes XLA's
kernel autotuning made each metric stall for minutes while compiling (the "Very slow
compile?" alarm). ``--xla_gpu_autotune_level=0`` is added to ``XLA_FLAGS`` before JAX
starts, unless ``XLA_FLAGS`` already sets a level or ``--xla-autotune`` is given. The
effective flags are recorded in ``meta.json`` (``xla_flags``).

Reading the numbers:

- **Batch correction** here means *modality mixing*: bras, iLISI and graph connectivity
  (kBET with ``--kbet``; slow). BRAS and kBET work inside each label and skip labels
  present in one modality only; the pre-flight report says how many labels qualify, and
  with fewer than 2 they measure almost nothing: rank on iLISI then.
- **PCR comparison** needs a non-integrated reference embedding: ``--pre-integrated
  pca`` (the reserved PCA pseudo-model) enables it. Listed under ``--models`` as well, the
  same embedding is also a row (the "unintegrated" baseline of scIB tables; its PCR
  comparison is then against itself). Without ``--pre-integrated`` PCR is off.
- BRAS uses cosine distance while iLISI and the UMAPs use Euclidean, so they can disagree.
- **Shared labels** (``--shared-labels``): only labels every modality of the run has are
  kept (after ``--filter``). A tissue only one modality has stays apart rightly, but the
  label-free iLISI and PCR count that as a batch effect. Isolated labels is then off (every
  label would be "isolated"); ``meta.json`` lists ``dropped_labels``.
- **Matched modalities** (``--match-labels``, ``--match-cap N``): per label, the same number
  of rows from every modality (the smallest count, after ``--filter`` / ``--shared-labels``),
  seeded. Otherwise the larger modality (bulk vs pseudobulk is ~9:1 in leiden_s1) fills
  every kNN neighborhood and every per-label silhouette, and iLISI, graph connectivity,
  kBET, PCR and BRAS mostly describe it. Replaces ``--per-modality``. With ``--no-recompute``
  a stored ``scib.csv`` made with another row selection (e.g. before matching) is not
  merged: every model is recomputed.
- **Bio conservation only** (``--bio-only``): no batch-correction metric is computed, so
  one modality is enough (several are pooled). The table then has a "Bio conservation"
  score and no "Total". kBET and ``--pre-integrated`` are batch-only and refused; list
  ``pca`` under ``--models`` to show it as a baseline row instead::

      python -m evaluate.integration.scib_benchmark --name tissue_bulk --models m1 m2 pca \\
          --modalities bulk --per-modality bulk=all --label-key tissue_general --bio-only

``scib_metrics`` lives in the ``bulkFM`` conda env, not the bionemo container
(``scib_benchmark.sh`` activates it). ``--dry-run`` stops after the pre-flight report and
needs no scib_metrics.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate._cli import add_row_labels_arg, display_name, load_row_labels, parse_quotas, parse_with_config  # noqa: E402
from evaluate.io import EMB_KEY, load_embedding, panel_hashes  # noqa: E402
from evaluate.modalities import MOD_BULK, MOD_PB  # noqa: E402
from experiments.layout import ExperimentLayout, canonical_modality, validate_model_name  # noqa: E402
from utils.sampling import describe_match, filter_mask, match_label_rows, parse_filter_specs, stratified_subsample  # noqa: E402

UNKNOWN_LABEL = "unknown"


# --skip-metrics name -> (group, BioConservation / BatchCorrection keyword)
SKIPPABLE_METRICS = {
    "isolated_labels": ("bio", "isolated_labels"),
    "silhouette_label": ("bio", "silhouette_label"),
    "clisi": ("bio", "clisi_knn"),
    "nmi_ari_kmeans": ("bio", "nmi_ari_cluster_labels_kmeans"),
    "bras": ("batch", "bras"),
    "ilisi": ("batch", "ilisi_knn"),
    "graph_connectivity": ("batch", "graph_connectivity"),
}


def metric_flags(args) -> tuple[dict, dict | None]:
    """``(BioConservation kwargs, BatchCorrection kwargs or None with --bio-only)``.

    Exits when ``--skip-metrics`` leaves a group with no metric."""
    skip = set(getattr(args, "skip_metrics", None) or [])
    bio = {
        # With --shared-labels every label is in every batch, so "isolated" would mean all.
        "isolated_labels": not (args.bio_only or args.shared_labels), "silhouette_label": True,
        "clisi_knn": True, "nmi_ari_cluster_labels_kmeans": True,
        "nmi_ari_cluster_labels_leiden": args.leiden,
    }
    batch = None if args.bio_only else {
        "bras": True, "ilisi_knn": True, "graph_connectivity": True, "kbet_per_label": args.kbet,
        "pcr_comparison": args.pre_integrated is not None,
    }
    for name in skip:
        group, key = SKIPPABLE_METRICS[name]
        if group == "bio":
            bio[key] = False
        elif batch is not None:
            batch[key] = False
    if not any(bio.values()):
        sys.exit(f"Error: --skip-metrics {sorted(skip)} leaves no bio-conservation metric")
    if batch is not None and not any(batch.values()):
        sys.exit(f"Error: --skip-metrics {sorted(skip)} leaves no batch-correction metric")
    return bio, batch


# The get_results(clean_names=True) columns of each --skip-metrics metric.
METRIC_COLUMNS = {
    "isolated_labels": ["Isolated labels"], "silhouette_label": ["Silhouette label"], "clisi": ["cLISI"],
    "nmi_ari_kmeans": ["KMeans NMI", "KMeans ARI"], "bras": ["BRAS"], "ilisi": ["iLISI"],
    "graph_connectivity": ["Graph connectivity"],
}


def align_stored_metrics(stored: pd.DataFrame, args) -> tuple[pd.DataFrame, list[str]]:
    """``(stored without the metrics this run skips, metrics this run computes that stored lacks)``.

    Each metric is per embedding on the same rows, and the aggregates are rebuilt on merge
    (``scib_plot.merge_results``), so stored rows with extra metrics are reused as they are,
    minus those columns. Only a missing metric needs the stored rows recomputed. Read from the
    table itself, not from meta.json."""
    bio, batch = metric_flags(args)
    flags = {**bio, **(batch or {})}
    drop, missing = [], []
    for name, (_, key) in SKIPPABLE_METRICS.items():
        cols = METRIC_COLUMNS[name]
        if key not in flags:  # a batch metric with --bio-only: not in either table
            continue
        if flags[key]:
            if not all(c in stored.columns for c in cols):
                missing.append(name)
        else:
            drop += [c for c in cols if c in stored.columns]
    if drop:
        print(f"[reuse] stored rows: dropped {drop} (skipped in this run)")
        stored = stored.drop(columns=drop)
    return stored, missing


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="scIB integration benchmark across modalities.")
    parser.add_argument("--root", type=Path, default=None, help="Experiments root")
    parser.add_argument("--name", default=None, help="Analysis name -> results/scib_benchmark/<name>/")
    parser.add_argument("--models", nargs="+", default=None, help="Models to benchmark (embeddings/<model>/)")
    parser.add_argument("--pre-integrated", default=None,
                        help="Model used as the non-integrated reference (e.g. pca); enables PCR comparison")
    parser.add_argument("--part", default="test", choices=["test", "train_subset"])
    parser.add_argument("--variant", default=None,
                        help="Embedding variant to read: embeddings/<model>/<variant>/ "
                             "(default: the model's own files)")
    parser.add_argument("--modalities", nargs="+", default=[MOD_BULK, MOD_PB])
    parser.add_argument("--per-modality", nargs="*", default=[], metavar="MOD=N|all",
                        help="Rows per modality, stratified by the label (default: all)")
    parser.add_argument("--batch-key", default="modality", help="obs column used as batch")
    parser.add_argument("--label-key", default="tissue_general", help="obs column used as biological label")
    parser.add_argument("--filter", nargs="*", default=[], metavar="COL=V1,V2")
    parser.add_argument("--min-label-cells", type=int, default=10,
                        help="Cells a label needs (with >= 2 batches) to count as usable by BRAS/kBET")
    parser.add_argument("--kbet", action="store_true", help="Also run kBET per label (slow)")
    parser.add_argument("--leiden", action="store_true", help="Also run Leiden NMI/ARI (slow)")
    parser.add_argument("--skip-metrics", nargs="*", default=[], choices=sorted(SKIPPABLE_METRICS),
                        metavar="METRIC",
                        help="Benchmarker metrics not to compute: " + ", ".join(sorted(SKIPPABLE_METRICS))
                             + " (the aggregates are the means of the others; kbet, leiden and PCR "
                               "have their own flags)")
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Pre-flight report only; no scib_metrics needed")
    parser.add_argument("--bio-only", action="store_true",
                        help="Bio conservation metrics only (no batch correction); allows a single modality")
    parser.add_argument("--shared-labels", action="store_true",
                        help="Keep only labels present in every modality of the run (after --filter); "
                             "isolated labels is then off. A tissue only one modality has is not a "
                             "batch effect, but iLISI and PCR would count it as one")
    parser.add_argument("--match-labels", action="store_true",
                        help="Per label, draw the same number of rows from every modality of the run: "
                             "min over the modalities (after --filter / --shared-labels), so the kNN "
                             "batch metrics and BRAS are not dominated by the larger modality. A label "
                             "one modality lacks gets 0 rows. Replaces --per-modality")
    parser.add_argument("--match-cap", type=int, default=None, metavar="N",
                        help="With --match-labels: at most N rows per label and modality")
    add_row_labels_arg(parser)
    parser.add_argument("--plot-only", action="store_true",
                        help="Redraw the results table from an earlier run's CSVs (needs only plottable)")
    parser.add_argument("--plot-formats", nargs="+", default=["png", "pdf", "svg"],
                        help="File formats of the results table figure")
    parser.add_argument("--xla-autotune", action="store_true",
                        help="Keep XLA's GPU kernel autotuning (default: off, it stalled JAX compiles "
                             "for minutes per metric)")
    from evaluate._recompute import add_recompute_arg

    add_recompute_arg(parser)
    return parser


XLA_AUTOTUNE_FLAG = "--xla_gpu_autotune_level"


def configure_xla(keep_autotune: bool = False, environ=None) -> str:
    """Turn XLA's GPU autotuning off for scib_metrics' JAX, unless asked not to.

    Adds ``--xla_gpu_autotune_level=0`` to ``XLA_FLAGS``, keeping any other flags, unless
    a level is already set there or ``keep_autotune``. Must run before JAX initializes
    its backend (scib_metrics is imported later, in ``run_benchmark``). Returns the
    effective ``XLA_FLAGS``.
    """
    environ = os.environ if environ is None else environ
    flags = environ.get("XLA_FLAGS", "")
    if keep_autotune or XLA_AUTOTUNE_FLAG in flags:
        return flags
    flags = f"{flags} {XLA_AUTOTUNE_FLAG}=0".strip()
    environ["XLA_FLAGS"] = flags
    print(f"[xla] GPU autotuning off ({XLA_AUTOTUNE_FLAG}=0); pass --xla-autotune to keep it")
    return flags


def draw_figures(out_dir: Path, args, labels: dict[str, str]) -> list[str]:
    """The results table figures; a failure only warns, since the CSVs are the result."""
    from evaluate.integration.scib_plot import draw_scib_figures

    try:
        return draw_scib_figures(out_dir, labels, args.plot_formats)
    except ValueError as exc:  # bad --row-labels
        sys.exit(f"Error: {exc}")
    except Exception as exc:  # noqa: BLE001 - the CSVs are the result; the figure is a convenience
        print(f"  [warn] results table figure failed ({type(exc).__name__}: {exc})")
        return []


def update_manifest(out_dir: Path, **fields) -> None:
    path = out_dir / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"analysis": "scib"}
    manifest.update(fields)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def plot_only(layout: ExperimentLayout, args, labels: dict[str, str]) -> Path:
    out_dir = layout.scib_dir(args.name)
    if not (out_dir / "scib.csv").exists():
        sys.exit(f"Error: {out_dir / 'scib.csv'} not found; run the benchmark first")
    figures = draw_figures(out_dir, args, labels)
    update_manifest(out_dir, row_labels=labels, figures=figures)
    print(f"wrote {out_dir}")
    return out_dir


def load_models(layout: ExperimentLayout, models: list[str], modalities: list[str], part: str,
                variant: str | None = None):
    """``(obs, {model: embedding})`` on the rows every model has, row names ``<mod>:<obs name>``."""
    obs_parts, embs, hashes = [], {m: [] for m in models}, {}
    for mod in modalities:
        loaded = {m: load_embedding(layout, m, mod, part, variant) for m in models}
        names = None
        for m, a in loaded.items():
            names = set(a.obs_names) if names is None else names & set(a.obs_names)
        for m, a in loaded.items():
            if a.n_obs != len(names):
                print(f"  [warn] {m}/{mod}_{part}: {a.n_obs - len(names)} rows not embedded by every model, dropped")
        if not names:
            raise ValueError(f"No {mod} row is embedded by every model")
        order = [n for n in loaded[models[0]].obs_names if n in names]
        obs = loaded[models[0]].obs.loc[order].copy()
        obs.index = [f"{mod}:{n}" for n in order]
        obs_parts.append(obs)
        for m, a in loaded.items():
            embs[m].append(np.asarray(a[order].obsm[EMB_KEY], dtype=np.float32))
        for m in models:
            hashes.setdefault(m, {}).update(
                panel_hashes(layout, m, [layout.embedding_file(m, mod, part, variant)], variant))
    obs = pd.concat(obs_parts)
    return obs, {m: np.concatenate(v) for m, v in embs.items()}, hashes


def unshared_labels(obs: pd.DataFrame, keep: np.ndarray, label_key: str, batch_key: str,
                    modalities: list[str]) -> list[str]:
    """Labels of the kept rows that are missing from at least one of ``modalities``."""
    sub = obs[keep]
    labels = sub[label_key].astype(str)
    batches = sub[batch_key].astype(str)
    per_mod = [set(labels[batches == m]) for m in modalities]
    return sorted(set().union(*per_mod) - set.intersection(*per_mod)) if per_mod else []


def selection_settings(args, modalities: list[str]) -> dict:
    """The settings that decide which rows are scored (stored in meta.json)."""
    return {"modalities": list(modalities), "part": args.part, "variant": args.variant,
            "batch_key": args.batch_key, "label_key": args.label_key,
            "filters": parse_filter_specs(args.filter), "shared_labels": bool(args.shared_labels),
            "match_labels": bool(getattr(args, "match_labels", False)),
            "match_cap": getattr(args, "match_cap", None),
            "per_modality": [] if getattr(args, "match_labels", False) else list(args.per_modality or []),
            "seed": args.seed}


def selection_changes(meta_path: Path, args, modalities: list[str]) -> list[str]:
    """Row-selection settings that differ from a stored run's meta.json. A meta from before
    an option existed counts as its default (e.g. ``match_labels`` false). No meta: none."""
    if not meta_path.exists():
        return []
    old = json.loads(meta_path.read_text(encoding="utf-8"))
    defaults = {"variant": None, "shared_labels": False, "match_labels": False, "match_cap": None,
                "per_modality": [], "filters": {}}
    new = selection_settings(args, modalities)
    if new["match_labels"] and old.get("match_labels"):
        old_pm = []  # ignored when matching
    else:
        old_pm = list(old.get("per_modality") or [])
    changed = []
    for key, value in new.items():
        before = old_pm if key == "per_modality" else old.get(key, defaults.get(key))
        if key == "modalities" and before is not None:
            before = list(before)
        if before != value:
            changed.append(f"{key}: {before!r} -> {value!r}")
    return changed


def matched_rows(obs: pd.DataFrame, keep: np.ndarray, label_key: str, batch_key: str,
                 modalities: list[str], cap: int | None = None, seed: int = 0):
    """Per label, the same number of rows from every modality: ``n = min`` over the
    modalities of the label's kept rows (at most ``cap``). A label missing from one
    modality gets none. Seeded and in a fixed order (modalities as given, labels sorted),
    so equal obs and seed give equal rows (``utils.sampling.match_label_rows``, shared with
    the matched alignment UMAPs). Returns the boolean mask and ``{label: n}``."""
    labels = obs[label_key].astype(object).where(obs[label_key].notna(), UNKNOWN_LABEL).astype(str).to_numpy()
    batches = obs[batch_key].astype(str).to_numpy()
    mask, matched = match_label_rows(labels, batches, keep, modalities, cap=cap, seed=seed)
    in_run = np.isin(batches, list(modalities)) & np.asarray(keep, dtype=bool)
    for line in describe_match(matched, set(labels[in_run]), cap):
        print(line)
    return mask, matched


def select_rows(obs: pd.DataFrame, args, modalities: list[str], return_dropped: bool = False):
    """Filter, then (``--shared-labels``) labels every modality has, then a label-stratified
    subsample per batch value (modality); boolean mask (and the dropped labels)."""
    filters = parse_filter_specs(args.filter)
    keep = filter_mask(obs, filters, label="embeddings") if filters else np.ones(len(obs), bool)
    dropped: list[str] = []
    if getattr(args, "shared_labels", False):
        dropped = unshared_labels(obs, keep, args.label_key, args.batch_key, modalities)
        out = obs[args.label_key].astype(str).isin(dropped).to_numpy()
        print(f"  --shared-labels: {len(dropped)} labels not in every modality dropped "
              f"({int((keep & out).sum())} rows), e.g. {dropped[:5]}")
        keep = keep & ~out
    if getattr(args, "match_labels", False):
        mask, matched = matched_rows(obs, keep, args.label_key, args.batch_key, modalities,
                                     cap=getattr(args, "match_cap", None), seed=args.seed)
        args._matched_per_label = matched  # for meta.json
        return (mask, dropped) if return_dropped else mask
    quotas = parse_quotas(args.per_modality, modalities)
    chosen = set()
    for mod in modalities:
        sub = obs[keep & (obs[args.batch_key].astype(str) == mod).to_numpy()] if args.batch_key in obs else obs[keep]
        strata = [args.label_key] if args.label_key in sub.columns else []
        chosen |= set(stratified_subsample(sub, quotas.get(mod), strata, seed=args.seed))
    mask = obs.index.isin(list(chosen))
    return (mask, dropped) if return_dropped else mask


def label_batch_report(obs: pd.DataFrame, batch_key: str, label_key: str, min_cells: int,
                       bio_only: bool = False) -> tuple[pd.DataFrame, dict]:
    """Label x batch crosstab and how many labels BRAS / kBET can use (moot when ``bio_only``)."""
    table = pd.crosstab(obs[label_key], obs[batch_key])
    n_batches = (table > 0).sum(axis=1)
    usable = (n_batches >= 2) & (table.sum(axis=1) >= min_cells)
    summary = {"n_labels": int(len(table)), "n_labels_usable": int(usable.sum()),
               "usable_labels": sorted(map(str, table.index[usable])),
               "batch_counts": {str(k): int(v) for k, v in obs[batch_key].value_counts().items()}}
    print(f"  {summary['n_labels']} labels; {summary['n_labels_usable']} present in >= 2 batches with "
          f">= {min_cells} cells (usable by BRAS / kBET)")
    if summary["n_labels_usable"] < 2 and not bio_only:
        print("  [WARNING] fewer than 2 usable labels: BRAS and kBET measure almost nothing; rank on iLISI")
    return table, summary


def run_benchmark(adata, args, row_keys: list[str], pre_key: str | None):
    try:
        from scib_metrics.benchmark import BatchCorrection, Benchmarker, BioConservation
    except ImportError:
        sys.exit("Error: scib_metrics is not installed here; it lives in the bulkFM conda env "
                 "(scib_benchmark.sh activates it). --dry-run works without it.")
    bio, batch = metric_flags(args)
    bm = Benchmarker(
        adata, batch_key=args.batch_key, label_key=args.label_key, embedding_obsm_keys=row_keys,
        bio_conservation_metrics=BioConservation(**bio),
        batch_correction_metrics=None if batch is None else BatchCorrection(**batch),
        # Benchmarker computes a PCA of X when no reference is given; these files hold no
        # X, so without --pre-integrated the first row stands in (PCR is off then, and
        # always with --bio-only).
        pre_integrated_embedding_obsm_key=pre_key or row_keys[0],
        n_jobs=args.n_jobs,
    )
    bm.benchmark()
    return bm


def main(argv: list[str] | None = None) -> Path:
    import anndata as ad

    args = parse_with_config(build_parser(), "scib", argv)
    try:
        labels = load_row_labels(args.row_labels)
    except ValueError as exc:
        sys.exit(f"Error: {exc}")
    layout = ExperimentLayout.from_root(args.root)
    if args.plot_only:
        if not args.name:
            sys.exit("Error: give --name")
        return plot_only(layout, args, labels)
    if not (args.models and args.name):
        sys.exit("Error: give --models and --name")
    xla_flags = None if (args.dry_run or args.plot_only) else configure_xla(args.xla_autotune)
    if args.bio_only and args.shared_labels:
        sys.exit("Error: --shared-labels concerns batches; drop it with --bio-only")
    if args.match_labels and args.bio_only:
        sys.exit("Error: --match-labels balances modalities; drop it with --bio-only")
    if args.match_labels and any(not s.strip().lower().endswith(("=all", "=none", "="))
                                 for s in args.per_modality or []):
        sys.exit("Error: --match-labels sets the rows per modality itself; drop --per-modality")
    if args.match_cap is not None and not args.match_labels:
        sys.exit("Error: --match-cap needs --match-labels")
    if args.bio_only and args.kbet:
        sys.exit("Error: --kbet is a batch-correction metric; drop it with --bio-only")
    if args.bio_only and args.pre_integrated:
        sys.exit(f"Error: --pre-integrated only serves PCR (batch correction); drop it with --bio-only, "
                 f"or list '{args.pre_integrated}' under --models to show it as a baseline row")
    metric_flags(args)  # refuses a group left empty by --skip-metrics before anything loads
    rows = [validate_model_name(m) for m in dict.fromkeys(args.models)]
    if args.pre_integrated in rows:
        print(f"  '{args.pre_integrated}' is the pre-integrated reference and also a row (unintegrated baseline)")
    if not rows:
        sys.exit("Error: no model left to benchmark")
    models = list(dict.fromkeys(rows + ([args.pre_integrated] if args.pre_integrated else [])))
    shown = [display_name(r, labels) for r in rows]
    if len(set(shown)) < len(shown):
        sys.exit(f"Error: --row-labels must give the rows unique names, got {shown}")
    modalities = [canonical_modality(m) for m in args.modalities]

    print(f"scIB '{args.name}': {rows} on {modalities} ({args.part})"
          + (f", reference {args.pre_integrated}" if args.pre_integrated else ""))

    # --no-recompute: a model that is already a row of this run's scib.csv keeps its metrics;
    # only the others go through the Benchmarker. The aggregates, the min-max table and the
    # figures are rebuilt over all rows (scib_plot.merge_results).
    out_dir = layout.scib_dir(args.name)
    stored, todo = None, rows
    if not args.recompute and not args.dry_run and (out_dir / "scib.csv").exists():
        from evaluate.integration.scib_plot import check_aggregates, read_results

        stored = read_results(out_dir / "scib.csv")
        try:
            check_aggregates(stored)
        except ValueError as exc:
            sys.exit(f"Error: {exc}; rerun with --recompute")
        stored, missing = align_stored_metrics(stored, args)
        changed = selection_changes(out_dir / "meta.json", args, modalities)
        changed += [f"{m}: computed now, not stored" for m in missing]
        if changed:
            # Other rows (e.g. matching switched on): stored metrics are not comparable.
            print(f"[compute] every row: the stored scib.csv used another row selection or metric set ({changed}); "
                  f"recomputing all models instead of merging")
            stored = None
    if stored is not None:
        present = set(stored.index) - {"Metric Type"}
        todo = [r for r in rows if r not in present]
        for r in rows:
            print(f"[skip] {r}: scIB metrics present in {out_dir / 'scib.csv'} (recompute false)"
                  if r in present else f"[compute] {r}: not in {out_dir / 'scib.csv'}")
        if not todo:
            write_merged(out_dir, args, labels, stored, None, rows, models)
            return out_dir
    obs, embs, hashes = load_models(layout, models, modalities, args.part, args.variant)
    for key in (args.batch_key, args.label_key):
        if key not in obs.columns:
            sys.exit(f"Error: obs has no '{key}' column (columns: {list(obs.columns)[:15]})")
    mask, dropped_labels = select_rows(obs, args, modalities, return_dropped=True)
    obs = obs[mask].copy()
    obs[args.label_key] = obs[args.label_key].astype(object).where(obs[args.label_key].notna(), UNKNOWN_LABEL).astype(str)
    obs[args.batch_key] = obs[args.batch_key].astype(str)
    print(f"  {len(obs)} rows: " + ", ".join(f"{k}={v}" for k, v in obs[args.batch_key].value_counts().items()))
    if obs[args.batch_key].nunique() < 2 and not args.bio_only:
        sys.exit(f"Error: only one '{args.batch_key}' value left: nothing to integrate; "
                 f"pass --bio-only to score bio conservation on it")
    distinct = {tuple(sorted(set(h.values()) - {None})) for h in hashes.values()}
    if len(distinct) > 1:
        print("  [note] the models used different gene panels (expected across models)")

    out_dir.mkdir(parents=True, exist_ok=True)
    old_meta = (json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
                if stored is not None and (out_dir / "meta.json").exists() else {})
    if stored is not None and old_meta.get("n_rows") not in (None, int(len(obs))):
        print(f"  [WARNING] the stored rows were scored on {old_meta['n_rows']} rows, the new ones on "
              f"{len(obs)} (a model embedded other rows?): the merged table mixes two row sets; "
              "rerun with --recompute to score every model on the same rows")
    table, summary = label_batch_report(obs, args.batch_key, args.label_key, args.min_label_cells,
                                        args.bio_only)
    table.to_csv(out_dir / "label_batch.csv")
    meta = {
        "name": args.name, "models": rows, "pre_integrated": args.pre_integrated, "part": args.part,
        "variant": args.variant,
        "modalities": modalities, "batch_key": args.batch_key, "label_key": args.label_key,
        "filters": parse_filter_specs(args.filter), "per_modality": args.per_modality, "seed": args.seed,
        "shared_labels": args.shared_labels, "dropped_labels": dropped_labels,
        "match_labels": args.match_labels, "match_cap": args.match_cap,
        "matched_per_label": getattr(args, "_matched_per_label", None),
        "n_rows": int(len(obs)), "kbet": args.kbet, "leiden": args.leiden, "bio_only": args.bio_only,
        "skip_metrics": sorted(set(args.skip_metrics or [])),
        "panel_hashes": hashes, "xla_flags": xla_flags,
        "computed": todo, "reused": [r for r in rows if r not in todo],
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), **summary,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(
        {"analysis": "scib", "models": models, "rows": rows, "pre_integrated": args.pre_integrated,
         "row_labels": labels, "bio_only": args.bio_only},
        indent=2), encoding="utf-8")
    if args.dry_run:
        print(f"  dry run: pre-flight report written to {out_dir}")
        return out_dir

    adata = ad.AnnData(obs=obs[[args.batch_key, args.label_key]].copy())
    keep = mask.nonzero()[0]
    for m in models:
        adata.obsm[m] = embs[m][keep]
    bm = run_benchmark(adata, args, todo, args.pre_integrated)
    if stored is not None:
        write_merged(out_dir, args, labels, stored, bm.get_results(min_max_scale=False, clean_names=True),
                     rows, models)
        return out_dir
    bm.get_results(min_max_scale=False, clean_names=True).to_csv(out_dir / "scib.csv")
    bm.get_results(min_max_scale=True, clean_names=True).to_csv(out_dir / "scib_minmax.csv")
    update_manifest(out_dir, figures=draw_figures(out_dir, args, labels))
    print(bm.get_results(min_max_scale=False, clean_names=True))
    print(f"wrote {out_dir}")
    return out_dir


def write_merged(out_dir: Path, args, labels: dict[str, str], stored, new, rows: list[str],
                 models: list[str]) -> None:
    """scib.csv / scib_minmax.csv over ``rows`` from stored and new metrics, then the figures."""
    from evaluate.integration.scib_plot import merge_results

    try:
        raw, scaled = merge_results(stored, new, rows)
    except ValueError as exc:
        sys.exit(f"Error: {exc}")
    raw.to_csv(out_dir / "scib.csv")
    scaled.to_csv(out_dir / "scib_minmax.csv")
    meta_path = out_dir / "meta.json"
    if new is None and meta_path.exists():  # nothing computed: keep the meta, update the rows
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta.update(models=rows, computed=[], reused=rows,
                    updated=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    update_manifest(out_dir, models=models, rows=rows, row_labels=labels,
                    figures=draw_figures(out_dir, args, labels))
    print(raw)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
