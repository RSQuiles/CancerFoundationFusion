"""CLI plumbing shared by the evaluate scripts: YAML defaults and key=value lists."""

from __future__ import annotations

import argparse
from pathlib import Path


# Script-specific blocks of a --config YAML; every other top-level key is shared.
SECTIONS = ("umap", "pca", "alignment", "mask_plan", "reconstruction", "compare", "reconstruction_plot",
            "scib", "integration", "geneicl_embed", "geneicl_probe", "geneicl_compare", "geneicl_plot",
            "geneicl_transfer", "embed_splits")


def parse_with_config(
    parser: argparse.ArgumentParser,
    section: str,
    argv: list[str] | None = None,
) -> argparse.Namespace:
    """Parse ``argv``; a ``--config`` YAML supplies defaults, the command line wins.

    Top-level keys apply to every script reading the file; a block named after a
    section (``umap:``, ``pca:``, ``alignment:``, ``mask_plan:``, ``reconstruction:``, ``compare:``,
    ``reconstruction_plot:``,
    ``scib:``, ``integration:``, ``geneicl_embed:``, ``geneicl_probe:``, ``geneicl_compare:``, ``geneicl_plot:``,
    ``embed_splits:``) applies
    only to that script and overrides the top level.
    Keys are the long option names with ``-`` or ``_`` (``stratify_by`` or
    ``stratify-by``). An unknown key is an error rather than silently ignored.
    """
    parser.add_argument("--config", type=Path, default=None,
                        help="YAML file of defaults (keys = option names); CLI flags override it")
    first, _ = parser.parse_known_args(argv)
    if first.config is not None:
        import yaml

        raw = yaml.safe_load(first.config.read_text(encoding="utf-8")) or {}
        merged = {k: v for k, v in raw.items() if k not in SECTIONS}
        merged.update(raw.get(section) or {})
        known = {a.dest for a in parser._actions}
        defaults = {str(k).replace("-", "_"): v for k, v in merged.items()}
        unknown = sorted(set(defaults) - known)
        if unknown:
            parser.error(f"{first.config}: unknown key(s) {unknown} for the '{section}' script")
        parser.set_defaults(**defaults)
    return parser.parse_args(argv)


def parse_quotas(specs: list[str] | None, modalities: list[str]) -> dict[str, int | None]:
    """``["sc=5000", "bulk=all"]`` -> ``{"sc": 5000, "bulk": None}``; unspecified = all."""
    from experiments.layout import canonical_modality

    quotas: dict[str, int | None] = {m: None for m in modalities}
    for spec in specs or []:
        if "=" not in spec:
            raise ValueError(f"--per-modality {spec!r} must look like MODALITY=N or MODALITY=all")
        mod, value = spec.split("=", 1)
        label = canonical_modality(mod)
        quotas[label] = None if value.strip().lower() in {"all", "none", ""} else int(value.replace("_", ""))
    return quotas


def parse_mapping(value, option: str = "--labels") -> dict[str, str]:
    """A ``KEY=VALUE`` mapping from a YAML dict or a CLI list (``["a=A", "b=B"]``).

    ``None`` gives ``{}``. On the CLI the value may itself contain ``=``; only the
    first one splits.
    """
    if value is None:
        return {}
    if isinstance(value, dict):
        return {str(k): str(v) for k, v in value.items()}
    out: dict[str, str] = {}
    for spec in value:
        if not isinstance(spec, str) or "=" not in spec:
            raise ValueError(f"{option} {spec!r} must look like KEY=VALUE")
        key, val = spec.split("=", 1)
        out[key.strip()] = val.strip()
    return out


# ---- readable model names (--row-labels) ----------------------------------------------
# Figures draw model names through display_name(); data files (CSV, parquet) keep the model
# names, and manifests record the map under "row_labels" (renamed key by key by rename_model).

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_PREFIX = "ref:"      # GeneICL reference rows (evaluate.geneicl.compare)


def add_row_labels_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--row-labels", nargs="*", default=None, metavar="MODEL=LABEL",
        help="Readable model names in titles, legends and tables: MODEL=LABEL ..., a mapping in "
             "--config, or a YAML file holding one (e.g. evaluate/configs/model_labels.yaml). "
             "model@mvc gets '<label> (MVC)' unless it has its own key; data files keep model names")


def _labels_file(value) -> Path | None:
    """The YAML file ``value`` names (a string, or a one-item list), else None."""
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if isinstance(value, (str, Path)) and str(value).lower().endswith((".yaml", ".yml")) and "=" not in str(value):
        path = Path(value)
        if not path.is_absolute() and not path.exists():
            path = PROJECT_ROOT / path
        return path
    return None


def load_row_labels(value, option: str = "--row-labels") -> dict[str, str]:
    """``{model: label}`` from ``MODEL=LABEL`` items, a mapping, or a YAML file of one.

    One label may name several models (``pca`` and ``pca_leiden_s1`` are both PCA); only rows
    drawn together must differ, which ``row_labels_or_exit`` checks on the plotted rows.
    """
    path = _labels_file(value)
    if path is not None:
        import yaml

        if not path.exists():
            raise ValueError(f"{option}: no such file {path}")
        value = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(value, dict):
            raise ValueError(f"{option}: {path} must hold a MODEL: LABEL mapping")
    return parse_mapping(value, option)


def display_name(row: str, labels: dict[str, str] | None) -> str:
    """The text drawn for a row: its own label; ``model@head`` -> ``<label> (HEAD)`` (``mvc`` in
    capitals, a run tag as is); ``ref:<tag>`` -> ``<label or tag> (GeneICL)``; else ``row``."""
    labels = labels or {}
    if row in labels:
        return labels[row]
    if row.startswith(REFERENCE_PREFIX):
        tag = row[len(REFERENCE_PREFIX):]
        return f"{labels.get(tag, tag)} (GeneICL)"
    if "@" in row:
        model, head = row.split("@", 1)
        return f"{labels.get(model, model)} ({head.upper() if head == 'mvc' else head})"
    return row


def row_labels_or_exit(args, rows=None) -> dict[str, str]:
    """``load_row_labels(args.row_labels)``, exiting with the message on a bad value."""
    import sys

    try:
        labels = load_row_labels(getattr(args, "row_labels", None))
    except ValueError as exc:
        sys.exit(f"Error: {exc}")
    if rows is not None and labels:
        shown = [display_name(r, labels) for r in rows]
        dup = sorted({s for s in shown if shown.count(s) > 1})
        if dup:
            sys.exit(f"Error: --row-labels give several rows the name(s) {dup}")
    return labels


def format_title(template: str | None, default: str, **fields) -> str:
    """``template`` filled from ``fields``, or ``default`` when no template is given.

    A plain string without ``{...}`` is used as it is. A field that is not in
    ``fields`` is an error naming the ones that are.
    """
    if not template:
        return default
    from string import Formatter

    used = {name for _, name, _, _ in Formatter().parse(template) if name}
    unknown = sorted(used - set(fields))
    if unknown:
        raise ValueError(f"--title uses unknown field(s) {unknown}; available: {sorted(fields)}")
    return template.format(**fields)
