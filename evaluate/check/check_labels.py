"""Self-check for the readable model names of the evaluate figures (``evaluate/_cli.py``:
``load_row_labels``, ``display_name``, ``row_labels_or_exit``) and the shared label file.

Offline, needs only pyyaml.

    python -m evaluate.check.check_labels
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluate._cli import (  # noqa: E402
    add_row_labels_arg, display_name, load_row_labels, parse_with_config, row_labels_or_exit,
)

FAILURES: list[str] = []
LABEL_FILE = "evaluate/configs/model_labels.yaml"


def check(name: str, ok: bool) -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    if not ok:
        FAILURES.append(name)


def raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def main() -> int:
    labels = {"m1": "Model one", "m2": "Model two", "m2@mvc": "Two, CLS only", "scfoundation": "scFoundation"}

    print("\n-- display_name --")
    check("exact key", display_name("m1", labels) == "Model one")
    check("model@mvc -> '<label> (MVC)'", display_name("m1@mvc", labels) == "Model one (MVC)")
    check("an own key for model@mvc wins", display_name("m2@mvc", labels) == "Two, CLS only")
    check("a run tag is kept as written", display_name("m1@cv43", labels) == "Model one (cv43)")
    check("GeneICL reference with a label", display_name("ref:scfoundation", labels) == "scFoundation (GeneICL)")
    check("GeneICL reference without one", display_name("ref:en", labels) == "en (GeneICL)")
    check("unlabelled model keeps its name", display_name("other", labels) == "other")
    check("baseline rows untouched", display_name("baseline: gene mean", labels) == "baseline: gene mean")
    check("no map at all", display_name("m1@mvc", None) == "m1 (MVC)")

    print("\n-- load_row_labels --")
    check("None -> empty", load_row_labels(None) == {})
    check("CLI items", load_row_labels(["a=A b", "c=x=y"]) == {"a": "A b", "c": "x=y"})
    check("YAML mapping", load_row_labels({"a": "A", "n": 1}) == {"a": "A", "n": "1"})
    check("bad item refused", raises(lambda: load_row_labels(["nolabel"]), ValueError))
    shared = load_row_labels(LABEL_FILE)
    check("the shared file, relative to the project root", shared.get("align_ctrl") == "align: control")
    check("one label may name several models (pca, pca_leiden_s1)",
          shared.get("pca") == shared.get("pca_leiden_s1") == "PCA")
    check("as a one-item CLI list", load_row_labels([LABEL_FILE]) == shared)
    check("missing file refused", raises(lambda: load_row_labels("nope/labels.yaml"), ValueError))
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "list.yaml"
        bad.write_text("- a\n- b\n", encoding="utf-8")
        check("a file without a mapping refused", raises(lambda: load_row_labels(str(bad)), ValueError))

        print("\n-- parsing --")
        cfg = Path(tmp) / "cfg.yaml"
        cfg.write_text(f"row_labels: {LABEL_FILE}\nmodels: [pca, align_ctrl]\n", encoding="utf-8")
        def parse(argv):
            parser = argparse.ArgumentParser()
            parser.add_argument("--models", nargs="*", default=[])
            add_row_labels_arg(parser)
            return parse_with_config(parser, "x", argv)

        args = parse(["--config", str(cfg)])
        check("a file path in a --config", row_labels_or_exit(args, args.models) == shared)
        args = parse(["--row-labels", "a=A", "b=B"])
        check("CLI pairs", row_labels_or_exit(args) == {"a": "A", "b": "B"})
        args = parse(["--row-labels", "a=Same", "b=Same"])
        check("rows drawn together must differ",
              raises(lambda: row_labels_or_exit(args, ["a", "b"]), SystemExit))
        check("...but a shared name is fine when only one is drawn", row_labels_or_exit(args, ["a"]) == {
            "a": "Same", "b": "Same"})
        check("pca and pca_leiden_s1 together are refused",
              raises(lambda: row_labels_or_exit(argparse.Namespace(row_labels=LABEL_FILE),
                                                ["pca", "pca_leiden_s1"]), SystemExit))

    print(f"\n{'All checks passed.' if not FAILURES else f'{len(FAILURES)} FAILED: {FAILURES}'}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
