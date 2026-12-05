"""Self-check for ``evaluate/geneicl`` against a fake GeneICL checkout (no torch, no GeneICL env).

The fake checkout has two datasets, three tasks and a stub ``benchmark.py`` that,
like the real one, accepts only models in its ``EMB_MODELS`` set and writes
``<out>_<task_type>.csv`` plus the regression OOF companion. Covers checkout
discovery, gene mapping, ``embed_suite`` (format, resume, refusals), ``run_probe``
(override quoting, the shim, dataset subsets, ``run.json``), ``compare`` (task
intersection, pooled out-of-fold R2, references, manifest) and ``plot_benchmark``
(model discovery, named comparison directories, plot selection, figures, manifest).

    python -m evaluate.check.check_geneicl
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from embed.embed_any import EMBEDDERS, Embedder, register  # noqa: E402
from evaluate.geneicl import compare, embed_suite, plot_benchmark, run_probe  # noqa: E402
from evaluate.geneicl import suite as S  # noqa: E402
from experiments.check._harness import check, finish, raises  # noqa: E402
from experiments.layout import ExperimentLayout  # noqa: E402

GENES = ["A1BG", "TP53", "EGFR", "MYC", "KRAS", "GAPDH"]
MAPPING = {"A1BG": "ENSG01", "TP53": "ENSG02", "EGFR": "ENSG03", "MYC": "ENSG04", "KRAS": "ENSG02"}  # KRAS dup
DATASETS = {"DSA": 30, "DSB": 24}

STUB_BENCHMARK = '''
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

EMB_MODELS = {"scfoundation"}
CLASSICAL = {"en"}

def main():
    cfg = dict(a.split("=", 1) for a in sys.argv[1:])
    cfg = {k: v.strip("'") for k, v in cfg.items()}
    assert cfg["model"] in EMB_MODELS, cfg["model"]
    data, emb, out = Path(cfg["data_dir"]), Path(cfg["emb_dir"]), Path(cfg["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, oof = {"classification": [], "regression": []}, []
    for t in json.load(open(data / "index.json"))["tasks"]:
        if t["task_type"] not in ("classification", "regression"):
            continue
        z = np.load(data / t["file"], allow_pickle=True)
        e = np.load(emb / (t["dataset"] + ".npz"), allow_pickle=True)
        pos = {str(s): i for i, s in enumerate(e["obs_names"].tolist())}
        X = e["emb"][[pos[str(s)] for s in z["sample_ids"].tolist()]]
        for fold in range(2):
            m = {"model": cfg["model"], "dataset": t["dataset"], "task_id": t["task_id"],
                 "task_type": t["task_type"], "fold": fold, "n_train": len(X) // 2, "n_test": len(X) // 2,
                 "tuned": cfg["model"] in CLASSICAL}
            if t["task_type"] == "classification":
                m.update(auroc=0.5 + 0.1 * fold, auprc=0.5, balanced_accuracy=0.5, mcc=0.0, f1_macro=0.5)
            else:
                m.update(spearman=0.2 + 0.2 * fold, pearson=0.3, r2=0.1)
                y = np.asarray(z["y"], float)
                oof += [{"model": cfg["model"], "task_id": t["task_id"], "fold": fold,
                         "y_true": a, "pred": a + 1.0} for a in y[fold::2]]
            rows[t["task_type"]].append(m)
    for tt, r in rows.items():
        if r:
            pd.DataFrame(r).to_csv(f"{out}_{tt}.csv", index=False)
    if oof:
        pd.DataFrame(oof).to_csv(f"{out}_regression.oof.csv", index=False)
'''


@register("_geneicl_fake")
class FakeEmbedder(Embedder):
    """First three input genes as the embedding."""

    def embed(self, adata) -> np.ndarray:
        self.genes = list(adata.var_names[:3])
        return np.asarray(adata.X[:, :3], dtype=np.float32)


def _write_geneicl(repo: Path) -> Path:
    rng = np.random.default_rng(0)
    bench = repo / "eval" / "benchmark"
    bench.mkdir(parents=True)
    (bench / "benchmark.py").write_text(STUB_BENCHMARK, encoding="utf-8")
    suite = repo / "eval" / "data" / "benchmark"
    (suite / "datasets").mkdir(parents=True)
    (suite / "tasks").mkdir()
    (suite / "reference_genes.txt").write_text("\n".join(GENES) + "\n", encoding="utf-8")
    tasks = []
    for ds, n in DATASETS.items():
        obs = np.array([f"{ds}_s{i}" for i in range(n)], dtype=object)
        X = np.log1p(rng.poisson(20, size=(n, len(GENES)))).astype(np.float32)
        np.savez(suite / "datasets" / f"{ds}.npz", X=X, obs_names=obs)
        specs = [("cls", "classification", rng.choice(["a", "b"], n))]
        if ds == "DSA":
            specs.append(("reg", "regression", rng.normal(size=n)))
        for label, tt, y in specs:
            tid, file = f"{ds}::{label}", f"tasks/{ds}__{label}.npz"   # GeneICL names files <task_id>.npz;
            np.savez(suite / file, sample_ids=obs[::-1], y=y, task_type=tt, dataset=ds)  # ':' is invalid on Windows
            tasks.append({"task_id": tid, "dataset": ds, "task_type": tt, "n": n, "file": file})
    tasks.append({"task_id": "DSB::os", "dataset": "DSB", "task_type": "survival", "n": 24,
                  "file": "tasks/DSB__os.npz"})
    (suite / "index.json").write_text(json.dumps({"n_genes": len(GENES), "datasets": DATASETS, "tasks": tasks}),
                                      encoding="utf-8")
    return suite


def check_suite(tmp: Path, repo: Path, suite: Path) -> None:
    print("\n-- GeneICL checkout --")
    check("explicit path resolved", S.resolve_geneicl(repo) == repo)
    check("missing checkout refused", raises(lambda: S.resolve_geneicl(tmp / "nope"), FileNotFoundError))
    (tmp / "empty").mkdir()
    check("checkout without benchmark.py refused (restore hint)",
          raises(lambda: S.resolve_geneicl(tmp / "empty"), FileNotFoundError))
    check("suite dir", S.suite_dir(repo, "benchmark") == suite)
    check("unknown suite refused", raises(lambda: S.suite_dir(repo, "train"), ValueError))
    check("datasets of scored tasks, sorted", S.list_datasets(suite) == ["DSA", "DSB"])
    check("survival task not scored", all(t["task_type"] != "survival" for t in S.scored_tasks(S.load_index(suite))))
    check("unknown dataset refused", raises(lambda: S.list_datasets(suite, ["GTEx"]), ValueError))
    X, obs = S.load_dataset(suite, "DSB")
    check("dataset loads as float32 with its obs names", X.dtype == np.float32 and X.shape == (24, 6)
          and obs[0] == "DSB_s0")

    print("\n-- gene mapping --")
    cols, names, space = S.map_genes(GENES, "symbol")
    check("symbols kept as they are", space == "symbol" and names == GENES and len(cols) == 6)
    cols, names, space = S.map_genes(GENES, "ensembl", mapping=MAPPING)
    check("ensembl: unmapped and duplicate targets dropped",
          names == ["ENSG01", "ENSG02", "ENSG03", "ENSG04"] and cols.tolist() == [0, 1, 2, 3])
    _, _, space = S.map_genes(GENES, "auto", vocab={"ENSG01": 0, "ENSG02": 1, "TP53": 2}, mapping=MAPPING)
    check("auto picks Ensembl when it overlaps the vocabulary more", space == "ensembl")
    _, _, space = S.map_genes(GENES, "auto", vocab={"TP53": 0, "MYC": 1, "ENSG01": 2}, mapping=MAPPING)
    check("auto picks symbols when they overlap more", space == "symbol")
    check("auto without a vocabulary refused", raises(lambda: S.map_genes(GENES, "auto"), ValueError))
    check("the shipped symbol map is readable", "TP53" in json.loads(S.SYMBOL_TO_ENSEMBL.read_text(encoding="utf-8")))


def check_embed(tmp: Path, repo: Path, suite: Path, layout: ExperimentLayout) -> None:
    print("\n-- embed_suite --")
    out = tmp / "emb_direct"
    calls = []

    def embed_fn(adata):
        calls.append(adata.n_obs)
        return adata.X[:, :2] * 2, list(adata.var_names[:2])

    cols, names, _ = S.map_genes(GENES, "ensembl", mapping=MAPPING)
    identity = {"method": "cancerfoundation", "checkpoint": "a.ckpt", "suite": "benchmark"}
    card = embed_suite.embed_suite(suite, ["DSA", "DSB"], out, embed_fn, cols, names, identity)
    z = np.load(out / "DSA.npz", allow_pickle=True)
    X, obs = S.load_dataset(suite, "DSA")
    check("npz holds emb (float32) and obs_names", set(z.files) == {"emb", "obs_names"} and z["emb"].dtype == np.float32)
    check("rows keep the dataset's order and values", z["obs_names"].tolist() == obs
          and np.allclose(z["emb"], X[:, :2] * 2))
    check("card per file with panel hash", set(card["files"]) == {"DSA.npz", "DSB.npz"}
          and card["files"]["DSA.npz"]["panel_hash"] and card["files"]["DSB.npz"]["dim"] == 2)
    check("panel saved", (out / f"panel_{card['files']['DSA.npz']['panel_hash']}.txt").exists())
    check("panel genes are the mapped names", (out / f"panel_{card['files']['DSA.npz']['panel_hash']}.txt")
          .read_text(encoding="utf-8").split() == ["ENSG01", "ENSG02"])
    embed_suite.embed_suite(suite, ["DSA", "DSB"], out, embed_fn, cols, names, identity)
    check("existing files skipped on rerun", calls == [30, 24])
    other = {**identity, "checkpoint": "b.ckpt"}
    check("another checkpoint refused without --overwrite",
          raises(lambda: embed_suite.embed_suite(suite, ["DSA"], out, embed_fn, cols, names, other), SystemExit))
    embed_suite.embed_suite(suite, ["DSA"], out, embed_fn, cols, names, other, overwrite=True)
    check("--overwrite re-embeds and replaces the card", calls == [30, 24, 30]
          and json.loads((out / "embed.json").read_text(encoding="utf-8"))["checkpoint"] == "b.ckpt")

    def nan_fn(adata):
        emb = np.ones((adata.n_obs, 2), np.float32)
        emb[3] = np.nan
        return emb, None

    bad = tmp / "emb_nan"
    check("non-finite rows refused", raises(
        lambda: embed_suite.embed_suite(suite, ["DSA"], bad, nan_fn, cols, names, identity), ValueError))
    check("nothing written for a refused dataset", not (bad / "DSA.npz").exists())

    card = embed_suite.main(["--root", str(tmp / "root"), "--geneicl-repo", str(repo),
                             "--embedder", "_geneicl_fake", "--name", "fake"])
    path = layout.geneicl_embedding_dir("fake", "benchmark")
    check("--embedder writes under embeddings/<name>/geneicl_<suite>/",
          (path / "DSA.npz").exists() and (path / "DSB.npz").exists())
    check("embedder card records method, suite and symbols",
          card["method"] == "_geneicl_fake" and card["suite"] == "benchmark" and card["gene_ids"] == "symbol"
          and card["normalize"] is None)
    check("--model with --name refused", raises(lambda: embed_suite.main(
        ["--root", str(tmp / "root"), "--geneicl-repo", str(repo), "--model", "m", "--name", "x"]), SystemExit))


def check_probe(tmp: Path, repo: Path, layout: ExperimentLayout) -> None:
    print("\n-- run_probe --")
    check("safe values bare", run_probe.hydra_value(Path("/a/b_c.d")) == "/a/b_c.d")
    check("unsafe values quoted", run_probe.hydra_value("C:/x y") == "'C:/x y'")
    check("values with a quote refused", raises(lambda: run_probe.hydra_value("a'b"), ValueError))
    check("probe key from the card", run_probe.default_probe_key({"method": "cancerfoundation"}) == "cancerfoundation"
          and run_probe.default_probe_key({"method": "pca"}) == "cf_pca")

    base = ["--root", str(tmp / "root"), "--geneicl-repo", str(repo), "--geneicl-python", sys.executable]
    dry = run_probe.main(base + ["--model", "fake", "--dry-run", "--resume"])
    cmd = dry["command"]
    check("command runs the shim with key and overrides",
          cmd[1].endswith("_probe_shim.py") and cmd[3] == "cf__geneicl_fake" and "overwrite=false" in cmd
          and "hydra.output_subdir=null" in cmd)
    check("missing embeddings refused", raises(lambda: run_probe.main(base + ["--model", "nobody"]), SystemExit))

    run = run_probe.main(base + ["--model", "fake"])
    task_dir = layout.task_dir("geneicl_benchmark", "fake")
    cls = pd.read_csv(task_dir / "probe_classification.csv")
    check("shim registered the key: CSVs written under results/tasks/geneicl_benchmark/<model>/",
          (task_dir / "probe_regression.csv").exists() and set(cls["model"]) == {"cf__geneicl_fake"})
    check("every scored task of both datasets", set(cls["task_id"]) == {"DSA::cls", "DSB::cls"})
    check("run.json records key, suite and panels", run["probe_key"] == "cf__geneicl_fake"
          and json.loads((task_dir / "run.json").read_text(encoding="utf-8"))["panel_hashes"].keys()
          == {"DSA.npz", "DSB.npz"})

    check("default probe recorded, shim not told to tune", run["probe"] == "default" and not cls["tuned"].any())
    check("tuned env only for the tuned probe", run_probe.probe_env("tuned").get(run_probe.TUNED_ENV_VAR) == "1"
          and run_probe.TUNED_ENV_VAR not in run_probe.probe_env("default"))
    dry_tuned = run_probe.main(base + ["--model", "fake", "--probe", "tuned", "--dry-run"])
    check("tuned probe writes to the run tag 'tuned'",
          Path(dry_tuned["out_dir"]) == task_dir / run_probe.TUNED_TAG and dry_tuned["probe"] == "tuned")
    tuned = run_probe.main(base + ["--model", "fake", "--probe", "tuned"])
    tuned_cls = pd.read_csv(task_dir / run_probe.TUNED_TAG / "probe_classification.csv")
    check("shim put the key in CLASSICAL (tuned path) for --probe tuned",
          tuned_cls["tuned"].all() and tuned["probe"] == "tuned" and tuned["run_tag"] == "tuned")
    check("the untagged results are left alone", not pd.read_csv(task_dir / "probe_classification.csv")["tuned"].any())
    check("tuned row readable as model@tuned", compare.has_probe(layout, "benchmark", "fake@tuned")
          and not compare.has_probe(layout, "benchmark", "fake@nothing"))

    run_probe.main(base + ["--model", "fake", "--datasets", "DSB", "--probe-key", "subset_key"])
    cls = pd.read_csv(task_dir / "probe_classification.csv")
    subset = task_dir / run_probe.SUBSET_DIR
    check("--datasets scores only those tasks", set(cls["task_id"]) == {"DSB::cls"})
    check("subset suite holds only that dataset's task files",
          sorted(p.name for p in (subset / "tasks").iterdir()) == ["DSB__cls.npz"])


def check_compare(tmp: Path, repo: Path, suite: Path, layout: ExperimentLayout) -> None:
    print("\n-- compare --")
    base = ["--root", str(tmp / "root"), "--geneicl-repo", str(repo), "--geneicl-python", sys.executable]
    run_probe.main(base + ["--model", "fake"])  # full suite again
    results = repo / "eval" / "benchmark" / "results"
    results.mkdir()
    pd.DataFrame([{"model": "scfoundation", "dataset": "DSA", "task_id": "DSA::cls", "task_type": "classification",
                   "fold": f, "auroc": 0.9, "auprc": 0.9, "balanced_accuracy": 0.8, "mcc": 0.6, "f1_macro": 0.8}
                  for f in range(2)]).to_csv(results / "scfoundation_classification.csv", index=False)
    summary = compare.main(["--root", str(tmp / "root"), "--geneicl-repo", str(repo), "--models", "fake",
                            "--reference", "scfoundation", "missing_tag", "--name", "t"])
    out = layout.task_compare_dir("geneicl_benchmark", "t")
    per_task = pd.read_csv(out / "per_task.csv")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    check("rows: the model and the found reference", summary["row"].tolist() == ["fake", "ref:scfoundation"])
    check("classification on the shared task only", set(per_task.loc[per_task.task_type == "classification",
                                                                      "task_id"]) == {"DSA::cls"})
    check("fold mean of AUROC", np.isclose(summary.loc[0, "cla_auroc"], 0.55))
    check("rank: reference first on AUROC", summary.loc[1, "cla_rank_auroc"] == 1.0
          and summary.loc[0, "cla_rank_auroc"] == 2.0)
    check("regression left out when a row has none", summary.loc[0, "n_regression_tasks"] == 0)
    check("manifest lists the model and, apart, the references",
          manifest["models"] == ["fake"] and manifest["references"] == ["scfoundation"])

    summary = compare.main(["--root", str(tmp / "root"), "--models", "fake"])
    with np.load(suite / "tasks" / "DSA__reg.npz", allow_pickle=True) as z:
        y = np.asarray(z["y"], float)
    expected = 1.0 - len(y) / float(((y - y.mean()) ** 2).sum())   # every prediction is y + 1
    check("pooled out-of-fold R2", np.isclose(summary.loc[0, "reg_r2_pooled_oof"], expected))
    check("fold mean of Spearman", np.isclose(summary.loc[0, "reg_spearman"], 0.3))
    check("unknown model refused", raises(lambda: compare.main(["--root", str(tmp / "root"),
                                                                 "--models", "nobody"]), SystemExit))


def check_shared_tasks() -> None:
    print("\n-- compare: correlation means over the tasks every row has --")

    def reg(model, tasks):
        rows, oof = [], []
        for task, (rho, const) in tasks.items():
            for fold in range(2):
                rows.append({"model": model, "dataset": task.split("::")[0], "task_id": task,
                             "task_type": "regression", "fold": fold, "n_train": 5, "n_test": 5,
                             "spearman": np.nan if const else rho, "pearson": np.nan if const else rho,
                             "r2": 0.0 if const else rho ** 2})
                y = np.arange(5, dtype=float) + fold
                oof += [{"model": model, "task_id": task, "fold": fold, "y_true": a,
                         "pred": 2.0 if const else a} for a in y]
        return {"classification": None, "regression": pd.DataFrame(rows), "oof": pd.DataFrame(oof)}

    runs = {"a": reg("a", {"T::easy": (0.6, False), "T::hard": (0.0, True)}),
            "b": reg("b", {"T::easy": (0.4, False), "T::hard": (0.2, False)})}
    table, _ = compare.per_task_table(runs)
    const = table.set_index(["row", "task_id"])["pred_constant"]
    check("pred_constant: NaN Spearman / constant OOF flagged", bool(const["a", "T::hard"])
          and not const["a", "T::easy"] and not const["b", "T::hard"])
    check("constant OOF found without the NaN", compare.constant_tasks(runs["a"]["oof"]) == {"T::hard"})
    summary = compare.summarize(table, ["a", "b"]).set_index("row")
    check("Spearman mean over the shared finite task only (not b's mean over both)",
          np.isclose(summary.loc["a", "reg_spearman"], 0.6) and np.isclose(summary.loc["b", "reg_spearman"], 0.4))
    check("rank over the shared task", summary.loc["a", "reg_rank_spearman"] == 1.0
          and summary.loc["b", "reg_rank_spearman"] == 2.0)
    check("R2 keeps every task (finite for both)", np.isclose(summary.loc["b", "reg_r2"], (0.16 + 0.04) / 2))
    check("counts: corr tasks shared, constant per row", summary.loc["a", "reg_n_corr_tasks"] == 1
          and summary.loc["a", "reg_n_constant"] == 1 and summary.loc["b", "reg_n_constant"] == 0
          and summary.loc["a", "n_regression_tasks"] == 2)
    alone = compare.summarize(table, ["b"]).set_index("row")
    check("a row alone uses all its tasks", np.isclose(alone.loc["b", "reg_spearman"], 0.3))
    folds = plot_benchmark.fold_summary(runs, table, ["a", "b"], ["spearman"]).set_index("row")
    check("CV bars use the same shared tasks", folds.loc["b", "n_tasks"] == 1
          and np.isclose(folds.loc["b", "mean"], 0.4))
    check("plain models of tagged rows", compare.plain_models(["a@tuned", "a", "b@cv43"]) == ["a", "b"])


def check_extra_references(tmp: Path, layout: ExperimentLayout) -> None:
    print("\n-- compare: references from extra directories, seed means --")

    def write(d: Path, tag: str, auroc: dict, preds: dict, folds=(0, 1)) -> None:
        d.mkdir(parents=True, exist_ok=True)
        cls = [{"model": tag, "dataset": "D", "task_id": "D::c", "task_type": "classification",
                "fold": f, "n_train": 8, "n_test": 4, "auroc": auroc[f]} for f in folds]
        reg = [{"model": tag, "dataset": "D", "task_id": "D::r", "task_type": "regression",
                "fold": f, "n_train": 8, "n_test": 4, "spearman": 0.5, "pearson": 0.5, "r2": 0.2}
               for f in folds]
        pd.DataFrame(cls).to_csv(d / f"{tag}_classification.csv", index=False)
        pd.DataFrame(reg).to_csv(d / f"{tag}_regression.csv", index=False)
        oof = [{"model": tag, "task_id": "D::r", "fold": f, "y_true": y, "pred": preds[f][i]}
               for f in folds for i, y in enumerate([0.0, 1.0, 2.0, 3.0])]
        pd.DataFrame(oof).to_csv(d / f"{tag}_regression.oof.csv", index=False)

    main_dir, extra = tmp / "ref_main", tmp / "ref_extra"
    good = {0: [0.0, 1.0, 2.0, 3.0], 1: [0.0, 1.0, 2.0, 3.0]}       # pooled R2 1
    flat = {0: [1.5] * 4, 1: [1.5] * 4}                                # constant, pooled R2 0
    write(main_dir, "dup", {0: 0.9, 1: 0.9}, good)
    write(extra, "dup", {0: 0.1, 1: 0.1}, good)
    write(extra, "s0", {0: 0.6, 1: 0.8}, good)
    write(extra, "s1", {0: 0.8, 1: 1.0}, flat)
    write(extra, "s2", {0: 0.7, 2: 0.7}, {0: good[0], 2: good[1]}, folds=(0, 2))
    runs, used = compare.load_runs(layout, "benchmark", [], ["dup", "s0", "m=s0+s1"],
                                   geneicl_results=main_dir, extra_results=[extra])
    check("reference found only in an extra directory", "ref:s0" in runs)
    check("the main directory wins over an extra one",
          np.isclose(runs["ref:dup"]["classification"]["auroc"].mean(), 0.9))
    check("seed-mean spec kept as given", used == ["dup", "s0", "m=s0+s1"] and "ref:m" in runs)
    m = runs["ref:m"]["classification"].set_index("fold")["auroc"]
    check("per-fold mean over the members", np.isclose(m[0], 0.7) and np.isclose(m[1], 0.9))
    check("merged rows named after the reference", set(runs["ref:m"]["classification"]["model"]) == {"m"})
    check("pooled R2 = mean of the members'", np.isclose(compare.run_pooled_r2(runs["ref:m"])["D::r"], 0.5))
    check("constant only when constant in every member", compare.run_constant_tasks(runs["ref:m"]) == set()
          and compare.run_constant_tasks(runs["ref:s0"]) == set())
    table, _ = compare.per_task_table(runs)
    check("merged row in the per-task table", np.isclose(
        table[(table["row"] == "ref:m") & (table["task_type"] == "classification")]["auroc"].iloc[0], 0.8))
    src = compare.reference_sources(runs)
    check("sources name each tag's directory", src["dup"] == str(main_dir) and src["s1"] == str(extra))
    try:
        compare.load_runs(layout, "benchmark", [], ["bad=s0+s2"], geneicl_results=main_dir,
                          extra_results=[extra])
        check("members with other folds refused", False)
    except SystemExit as exc:
        check("members with other folds refused", "same" in str(exc))
    runs, used = compare.load_runs(layout, "benchmark", [], ["x=s0+missing"], geneicl_results=main_dir,
                                   extra_results=[extra])
    check("a spec with a missing member is skipped", used == [] and not runs)


def check_plot(tmp: Path, layout: ExperimentLayout) -> None:
    print("\n-- plot_benchmark --")
    import shutil

    src = layout.task_dir(run_probe.task_name("benchmark"), "fake")
    dst = layout.task_dir(run_probe.task_name("benchmark"), "fake2")
    shutil.copytree(src, dst)
    csv = dst / f"{run_probe.OUT_STEM}_classification.csv"
    df = pd.read_csv(csv)
    df["auroc"] = 0.95
    df.to_csv(csv, index=False)
    (layout.task_root(run_probe.task_name("benchmark")) / "_scratch").mkdir()
    check("available models: those with probe CSVs",
          compare.available_models(layout, "benchmark") == ["fake", "fake2"])

    root = ["--root", str(tmp / "root"), "--formats", "png"]
    check("a comparison name is required", raises(lambda: plot_benchmark.main(root), SystemExit))
    check("a bad comparison name is refused",
          raises(lambda: plot_benchmark.main(root + ["--name", "../x"]), SystemExit))
    out = plot_benchmark.main(root + ["--name", "main"])
    check("written under tasks/geneicl_<suite>/_plots/<name>/",
          out == layout.results_dir / "geneicl_benchmark" / "_plots" / "main")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    check("manifest lists the models and the name", manifest["models"] == ["fake", "fake2"]
          and manifest["name"] == "main" and "selection" not in manifest)
    drawn = set(manifest["plots"])
    check("summary table and the AUROC heatmap drawn",
          {"summary_table", "heatmap_auroc", "heatmap_spearman"} <= drawn
          and (out / "summary_table.png").exists() and (out / "heatmap_auroc.png").exists())
    check("every plot either drawn or skipped with a reason",
          drawn | set(manifest["skipped"]) == set(plot_benchmark.PLOTS))
    check("plotted numbers saved", (out / "summary.csv").exists() and (out / "per_task.csv").exists())
    check("CV barplot drawn with its numbers", "cv_barplot" in drawn and (out / "cv_barplot.png").exists()
          and (out / "cv_folds.csv").exists())
    folds = pd.read_csv(out / "cv_folds.csv")
    raw = pd.read_csv(dst / f"{run_probe.OUT_STEM}_regression.csv")
    per_fold = raw.groupby("fold")["spearman"].mean()
    got = folds[(folds["row"] == "fake2") & (folds["metric"] == "spearman")].iloc[0]
    check("CV bar = mean of per-fold suite means, error = their sample SD",
          np.isclose(got["mean"], per_fold.mean()) and np.isclose(got["sd"], per_fold.std(ddof=1), equal_nan=True)
          and got["n_folds"] == per_fold.size)
    summary = pd.read_csv(out / "summary.csv").set_index("row")
    check("CV bar height matches the summary table",
          np.isclose(got["mean"], summary.loc["fake2", "reg_spearman"]))
    check("pooled OOF R2 has no CV bar", "r2_pooled_oof" not in set(folds["metric"]))
    cv = plot_benchmark.main(root + ["--name", "cv", "--models", "fake2", "fake", "--plots", "cv_barplot",
                                     "--cv-metrics", "spearman", "auroc"])
    cv_folds = pd.read_csv(cv / "cv_folds.csv")
    cv_manifest = json.loads((cv / "manifest.json").read_text(encoding="utf-8"))
    check("--cv-metrics: only those metrics, in the given order",
          list(dict.fromkeys(cv_folds["metric"])) == ["spearman", "auroc"]
          and cv_manifest["cv_metrics"] == ["spearman", "auroc"])
    check("CV bars follow the --models order", cv_folds["row"].tolist()[:2] == ["fake2", "fake"])
    four = ["auroc", "balanced_accuracy", "pearson", "r2"]
    one_metric = cv_folds[cv_folds["metric"] == "auroc"]
    grid_folds = pd.concat([one_metric.assign(metric=m) for m in four], ignore_index=True)

    def grid(**kw):
        fig = plot_benchmark.plot_cv_barplot(grid_folds, ["fake2", "fake"], "benchmark", **kw)
        shape = {(round(ax.get_position().y0, 3), round(ax.get_position().x0, 3))
                 for ax in fig.axes if ax.get_visible()}
        return len({y for y, _ in shape}), len({x for _, x in shape})

    check("--cv-columns 2: four metrics in a 2x2 grid", grid(n_cols=2) == (2, 2))
    check("without --cv-columns the panels stay in one row", grid() == (1, 4))
    grid_out = plot_benchmark.main(root + ["--name", "cv_grid", "--plots", "cv_barplot",
                                           "--cv-metrics", *four, "--cv-columns", "2"])
    check("--cv-columns recorded in the manifest",
          json.loads((grid_out / "manifest.json").read_text(encoding="utf-8"))["cv_columns"] == 2)
    check("--cv-columns 0 refused", raises(lambda: plot_benchmark.main(
        root + ["--name", "cv_bad", "--plots", "cv_barplot", "--cv-columns", "0"]), SystemExit))
    labelled = plot_benchmark.main(root + ["--name", "labelled", "--plots", "cv_barplot", "summary_table",
                                           "--row-labels", "fake=Fake model", "fake2=Second"])
    lab_manifest = json.loads((labelled / "manifest.json").read_text(encoding="utf-8"))
    check("--row-labels recorded in the manifest, CSVs keep model names",
          lab_manifest["row_labels"] == {"fake": "Fake model", "fake2": "Second"}
          and set(pd.read_csv(labelled / "cv_folds.csv")["row"]) == {"fake", "fake2"}
          and lab_manifest["models"] == ["fake", "fake2"])
    check("labels reach the drawn names", plot_benchmark._label("fake", lab_manifest["row_labels"]) == "Fake model"
          and plot_benchmark._label("ref:en") == "en (GeneICL)")
    check("two rows with one label refused", raises(lambda: plot_benchmark.main(
        root + ["--name", "x", "--row-labels", "fake=Same", "fake2=Same"]), SystemExit))
    check("--cv-metrics: pooled OOF R2 refused", raises(lambda: plot_benchmark.main(
        root + ["--name", "x", "--plots", "cv_barplot", "--cv-metrics", "r2_pooled_oof"]), SystemExit))
    sub = plot_benchmark.main(root + ["--name", "only_fake2", "--models", "fake2", "--plots", "heatmaps"])
    check("a second comparison on the suite gets its own folder",
          sub == layout.task_plot_dir("geneicl_benchmark", "only_fake2") and (out / "manifest.json").exists())
    check("plot group expanded, summary left out",
          (sub / "heatmap_auroc.png").exists() and not (sub / "summary_table.png").exists())
    check("models kept in the given order", plot_benchmark.select_models(["b", "a"], ["a", "b", "c"]) == ["b", "a"])
    check("a tagged row is accepted when its probe files exist",
          plot_benchmark.select_models(["a@tuned"], ["a"], lambda r: r == "a@tuned") == ["a@tuned"])
    check("a tagged row without files refused",
          raises(lambda: plot_benchmark.select_models(["a@x"], ["a"], lambda r: False), SystemExit))
    tuned_plot = plot_benchmark.main(root + ["--name", "tuned_rows", "--models", "fake", "fake@tuned",
                                             "--plots", "summary_table"])
    tuned_manifest = json.loads((tuned_plot / "manifest.json").read_text(encoding="utf-8"))
    check("manifest: plain models, tagged rows apart", tuned_manifest["models"] == ["fake"]
          and tuned_manifest["rows"] == ["fake", "fake@tuned"])
    check("_plots is not listed as a model", compare.available_models(layout, "benchmark") == ["fake", "fake2"])
    check("best mask keeps ties and ignores NaN", plot_benchmark.is_best(
        np.array([0.5, np.nan, 0.5, 0.2]), "max").tolist() == [True, False, True, False])
    check("best of a rank is the lowest",
          plot_benchmark.is_best(np.array([2.0, 1.5]), "min").tolist() == [False, True])
    from evaluate._plot_style import highlight_note, top_ranks

    check("top 2 places, NaN unranked", top_ranks(np.array([0.9, 0.5, 0.7, np.nan]), "max", 2).tolist()
          == [1, 0, 2, 0])
    check("tied winners share 1st and use up the 2nd place (competition ranking)",
          top_ranks(np.array([0.9, 0.9, 0.7]), "max", 2).tolist() == [1, 1, 0])
    check("lower is better ranks ascending", top_ranks(np.array([3.0, 1.0, 2.0]), "min", 3).tolist() == [3, 1, 2])
    check("count columns and k = 0 are never shaded",
          not top_ranks(np.array([1.0, 2.0]), None, 2).any() and not top_ranks(np.array([1.0, 2.0]), "max", 0).any())
    check("top 1 equals the best mask", (top_ranks(np.array([0.5, np.nan, 0.5, 0.2]), "max", 1) == 1).tolist()
          == plot_benchmark.is_best(np.array([0.5, np.nan, 0.5, 0.2]), "max").tolist())
    check("footnote names k", "top 3" in highlight_note(3) and "best per column" in highlight_note(1))
    check("unknown plot refused",
          raises(lambda: plot_benchmark.main(root + ["--name", "x", "--plots", "violin"]), SystemExit))
    check("model without results refused",
          raises(lambda: plot_benchmark.main(root + ["--name", "x", "--models", "nobody"]), SystemExit))
    check("plot manifests are rename reference files",
          {out / "manifest.json", sub / "manifest.json"} <= set(layout.model_reference_files()))


def _fake_probe(layout: ExperimentLayout, row: str, f1: dict, noise: dict, seed: int = 0) -> None:
    """probe_*.csv of one row: per-task fold F1 = ``f1[task]``; regression OOF predictions
    ``y + noise[task] * e`` (pooled R2 known), written where run_probe would write them."""
    model, tag = run_probe.split_row(row)
    out = run_probe.probe_dir(layout, "benchmark", model, tag)
    out.mkdir(parents=True, exist_ok=True)
    cls = [{"model": "cancerfoundation", "dataset": t.split("::")[0], "task_id": t, "task_type": "classification",
            "fold": k, "auroc": 0.5 + v / 2, "auprc": v, "balanced_accuracy": v, "mcc": v - 0.3, "f1_macro": v}
           for t, v in f1.items() for k in range(5)]
    pd.DataFrame(cls).to_csv(out / "probe_classification.csv", index=False)
    rng = np.random.default_rng(seed)
    reg, oof = [], []
    for t, s in noise.items():
        y = np.linspace(-1, 1, 50)
        e = np.random.default_rng(abs(hash(t)) % 2**32).normal(size=50)   # same draw for every row
        oof += [{"task_id": t, "y_true": yy, "pred": yy + s * ee, "fold": i % 5} for i, (yy, ee) in enumerate(zip(y, e))]
        reg += [{"model": "cancerfoundation", "dataset": t.split("::")[0], "task_id": t, "task_type": "regression",
                 "fold": k, "spearman": 0.5, "pearson": 0.5, "r2": 0.3 + rng.normal(0, 0.01)} for k in range(5)]
    pd.DataFrame(reg).to_csv(out / "probe_regression.csv", index=False)
    pd.DataFrame(oof).to_csv(out / "probe_regression.oof.csv", index=False)


def check_transfer(tmp: Path) -> None:
    """Transfer SIS on fake probe results (no embedding, no GeneICL env)."""
    print("\n-- transfer SIS --")
    from evaluate.geneicl import transfer

    root = tmp / "transfer_root"
    layout = ExperimentLayout(root)
    rng = np.random.default_rng(0)
    cls_tasks = [f"D{d}::c{k}" for d in range(10) for k in range(2)]
    reg_tasks = [f"D{d}::r{k}" for d in range(10) for k in range(2)]
    f1 = {t: float(rng.uniform(0.4, 0.7)) for t in cls_tasks}
    f1["D0::c0"] = 0.1                                    # below --min-baseline: no tSIS
    noise = {t: 0.5 for t in reg_tasks}
    _fake_probe(layout, "ctrl", f1, noise)
    _fake_probe(layout, "same", f1, noise)
    _fake_probe(layout, "better", {t: v * 1.1 for t, v in f1.items()}, {t: 0.3 for t in reg_tasks})
    _fake_probe(layout, "worse", {t: v * 0.9 for t, v in f1.items()}, {t: 0.7 for t in reg_tasks})
    _fake_probe(layout, "ctrl@cv43", {t: v * (1 + 0.004 * (-1) ** i) for i, (t, v) in enumerate(f1.items())}, noise)

    base = ["--root", str(root), "--baselines", "alignment=ctrl", "--models", "same", "better", "worse",
            "--n-boot", "500", "--n-perm", "500", "--formats", "png", "--name", "t"]
    out = transfer.main(base)
    summary = pd.read_csv(out / "summary.csv")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    get = summary.set_index(["model", "metric"])
    check("fallback noise floor: the control re-probed with another CV seed",
          manifest["noise_floor"] == "probe" and manifest["null_pairs"] == [["ctrl@cv43", "ctrl"]])
    check("identical model: tSIS 0, no gain",
          np.isclose(get.loc[("same", "f1_macro"), "suite_tsis"], 0) and get.loc[("same", "f1_macro"), "verdict"] == "no gain")
    check("+10 % on every task: suite tSIS 0.10, CI above 0, gain",
          np.isclose(get.loc[("better", "f1_macro"), "suite_tsis"], 0.1)
          and get.loc[("better", "f1_macro"), "ci_lo"] > 0 and get.loc[("better", "f1_macro"), "verdict"] == "gain")
    check("-10 %: loss", get.loc[("worse", "f1_macro"), "verdict"] == "loss")
    check("less regression noise -> higher pooled R2 -> gain",
          get.loc[("better", "r2_pooled_oof"), "suite_tsis"] > 0 and get.loc[("worse", "r2_pooled_oof"), "suite_tsis"] < 0)
    check("low-baseline task: no tSIS, still in delta",
          get.loc[("better", "f1_macro"), "n_low_baseline"] == 1 and get.loc[("better", "f1_macro"), "n_tasks"] == 20)
    check("the noise floor is the replicate's |tSIS|",
          0 < get.loc[("better", "f1_macro"), "null_abs_tsis"] < 0.01)
    check("manifest lists plain model names", set(manifest["models"]) == {"ctrl", "same", "better", "worse"})

    _fake_probe(layout, "ctrl_s1", {t: v * 1.03 for t, v in f1.items()}, noise)
    _fake_probe(layout, "slight", {t: v * 1.02 for t, v in f1.items()}, noise)
    out = transfer.main(base + ["--models", "same", "better", "worse", "slight", "--name", "t2"])
    out_single = out
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(out / "summary.csv").set_index(["model", "metric"])
    check("a seed replicate (<control>_s1) is preferred when present",
          manifest["noise_floor"] == "seed" and manifest["null_pairs"] == [["ctrl_s1", "ctrl"]])
    check("seed floor 0.03: a +10 % model is still a gain",
          np.isclose(summary.loc[("better", "f1_macro"), "null_abs_tsis"], 0.03)
          and summary.loc[("better", "f1_macro"), "verdict"] == "gain")
    check("seed floor 0.03: a +2 % model with a CI above 0 is not a gain",
          summary.loc[("slight", "f1_macro"), "ci_lo"] > 0
          and summary.loc[("slight", "f1_macro"), "verdict"] == "no gain")

    _fake_probe(layout, "other", {t: (0.9 if t == "D1::c0" else v) for t, v in f1.items()}, noise)
    out = transfer.main(["--root", str(root), "--baselines", "both=ctrl,other", "--models", "better",
                         "--null-pairs", "ctrl_s1=ctrl", "--n-boot", "200", "--n-perm", "200",
                         "--formats", "png", "--name", "t3"])
    per_task = pd.read_csv(out / "per_task.csv")
    row = per_task[(per_task.task_id == "D1::c0") & (per_task.metric == "f1_macro")].iloc[0]
    check("per task the best baseline of the set is the reference",
          row["baseline_used"] == "other" and np.isclose(row["baseline_score"], 0.9))
    wins = pd.read_csv(out / "baseline_wins.csv")
    n_task = per_task[per_task.metric == "f1_macro"].task_id.nunique()
    wf = wins[wins.metric == "f1_macro"].set_index("baseline")
    check("baseline wins: counts sum to the tasks per metric",
          all(g["n_wins"].sum() == g["n_tasks"].iloc[0] for _, g in wins.groupby("metric"))
          and wf["n_tasks"].iloc[0] == n_task)
    check("baseline wins: 'other' wins its boosted task",
          wf.loc["other", "n_wins"] >= 1 and (out / "baseline_wins.png").exists())
    pw = pd.read_csv(out / "pairwise.csv")
    pairs = {(r.metric, r.model, r.reference) for r in pw.itertuples()}
    rows3 = ["ctrl", "other", "better"]
    check("pairwise: every ordered pair of baselines and models, no self pairs",
          pairs == {(mt, a, b) for mt in pw.metric.unique() for a in rows3 for b in rows3 if a != b}
          and (out / "pairwise_both_f1_macro.png").exists())
    single = pd.read_csv(out_single / "summary.csv").set_index(["model", "metric"])
    cell = pw[(pw.model == "better") & (pw.reference == "ctrl") & (pw.metric == "f1_macro")].iloc[0]
    check("pairwise: a cell equals the single-baseline suite tSIS",
          np.isclose(cell["suite_tsis"], single.loc[("better", "f1_macro"), "suite_tsis"]))
    out = transfer.main(["--root", str(root), "--baselines", "loo_ctrl=other", "loo_other=ctrl",
                         "--models", "loo_ctrl=ctrl", "loo_other=other", "--null-pairs", "ctrl_s1=ctrl",
                         "--n-boot", "200", "--n-perm", "200", "--formats", "png", "--name", "t4"])
    loo = pd.read_csv(out / "summary.csv")
    check("leave-one-out sets: one baseline per set as the model",
          set(zip(loo["set"], loo["model"])) == {("loo_ctrl", "ctrl"), ("loo_other", "other")}
          and not (out / "baseline_wins.csv").exists() and not (out / "pairwise.csv").exists())
    check("unknown metric refused", raises(lambda: transfer.main(base + ["--metrics", "nope"]), SystemExit))


def main() -> None:
    try:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            repo = tmp / "GeneICL"
            suite = _write_geneicl(repo)
            layout = ExperimentLayout(tmp / "root")
            check_transfer(tmp)
            check_suite(tmp, repo, suite)
            check_embed(tmp, repo, suite, layout)
            check_probe(tmp, repo, layout)
            check_compare(tmp, repo, suite, layout)
            check_shared_tasks()
            check_extra_references(tmp, layout)
            check_plot(tmp, layout)
    finally:
        EMBEDDERS.pop("_geneicl_fake", None)
    finish()


if __name__ == "__main__":
    main()
