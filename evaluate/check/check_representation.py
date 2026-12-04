"""Self-check for the representation scripts on synthetic embeddings.

Writes a throwaway experiments root with ``embeddings/<model>/{sc,bulk,pseudobulk}_test.h5ad``
and ``embed.json`` (what ``embed/embed_splits.py`` produces), then runs ``plot_umap``, ``plot_pca`` and
``plot_alignment`` end to end. Needs anndata, scanpy and matplotlib; no torch,
checkpoint or cluster.

    python -m evaluate.check.check_representation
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

from experiments.check._harness import check, finish, raises
from experiments.layout import ExperimentLayout
from evaluate.representation import plot_alignment, plot_pca, plot_umap
from evaluate._cli import format_title, parse_mapping, parse_quotas
from utils.sampling import match_label_rows

MODEL = "toy_model"
SIZES = {"sc": 800, "pseudobulk": 60, "bulk": 40}


def _write_root(root: Path, mixed_panels: bool = False, variant: str | None = None) -> ExperimentLayout:
    import anndata as ad

    layout = ExperimentLayout(root)
    rng = np.random.default_rng(0)
    tissues = np.array(["Lung", "breast", "colon", "unknown"])
    files = {}
    for i, (mod, n) in enumerate(SIZES.items()):
        tissue = rng.choice(tissues, size=n, p=[0.4, 0.3, 0.2, 0.1])
        emb = rng.normal(size=(n, 16)).astype(np.float32) + (tissue == "Lung")[:, None] * 3
        paired = np.where(np.arange(n) < 20, np.arange(n) % 10 + 1, 0)
        obs = pd.DataFrame({"tissue_general": tissue, "paired": paired, "modality": mod},
                           index=[f"{mod}_{j}" for j in range(n)])
        path = layout.embedding_file(MODEL, mod, "test", variant)
        path.parent.mkdir(parents=True, exist_ok=True)
        ad.AnnData(obs=obs, obsm={"X_emb": emb}).write_h5ad(path)
        files[path.name] = {"panel_hash": f"p{i}" if mixed_panels else "same", "n_rows": n}
    layout.embed_card(MODEL, variant).write_text(json.dumps({"model": MODEL, "files": files}), encoding="utf-8")
    return layout


def check_umap() -> None:
    print("\n-- plot_umap --")
    with tempfile.TemporaryDirectory() as tmp:
        layout = _write_root(Path(tmp))
        plot_umap.main(["--root", tmp, "--models", MODEL, "--modality", "single_cell",
                        "--filter", "tissue_general=lung,breast", "--subsample", "200",
                        "--color", "tissue_general", "paired", "--skip-unknown"])
        out = layout.representation_dir(MODEL)
        png = out / "umap_sc_test_lung-breast.png"
        check("figure written under results/representation/<model>/", png.exists())
        coords = pd.read_parquet(out / "umap_sc_test_lung-breast.parquet")
        check("subsample size respected", len(coords) == 200)
        check("filter applied before sampling",
              set(coords["tissue_general"].str.lower()) <= {"lung", "breast"})
        check("coordinates saved", {"umap_1", "umap_2"} <= set(coords.columns))

        ext = Path(tmp) / "external.h5ad"
        import anndata as ad

        src = ad.read_h5ad(layout.embedding_file(MODEL, "bulk", "test"))
        src.obsm["X_pca"] = src.obsm.pop("X_emb")
        src.write_h5ad(ext)
        plot_umap.main(["--input", str(ext), "--obsm-key", "X_pca", "--subsample", "0"])
        check("--input mode writes next to the file", (Path(tmp) / "umap_external.png").exists())
        check("missing embeddings reported",
              raises(lambda: plot_umap.main(["--root", tmp, "--models", "nope"]), FileNotFoundError))

        cfg = Path(tmp) / "cfg.yaml"
        cfg.write_text(f"root: {tmp}\nmodels: [{MODEL}]\numap:\n  modality: bulk\n  subsample: 0\n"
                       "alignment:\n  per_modality: [sc=100]\n", encoding="utf-8")
        plot_umap.main(["--config", str(cfg)])
        check("config section applied", (out / "umap_bulk_test.png").exists())
        bad = Path(tmp) / "bad.yaml"
        bad.write_text("modalty: sc\n", encoding="utf-8")
        check("unknown config key refused", raises(lambda: plot_umap.main(["--config", str(bad)]), SystemExit))


def check_variant() -> None:
    print("\n-- embedding variants --")
    with tempfile.TemporaryDirectory() as tmp:
        layout = _write_root(Path(tmp), variant="own_panel")
        check("variant files under embeddings/<model>/<variant>/",
              layout.embedding_file(MODEL, "bulk", "test", "own_panel").exists()
              and not layout.embedding_file(MODEL, "bulk", "test").exists())
        check("the default location does not see a variant",
              raises(lambda: plot_umap.main(["--root", tmp, "--models", MODEL, "--modality", "bulk"]),
                     FileNotFoundError))
        plot_umap.main(["--root", tmp, "--models", MODEL, "--modality", "bulk", "--subsample", "0",
                        "--variant", "own_panel", "--title", "{model} {variant}"])
        check("plot_umap --variant writes under the variant",
              (layout.representation_dir(MODEL, "own_panel") / "umap_bulk_test.png").exists())
        plot_pca.main(["--root", tmp, "--models", MODEL, "--modality", "bulk", "--subsample", "0",
                       "--variant", "own_panel"])
        check("plot_pca --variant writes under the variant",
              any(layout.representation_dir(MODEL, "own_panel").glob("pca_bulk_test*.png")))
        titles: list[str] = []
        real_plot_one = plot_umap.plot_one
        plot_umap.plot_one = lambda adata, stem, title, *a, **k: titles.append(title)
        try:
            plot_umap.main(["--root", tmp, "--models", MODEL, "--modality", "bulk", "--subsample", "0",
                            "--variant", "own_panel", "--row-labels", f"{MODEL}=Toy model"])
            plot_umap.main(["--root", tmp, "--models", MODEL, "--modality", "bulk", "--subsample", "0",
                            "--variant", "own_panel", "--row-labels", f"{MODEL}=Toy model",
                            "--title", "{label} ({model})"])
        finally:
            plot_umap.plot_one = real_plot_one
        check("--row-labels: default title and the {label} field use the label",
              titles == ["Toy model: bulk test", f"Toy model ({MODEL})"])
        plot_alignment.main(["--root", tmp, "--models", MODEL, "--variant", "own_panel",
                             "--per-modality", "sc=100"])
        check("plot_alignment --variant writes under the variant",
              (layout.alignment_dir(MODEL, "own_panel") / "alignment_test.png").exists())
        check("a reserved variant name is refused",
              raises(lambda: plot_umap.main(["--root", tmp, "--models", MODEL, "--variant", "geneicl_x"]),
                     ValueError))


def check_alignment() -> None:
    import anndata as ad

    print("\n-- plot_alignment --")
    check("quotas parsed", parse_quotas(["sc=1_000", "pb=all"], ["sc", "pseudobulk", "bulk"])
          == {"sc": 1000, "pseudobulk": None, "bulk": None})
    with tempfile.TemporaryDirectory() as tmp:
        layout = _write_root(Path(tmp))
        plot_alignment.main(["--root", tmp, "--models", MODEL, "--per-modality", "sc=300",
                             "--connect-pairs", "--skip-unknown"])
        out = layout.alignment_dir(MODEL)
        coords = pd.read_parquet(out / "alignment_test.parquet")
        check("figure written under _alignment/<model>/", (out / "alignment_test.png").exists())
        counts = coords["modality"].value_counts().to_dict()
        check("per-modality quotas", counts == {"sc": 300, "pseudobulk": 60, "bulk": 40})
        check("unpaired rows labelled", "unpaired" in set(coords["paired"]))

        plot_alignment.main(["--root", tmp, "--models", MODEL, "--paired-only"])
        paired = pd.read_parquet(out / "alignment_test_paired.parquet")
        check("--paired-only keeps only paired rows", "unpaired" not in set(paired["paired"]))

        # each of the 10 pairs has 2 cells: one star per pair, from all loaded cells
        plot_alignment.main(["--root", tmp, "--models", MODEL, "--paired-only", "--per-modality", "sc=5",
                             "--cell-means", "--link-col", "paired", "--min-cells", "2", "--connect-pairs",
                             "--zoom", "bulk", "pseudobulk"])
        stars = pd.read_parquet(out / "alignment_test_paired.parquet")
        zoom = pd.read_parquet(out / "alignment_test_paired_zoom.parquet")
        check("--zoom: own figure, refitted on bulk and pseudobulk rows only",
              (out / "alignment_test_paired_zoom.png").exists()
              and set(zoom["modality"]) == {"bulk", "pseudobulk"}
              and len(zoom) == stars["modality"].isin(["bulk", "pseudobulk"]).sum())
        plot_alignment.main(["--root", tmp, "--models", MODEL, "--paired-only", "--zoom", "bulk", "pseudobulk",
                             "--tag", "cmp", "--row-labels", f"{MODEL}=Toy", "--title", "{label}: {counts}",
                             "--zoom-title", "{label} zoom ({zoom}; {modalities})"])
        check("--tag: own file names, the untagged figures kept",
              (out / "alignment_test_paired_cmp.png").exists()
              and (out / "alignment_test_paired_cmp_zoom.png").exists()
              and (out / "alignment_test_paired_zoom.png").exists())
        plot_alignment.main(["--root", tmp, "--models", MODEL, "--paired-only", "--zoom", "bulk", "pseudobulk",
                             "--zoom-mode", "exact", "refit", "--tag", "modes",
                             "--zoom-title", "exact=E {zoom_mode}", "refit=R {zoom_mode}"])
        full = pd.read_parquet(out / "alignment_test_paired_modes.parquet")
        exact = pd.read_parquet(out / "alignment_test_paired_modes_zoom_exact.parquet")
        xy = ["umap_1", "umap_2"]
        check("--zoom-mode exact: the full figure's coordinates of the bulk and pseudobulk rows",
              set(exact["modality"]) == {"bulk", "pseudobulk"} and len(xy) == 2
              and np.allclose(exact[xy].to_numpy(), full.loc[exact.index, xy].to_numpy()))
        check("both zoom modes: one figure each",
              (out / "alignment_test_paired_modes_zoom.png").exists()
              and (out / "alignment_test_paired_modes_zoom_exact.png").exists())
        zt = plot_alignment.zoom_titles(["exact=E"])
        check("--zoom-title: MODE=TITLE per mode, the other mode keeps its default; unknown mode refused",
              zt["exact"] == "E" and zt["refit"] == plot_alignment.ZOOM_TITLES["refit"]
              and plot_alignment.zoom_titles(["T"]) == {"refit": "T", "exact": "T"}
              and raises(lambda: plot_alignment.zoom_titles({"crop": "x"}), ValueError))
        check("unknown title field refused",
              raises(lambda: plot_alignment.main(["--root", tmp, "--models", MODEL, "--paired-only",
                                                  "--zoom", "bulk", "pseudobulk", "--tag", "bad",
                                                  "--zoom-title", "{nope}"]), (ValueError, SystemExit)))
        check("--cell-means: one mean per pair, computed before the subsample",
              (stars["modality"] == "cell_mean").sum() == 10 and (stars["modality"] == "sc").sum() == 5)
        check("--cell-means: a key with too few cells gets no star",
              not raises(lambda: plot_alignment.main(["--root", tmp, "--models", MODEL, "--cell-means",
                                                      "--link-col", "paired", "--min-cells", "50"])))

        # --match-labels: per tissue, as many sc rows as bulk rows (bulk is the smaller here)
        plot_alignment.main(["--root", tmp, "--models", MODEL, "--modalities", "sc", "bulk",
                             "--match-labels", "--color", "modality", "tissue_general"])
        stem = out / "alignment_test_sc-bulk_matched"
        check("--match-labels: own figure name with the modalities", stem.with_suffix(".png").exists()
              and (out / "alignment_test.png").exists())
        matched = pd.read_parquet(stem.with_suffix(".parquet"))
        ct = pd.crosstab(matched["tissue_general"], matched["modality"])
        files = {m: ad.read_h5ad(layout.embedding_file(MODEL, m, "test")) for m in ("sc", "bulk")}
        full = pd.crosstab(pd.concat([f.obs["tissue_general"] for f in files.values()]),
                           pd.concat([f.obs["modality"] for f in files.values()]))
        check("--match-labels: equal rows per tissue and modality, the smaller count",
              set(ct.columns) == {"sc", "bulk"} and (ct["sc"] == ct["bulk"]).all()
              and all(ct.loc[t, "bulk"] == full.loc[t].min() for t in ct.index))
        labels = np.concatenate([f.obs["tissue_general"].astype(str).to_numpy() for f in files.values()])
        batches = np.concatenate([np.full(f.n_obs, m, dtype=object) for m, f in files.items()])
        ref, _ = match_label_rows(labels, batches, np.ones(len(labels), bool), ["sc", "bulk"], seed=0)
        names = np.concatenate([f.obs_names.to_numpy() for f in files.values()])
        check("--match-labels: the rows match_label_rows picks (as the matched scIB run)",
              set(names[ref]) == set(matched.index))
        check("--match-labels with --paired-only refused",
              raises(lambda: plot_alignment.main(["--root", tmp, "--models", MODEL, "--match-labels",
                                                  "--paired-only"]), SystemExit))

        segs = plot_alignment.pair_segments(
            np.zeros((4, 2)),
            pd.DataFrame({"modality": ["bulk", "pseudobulk", "sc", "bulk"]}),
            pd.Series(["1", "1", "1", np.nan]),
        )
        check("one segment per bulk point and partner modality, by kind",
              {k: len(v) for k, v in segs.items()} == {"pb_bulk": 1, "sc_bulk": 1})
        obs4 = pd.DataFrame({"modality": ["cell_mean", "pseudobulk", "bulk", "bulk"]}, index=list("abcd"))
        key4 = pd.Series(["1", "1", "1", np.nan], index=obs4.index)
        segs = plot_alignment.link_segments(np.arange(8.0).reshape(4, 2), obs4, key4, key4, True)
        check("link_segments: cells mean -> pseudobulk and pseudobulk -> bulk kept apart",
              len(segs["cells_pb"]) == 1 and len(segs["pb_bulk"]) == 1)
        from evaluate.representation.render import draw_umap_panels
        import matplotlib.pyplot as plt
        plt.close(draw_umap_panels(np.zeros((4, 2)), obs4, ["modality"], modality_col="modality",
                                   segments=[np.zeros((2, 2))]))
        check("a plain list of segments still draws", True)

    with tempfile.TemporaryDirectory() as tmp:
        _write_root(Path(tmp), mixed_panels=True)
        check("mixed gene panels refused",
              raises(lambda: plot_alignment.main(["--root", tmp, "--models", MODEL]), SystemExit))
        plot_alignment.main(["--root", tmp, "--models", MODEL, "--allow-mixed-panels"])
        check("--allow-mixed-panels overrides",
              ExperimentLayout(Path(tmp)).alignment_dir(MODEL).joinpath("alignment_test.png").exists())


def check_pb_cells() -> None:
    """plot_alignment --pb-cells: pseudobulks of several tissues with their own cells."""
    print("\n-- plot_alignment --pb-cells --")
    import anndata as ad

    with tempfile.TemporaryDirectory() as tmp:
        layout = ExperimentLayout(Path(tmp))
        rng = np.random.default_rng(1)
        # tissue A: 5 pseudobulks, B: 4 (one with only 4 cells), C: 2, plus an unknown one
        pbs = [("A", i, 20) for i in range(5)] + [("B", i, 20) for i in range(4)] + [("B", 4, 4)] \
            + [("C", i, 20) for i in range(2)] + [("unknown", 0, 20)]
        pb_obs = pd.DataFrame({"pseudobulk_id": [f"pb:{t}{i}" for t, i, _ in pbs],
                               "tissue_general": [t for t, _, _ in pbs], "modality": "pseudobulk"},
                              index=[f"pb_{t}{i}" for t, i, _ in pbs])
        cells = [(f"pb:{t}{i}", t) for t, i, n in pbs for _ in range(n)]
        sc_obs = pd.DataFrame({"pseudobulk_id": [k for k, _ in cells], "tissue_general": [t for _, t in cells],
                               "modality": "sc"}, index=[f"c{j}" for j in range(len(cells))])
        files = {}
        for mod, obs in (("sc", sc_obs), ("pseudobulk", pb_obs)):
            path = layout.embedding_file(MODEL, mod, "test")
            path.parent.mkdir(parents=True, exist_ok=True)
            ad.AnnData(obs=obs, obsm={"X_emb": rng.normal(size=(len(obs), 8)).astype(np.float32)}).write_h5ad(path)
            files[path.name] = {"panel_hash": "same"}
        layout.embed_card(MODEL).write_text(json.dumps({"model": MODEL, "files": files}), encoding="utf-8")

        args = ["--root", tmp, "--models", MODEL, "--pb-cells", "--pb-tissues", "3", "--pb-per-tissue", "4",
                "--cells-per-pb", "8", "--pb-min-cells", "10"]
        plot_alignment.main(args)
        out = layout.alignment_dir(MODEL)
        coords = pd.read_parquet(out / "alignment_test_pb_cells.parquet")
        sel = json.loads((out / "alignment_test_pb_cells.selection.json").read_text())
        check("figure, coordinates and selection written",
              (out / "alignment_test_pb_cells.png").exists() and len(coords))
        check("only tissues with enough eligible pseudobulks (A, B), 4 each",
              sel["tissues"] == ["A", "B"] and len(sel["keys"]) == 8)
        check("a pseudobulk with too few cells or no tissue is never chosen",
              "pb:B4" not in sel["keys"] and "pb:unknown0" not in sel["keys"])
        counts = coords["modality"].value_counts().to_dict()
        check("rows: 8 pseudobulks, 8 cells each, one star each",
              counts == {"sc": 64, "pseudobulk": 8, "cell_mean": 8})
        check("every row carries its pseudobulk's tissue",
              set(coords["tissue_general"]) == {"A", "B"})
        plot_alignment.main(args)
        check("the same selection on a rerun",
              json.loads((out / "alignment_test_pb_cells.selection.json").read_text()) == sel)

        sc_path = layout.embedding_file(MODEL, "sc", "test")
        a = ad.read_h5ad(sc_path)
        a.obs = a.obs.drop(columns=["pseudobulk_id"])
        a.write_h5ad(sc_path)
        check("a file without the link column is refused", raises(lambda: plot_alignment.main(args), SystemExit))


def check_titles_labels() -> None:
    print("\n-- titles and labels --")
    import matplotlib

    matplotlib.use("Agg")
    from evaluate.representation.render import draw_umap_panels

    check("title template filled", format_title("{model} ({part})", "dflt", model="m", part="test") == "m (test)")
    check("no template -> default title", format_title(None, "dflt", model="m") == "dflt")
    check("plain string kept", format_title("My plot", "dflt", model="m") == "My plot")
    check("unknown title field refused", raises(lambda: format_title("{nope}", "d", model="m"), ValueError))
    check("labels from a YAML dict", parse_mapping({"tissue_general": "Tissue"}) == {"tissue_general": "Tissue"})
    check("labels from the CLI", parse_mapping(["tissue_general=Tissue", "a=b=c"]) == {"tissue_general": "Tissue", "a": "b=c"})
    check("malformed label refused", raises(lambda: parse_mapping(["tissue_general"]), ValueError))

    rng = np.random.default_rng(0)
    obs = pd.DataFrame({"modality": rng.choice(["sc", "bulk"], 50), "tissue_general": rng.choice(["lung", "colon"], 50)})
    fig = draw_umap_panels(rng.normal(size=(50, 2)), obs, ["modality", "tissue_general"], modality_col="modality",
                           title="T", labels={"tissue_general": "Tissue", "modality": "Data type"})
    titles = [ax.get_title() for ax in fig.axes if ax.axison]  # legend columns are axis-off
    from matplotlib.legend import Legend

    legends = [c.get_title().get_text() for ax in fig.axes for c in ax.get_children() if isinstance(c, Legend)]
    check("panel titles use the labels", titles == ["Data type", "Tissue"])
    check("legend titles use the labels", "Tissue" in legends and "Data type" in legends)
    check("suptitle drawn", fig._suptitle is not None and fig._suptitle.get_text() == "T")

    # Many categories (single-cell tissues): the legend is always drawn, never omitted.
    many = pd.DataFrame({"tissue_general": [f"tissue_{i % 80}" for i in range(400)],
                         "score": rng.normal(size=400).round(3)})
    fig = draw_umap_panels(rng.normal(size=(400, 2)), many, ["tissue_general", "score"])
    legends = list({id(c): c for ax in fig.axes for c in ax.get_children() if isinstance(c, Legend)}.values())
    texts = [t.get_text() for ax in fig.axes for t in ax.texts]
    entries = legends[0].get_texts() if legends else []
    colours = {tuple(np.round(h.get_facecolor(), 4)) for h in (legends[0].legend_handles if legends else [])}
    check("80 categories: legend drawn with every entry", len(legends) == 1 and len(entries) == 80)
    check("80 categories: no 'legend omitted' note", not any("omitted" in t for t in texts))
    check("80 categories: 80 distinct colours", len(colours) == 80)
    check("numeric column gets a colour bar",
          any(c.get_label() == "colorbar" for ax in fig.axes for c in ax.child_axes))
    w_panel = fig.axes[0].get_window_extent()
    w_next = fig.axes[2].get_window_extent()
    check("80-entry legend fits before the next panel",
          max(lg.get_window_extent().x1 for lg in legends) < w_next.x0 and w_panel.x1 < w_next.x0)
    fig = draw_umap_panels(rng.normal(size=(400, 2)), many, ["tissue_general"], max_legend_entries=10)
    legends = list({id(c): c for ax in fig.axes for c in ax.get_children() if isinstance(c, Legend)}.values())
    labels_shown = [t.get_text() for t in legends[0].get_texts()] if legends else []
    check("max_legend_entries caps the legend with a '+K more' line",
          len(labels_shown) == 11 and labels_shown[-1] == "+70 more")

    with tempfile.TemporaryDirectory() as tmp:
        layout = _write_root(Path(tmp))
        cfg = Path(tmp) / "cfg.yaml"
        import yaml

        cfg.write_text(yaml.safe_dump({
            "root": tmp, "models": [MODEL], "labels": {"tissue_general": "Tissue"},
            "umap": {"modality": "bulk", "subsample": 0, "title": "{model} / {modality_name}"},
            "alignment": {"per_modality": ["sc=100"], "title": "{model}: {counts}"},
        }), encoding="utf-8")
        plot_umap.main(["--config", str(cfg)])
        plot_alignment.main(["--config", str(cfg)])
        coords = pd.read_parquet(layout.representation_dir(MODEL) / "umap_bulk_test.parquet")
        check("parquet keeps the raw column names", "tissue_general" in coords.columns)
        check("labels + title from config accepted by both scripts",
              (layout.alignment_dir(MODEL) / "alignment_test.png").exists())


def check_pca() -> None:
    print("\n-- plot_pca --")
    import anndata as ad
    import yaml

    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 6)) * np.array([5.0, 3.0, 1.0, 0.5, 0.2, 0.1])
    scores, ratio = plot_pca.fit_pca(X @ np.linalg.qr(rng.normal(size=(6, 6)))[0], 3)
    check("variance ratios sum to 1 and are sorted", abs(ratio.sum() - 1) < 1e-9 and (np.diff(ratio) <= 1e-12).all())
    check("PC scores are uncorrelated", abs(np.corrcoef(scores[:, 0], scores[:, 1])[0, 1]) < 1e-8)
    wide = rng.normal(size=(5, 40))
    s_wide, _ = plot_pca.fit_pca(wide, 2)
    u, s, _ = np.linalg.svd(wide - wide.mean(axis=0), full_matrices=False)
    s_tall, _ = plot_pca.fit_pca(X, 2)
    u_tall, sv_tall, _ = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    check("both routes match the SVD scores up to sign",
          np.allclose(np.abs(s_wide), np.abs(u[:, :2] * s[:2]))
          and np.allclose(np.abs(s_tall), np.abs(u_tall[:, :2] * sv_tall[:2])))
    check("too many components refused", raises(lambda: plot_pca.fit_pca(wide, 6), ValueError))
    check("--already-pca resolution",
          plot_pca.is_precomputed(None, "m") is False and plot_pca.is_precomputed([], "m")
          and plot_pca.is_precomputed(True, "m") and plot_pca.is_precomputed(["pca"], "pca")
          and not plot_pca.is_precomputed(["pca"], "m") and plot_pca.is_precomputed(["pca"], None))

    with tempfile.TemporaryDirectory() as tmp:
        layout = _write_root(Path(tmp))
        out = layout.representation_dir(MODEL)
        plot_pca.main(["--root", tmp, "--models", MODEL, "--modality", "bulk", "--subsample", "0",
                       "--color", "tissue_general", "--title", "{model} {pcs}"])
        coords = pd.read_parquet(out / "pca_bulk_test.parquet")
        meta = json.loads((out / "pca_bulk_test.json").read_text())
        check("layout mode writes png + parquet + json", (out / "pca_bulk_test.png").exists())
        check("coordinates are PC columns", {"pc1", "pc2"} <= set(coords.columns) and len(coords) == SIZES["bulk"])
        check("fitted PCA records variance", not meta["precomputed"] and meta["variance_ratio"][0] >= meta["variance_ratio"][1])

        emb = ad.read_h5ad(layout.embedding_file(MODEL, "bulk", "test")).obsm["X_emb"]
        plot_pca.main(["--root", tmp, "--models", MODEL, "--modality", "bulk", "--subsample", "0",
                       "--already-pca", "--components", "2", "3"])
        coords = pd.read_parquet(out / "pca_bulk_test_pc2-3.parquet")
        check("--already-pca plots the stored columns", np.allclose(coords[["pc2", "pc3"]].to_numpy(), emb[:, 1:3]))
        check("--already-pca records no fitted variance",
              json.loads((out / "pca_bulk_test_pc2-3.json").read_text())["variance_ratio"] is None)
        check("component beyond the embedding refused",
              raises(lambda: plot_pca.main(["--root", tmp, "--models", MODEL, "--modality", "bulk",
                                            "--already-pca", "--components", "1", "99"]), ValueError))
        check("equal components refused",
              raises(lambda: plot_pca.main(["--root", tmp, "--models", MODEL, "--components", "2", "2"]), SystemExit))

        ext = Path(tmp) / "external.h5ad"
        pcs = rng.normal(size=(50, 4)).astype(np.float32)
        ad.AnnData(obs=pd.DataFrame({"tissue_general": rng.choice(["a", "b"], 50)}, index=[f"c{i}" for i in range(50)]),
                   obsm={"X_pca": pcs}, uns={"pca": {"variance_ratio": np.array([0.4, 0.2, 0.1, 0.05])}}).write_h5ad(ext)
        plot_pca.main(["--input", str(ext), "--obsm-key", "X_pca", "--already-pca", "--subsample", "0"])
        meta = json.loads((Path(tmp) / "pca_external.json").read_text())
        check("--input + --already-pca reads uns['pca']['variance_ratio']", meta["variance_ratio"] == [0.4, 0.2])

        cfg = Path(tmp) / "cfg.yaml"
        cfg.write_text(yaml.safe_dump({
            "root": tmp, "models": [MODEL], "labels": {"tissue_general": "Tissue"},
            "umap": {"modality": "bulk", "subsample": 0},
            "pca": {"modality": "pseudobulk", "subsample": 0, "already_pca": [MODEL]},
        }), encoding="utf-8")
        plot_pca.main(["--config", str(cfg)])
        meta = json.loads((out / "pca_pseudobulk_test.json").read_text())
        check("pca: config section applied (already_pca list)", meta["precomputed"])


def check_colors_legends() -> None:
    """Joint palette registry, --no-legend and --legend-only."""
    print("\n-- joint colors and legends --")
    from matplotlib.legend import Legend

    from evaluate.representation import palette, render

    with tempfile.TemporaryDirectory() as tmp:
        pdir = Path(tmp) / "pal"
        reg = render.PaletteRegistry(pdir)
        first = reg.colors("tissue_general", ["lung", "breast"])
        second = render.PaletteRegistry(pdir).colors("tissue_general", ["colon", "breast", "lung", "unknown"])
        check("a category keeps its color across calls and category sets",
              second["lung"] == first["lung"] and second["breast"] == first["breast"])
        check("a new category takes a new color", second["colon"] not in (first["lung"], first["breast"]))
        check("natural order on first sight: breast before lung",
              first["breast"] == render.palette_color(0) and first["lung"] == render.palette_color(1))
        check("unknown is grey and never stored", second["unknown"] == render.UNKNOWN_COLOR
              and "unknown" not in reg.stored("tissue_general"))
        pinned = render.PaletteRegistry(pdir, {"tissue_general": {"lung": "black"}})
        check("pinned colors win and are not written",
              pinned.colors("tissue_general", ["lung"])["lung"] == "#000000"
              and reg.stored("tissue_general")["lung"] == first["lung"])
        check("a pinned color is not handed to a new category",
              "#000000" not in set(pinned.colors("tissue_general", ["kidney"]).values()))
        check("two registries on one directory keep both additions",
              {"lung", "breast", "colon", "kidney"} <= set(render.PaletteRegistry(pdir).stored("tissue_general")))
        check("no lock left behind", not (pdir / ".lock").exists())
        seq = [render.palette_color(i) for i in range(120)]
        check("the sequence has 120 distinct colors, none grey",
              len(set(seq)) == 120 and not ({"#7f7f7f", "#c7c7c7", "#a6a6a6"} & set(seq)))
        rgba, pal, cats = render.assign_colors(pd.Series(["b", "a", "a"], name="col"), registry=reg)
        rgba2, pal2, _ = render.assign_colors(pd.Series(["c", "a"], name="col"), registry=reg)
        check("assign_colors: the same category gets the same color in two figures",
              np.allclose(pal["a"], pal2["a"]))

        layout = _write_root(Path(tmp) / "root")
        root = str(layout.root)
        plot_umap.main(["--root", root, "--models", MODEL, "--modality", "bulk", "--subsample", "0",
                        "--color", "tissue_general"])
        stored = json.loads((layout.palettes_dir / "tissue_general.json").read_text())["colors"]
        check("plot_umap stores the joint colors under results/representation/_palettes/",
              {"Lung", "breast", "colon"} <= set(stored) and "unknown" not in stored)

        plot_umap.main(["--root", root, "--models", MODEL, "--modality", "bulk", "--subsample", "0",
                        "--color", "tissue_general", "--no-legend"])
        nolegend = layout.representation_dir(MODEL) / "umap_bulk_test_nolegend.png"
        check("--no-legend writes its own file", nolegend.exists()
              and (layout.representation_dir(MODEL) / "umap_bulk_test.png").exists())
        coords = np.random.default_rng(0).normal(size=(30, 2))
        obs = pd.DataFrame({"t": list("abc") * 10, "modality": ["sc", "bulk"] * 15})
        fig = render.draw_umap_panels(coords, obs, ["t", "modality"], modality_col="modality",
                                      registry=reg, show_legend=False)
        check("show_legend=False: no legend artist at all",
              not [c for ax in fig.axes for c in ax.get_children() if isinstance(c, Legend)])
        render.plt.close(fig)

        real_umap = plot_umap.compute_umap
        plot_umap.compute_umap = lambda *a, **k: (_ for _ in ()).throw(AssertionError("UMAP computed"))
        try:
            plot_umap.main(["--root", root, "--models", MODEL, "--modality", "bulk", "--subsample", "0",
                            "--color", "tissue_general", "modality", "--legend-only", "--legend-columns", "2"])
            fine = True
        except AssertionError:
            fine = False
        finally:
            plot_umap.compute_umap = real_umap
        out = layout.representation_legend_dir("umap_bulk_test")
        manifest = json.loads((out / "manifest.json").read_text()) if (out / "manifest.json").exists() else {}
        check("--legend-only computes no UMAP", fine)
        check("--legend-only: one png + pdf per key under _legends/<name>/",
              all((out / f"legend_{k}.{e}").exists() for k in ("tissue_general", "modality") for e in ("png", "pdf")))
        check("legend manifest: models and the categories drawn",
              manifest.get("models") == [MODEL]
              and set(manifest["categories"]["tissue_general"]) >= {"Lung", "breast", "colon"})
        check("legend manifests are rename reference files", out / "manifest.json" in layout.model_reference_files())
        check("--legend-only with --no-legend refused", raises(lambda: plot_umap.main(
            ["--root", root, "--models", MODEL, "--legend-only", "--no-legend"]), SystemExit))
        check("--palette-file with --palette local refused", raises(lambda: plot_umap.main(
            ["--root", root, "--models", MODEL, "--palette", "local", "--palette-file", "x.yaml"]), SystemExit))

        real_align = plot_alignment.compute_umap
        plot_alignment.compute_umap = lambda *a, **k: (_ for _ in ()).throw(AssertionError("UMAP computed"))
        try:
            plot_alignment.main(["--root", root, "--models", MODEL, "--per-modality", "sc=100",
                                 "--legend-only", "--color", "modality", "tissue_general", "paired"])
            fine = True
        except AssertionError:
            fine = False
        finally:
            plot_alignment.compute_umap = real_align
        out = layout.representation_legend_dir("alignment_test")
        cats = json.loads((out / "manifest.json").read_text())["categories"]
        check("alignment --legend-only: no UMAP, pair legend without the unpaired rows",
              fine and "unpaired" not in cats["paired"] and len(cats["paired"]) == 10)

        plot_pca.main(["--root", root, "--models", MODEL, "--modality", "bulk", "--subsample", "0",
                       "--no-legend"])
        check("plot_pca --no-legend", (layout.representation_dir(MODEL) / "pca_bulk_test_nolegend.png").exists())

        palette.main(["--root", root, "show", "--column", "tissue_general"])
        check("palette show writes a swatch", (layout.palettes_dir / "tissue_general.png").exists())
        h5 = layout.embedding_file(MODEL, "sc", "test")
        palette.main(["--root", root, "seed", "--column", "seeded", "--h5ad", str(h5)])
        check("palette seed is a no-op for a column the file lacks", not (layout.palettes_dir / "seeded.json").exists())
        palette.main(["--root", root, "seed", "--column", "tissue_general", "--h5ad", str(h5)])
        check("palette seed keeps the stored colors",
              json.loads((layout.palettes_dir / "tissue_general.json").read_text())["colors"]["Lung"] == stored["Lung"])


def check_draw_order() -> None:
    """--draw-order: pseudobulk over bulk, the rest in place."""
    print("\n-- draw order --")
    from evaluate.representation import render

    check("default order unchanged", render.resolve_draw_order(None) == ("sc", "pseudobulk", "bulk", "cell_mean"))
    check("bulk pseudobulk puts pseudobulk last of the data modalities",
          render.resolve_draw_order(["bulk", "pseudobulk"]) == ("sc", "bulk", "pseudobulk", "cell_mean"))
    check("an unknown modality is refused", raises(lambda: render.resolve_draw_order(["bulk", "pb"]), ValueError))
    rng = np.random.default_rng(0)
    obs = pd.DataFrame({"modality": ["bulk"] * 5 + ["pseudobulk"] * 5, "tissue_general": ["a", "b"] * 5})
    coords = rng.normal(size=(10, 2))

    def colors_drawn(order):
        fig = render.draw_umap_panels(coords, obs, ["modality"], modality_col="modality",
                                      draw_order=order)
        ax = fig.axes[0]
        sizes = [len(c.get_offsets()) for c in ax.collections]
        markers = [c.get_paths()[0].vertices.shape[0] for c in ax.collections]
        render.plt.close(fig)
        return sizes, markers

    default, flipped = colors_drawn(None), colors_drawn(render.resolve_draw_order(["bulk", "pseudobulk"]))
    check("the flipped order draws the same collections in reverse",
          default[0] == flipped[0] and default[1] == flipped[1][::-1] and default[1][0] != default[1][1])
    with tempfile.TemporaryDirectory() as tmp:
        _write_root(Path(tmp))
        plot_alignment.main(["--root", tmp, "--models", MODEL, "--modalities", "bulk", "pseudobulk",
                             "--per-modality", "bulk=all", "pseudobulk=all", "--color", "modality",
                             "--draw-order", "bulk", "pseudobulk", "--tag", "poster"])
        pngs = sorted(p.name for p in Path(tmp).rglob("alignment_test*_poster.png"))
        check("plot_alignment --draw-order --tag writes the tagged figure", pngs == ["alignment_test_poster.png"])


def main() -> None:
    check_colors_legends()
    check_draw_order()
    check_umap()
    check_pca()
    check_variant()
    check_alignment()
    check_pb_cells()
    check_titles_labels()
    finish()


if __name__ == "__main__":
    main()
