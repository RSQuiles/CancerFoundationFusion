# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Context

CancerFoundation is a PyTorch Lightning-based Transformer foundation model for single-cell RNA-seq gene expression prediction, developed as part of the **master thesis of Rafael Quiles** in the **Boeva Lab, D-INFK, ETH Zürich**. It is a fork of an earlier codebase developed by **Alexander Theus**. Large parts of the architecture are based on [scGPT](https://github.com/bowang-lab/scGPT).

## Commands

### Training
```bash
python pretrain.py \
    --gpus 1 \
    --save-dir ./save/experiment_name \
    --train-path ./DATA/brain/processed_data/train \
    --epochs 15 \
    --batch-size 16
```

See `debug.sh` for a complete example with all common parameters. Key parameters:
- `--training-tasks`: "pcpt" (masked prediction), "gen" (generation), or "both"
- `--do-mvc`: Enable Masked Value prediction for Cell embeddings
- `--input-emb-style`: "mine" or "theirs" (different value encoding strategies)
- `--precision`: "32", "16-mixed", or "bf16-mixed"
- `--conditions`: Metadata column(s) to condition on (e.g., `technology`)
- `--gen-method`: "theirs", "mine", "orig", or "quick" (generative training strategy)
- `--compile`: Enable `torch.compile` for the model
- `--unified`: Enable Unified FM mode (adds bulk data, contrastive, and aggregation losses)
- `--epoch-size N`: batches per epoch. Unified: overrides `--epoch-coverage`.
  Single-modality: `EpochRandomSampler(num_samples=N x batch_size)` draws that many rows
  from seeded permutations instead of one pass, so models on different stores can get the
  same step budget (`experiments/configs/leiden_s1_baselines.json`). Unset = one pass.
- `--binning-method`: "quantile" (default, scGPT: tied values get a random bin among their
  equal quantile edges, redrawn per call) or "midrank" (each value gets the bin of its
  mid-rank percentile among the row's non-zeros: ties share one bin, deterministic).
  Zeros are bin 0 and CLS/mask/pad values are untouched either way. Stored as a model
  hparam (old checkpoints = quantile) and used by the collator, `embed()` and the
  reconstruction targets; a change on resume is reported. `python scripts/check_binning_method.py`
  self-checks it (the collator part needs torch).
- **Class labels and class-aware sampling** (shared by `--cdd` and `--contrastive-training`):
  `--class-column` (default `tissue_general`, must be in `--conditions`; keep it out of
  `--condition-encoders` to make it label-only), `--class-exclude-labels` (default
  `unknown`), `--class-min-count` (rows a class needs in BOTH domains of a batch, default
  2). `--class-aware` (needs `--pb-group-column`) draws `--class-aware-pb-frac` (0.6) of
  the pseudobulk and `--class-aware-bulk-frac` (0.6) of the bulk of each non-paired batch
  from the same `--class-aware-n-classes` (8) tissues; the other slots are drawn as in a
  standard batch.
  - **Unmatched rows:** a row whose class is not in both domains, or is excluded, still
    gets every reconstruction loss but no class loss. Only the free slots reach those
    rows: at pb frac 1.0 (the behavior before this option), pseudobulks of tissues bulk lacks (and `unknown` ones) are
    drawn by paired batches only.
  - **Effective K:** K is lowered until every chosen tissue gets >= `--class-min-count`
    rows in both domains (`utils.sampling.class_aware_allocation`, shared with
    `check_store_losses.py`). Otherwise round-robin left tissues with one bulk row that
    counted in neither loss. The sampler prints `[CLASS-AWARE]` when it lowers K.
  - **Logging:** `train/class_anchor_frac_bulk` / `_pb` (share of the batch's bulk /
    pseudobulk rows that were contrastive anchors) and `train/cdd_n_classes`.
  - **ARCHS4 labels:** with the relabelled bulk, exclude `cell line`, `in vitro` and
    `xenograft` too, so they are not contrastive negatives (they still reconstruct). After
    `map_archs4_tissue.py curate`, bulk rows without a curated label are `unknown`, so the
    class losses never pair on heuristic labels.

  The old names `--cdd-class-column`,
  `--cdd-exclude-labels`, `--cdd-min-class-count`, `--cdd-class-aware` and
  `--cdd-bulk-class-frac` are accepted as flags, config keys and model hparams.
- `--contrastive-training`: tissue-aware cross-modal InfoNCE (supervised-contrastive
  "L_out" form). A bulk row's positives are the pseudobulks of its class, its candidates
  all valid pseudobulks, and the reverse; the loss averages both directions. Same-modality
  rows and single cells take no part, and there is no VICReg term (the other-tissue
  negatives keep the embedding from collapsing). Temperature `--contrastive-temperature`
  (0.1). Skipped on paired batches; use `--class-aware` so batches hold matching tissues.
  `python scripts/check_contrastive_loss.py` self-checks it (part 2 needs torch).
- `--paired-loss mse|infonce` (default `mse`), `--paired-temperature` (0.1): the paired
  objective on paired batches (`--paired-sampling`). `mse` is the original CLS distance
  (pseudobulk-bulk, cells mean-bulk, cells mean-pseudobulk). `infonce`
  (`TransformerModule.paired_contrastive_loss`) is a symmetric InfoNCE over the batch's
  pairs for the same three view pairs: each row's own pair must beat the batch's other
  pairs (cosine, so it cannot be lowered by shrinking the embeddings). It equals `ln(n)`
  when every similarity is equal. `train/paired_top1` (`TransformerModule.paired_top1`,
  monitoring only, logged on every paired batch with either form, so `mse` runs have it
  too) is how often the own partner is the nearest by cosine (bulk <-> pseudobulk, both
  directions averaged; chance = 1 / pairs per batch). Pair ids are 1-to-1 and drawn without replacement,
  so no two rows of different pairs are the same sample. `python
  scripts/check_contrastive_loss.py` self-checks it (numpy reference; the method part
  needs torch).
- `--agg-consistency`: the MSE between each pseudobulk's CLS embedding and the mean
  embedding of its own cells, averaged over the batch's pseudobulks (it was a sum, so its
  weight scaled with how many a batch held). The sampler draws `--n-sc-per-pseudobulk` constituent cells
  per pseudobulk into the batch, and those cells are trained on too. With
  `--loss-weight-agg 0` the cells are still drawn but the loss is not trained on. Add
  `aggregation` to `--monitor-losses` to log its raw value. That makes a batch-matched
  control (`align_agg_ctrl` in `experiments/configs/leiden_s1_alignment.json`).
  - `--agg-loss mse|infonce` (default `mse`), `--agg-temperature` (0.1): `infonce`
    (`TransformerModule.aggregation_contrastive_loss`) is a symmetric InfoNCE between each
    pseudobulk and the mean of its cells' L2-normalized CLS embeddings: each pseudobulk
    must find its own cell mean among the batch's other pseudobulks' cell means, and the
    reverse. Rows with the same `--pb-id-column` id (the collator's `pb_link_id`; one
    pseudobulk drawn twice) are positives of each other, never negatives (supervised
    contrastive L_out form); without ids every row is its own. It is `ln(n)` when every
    similarity is equal. `train/agg_top1` (monitoring, logged by either form) is how often
    the nearest candidate is the own one (chance = 1 / pseudobulks with cells).
  - The probe records the form a run does not train as `agg_alt` and prints `agg forms:
    ... override loss_weight_agg <w>`, like `paired_alt`. `align_agg_infonce` in
    `leiden_s1_alignment.json` tests it on the batches of `align_agg`; its weight comes from
    the probe `align_calib_agg_infonce`. `python scripts/check_contrastive_loss.py`
    self-checks it (the method part needs torch).
- **Alignment ablation:** `experiments/configs/leiden_s1_alignment.json` warm-starts ten
  runs from `unified_baseline`:
  - two controls (seeds 0 and 1, the noise floor);
  - one run each for MMD, contrastive, CDD (no warmup, 1000-step ramp) and paired;
  - the aggregation pair;
  - `align_combo_agg` (MMD + contrastive + paired + aggregation), and `align_combo` (the
    same with the aggregation loss only logged, cells still drawn) in
    `leiden_s1_alignment_test.json`, launched first as a test (`base_from` the main one);
  - stage 2: `align_dat` and the combos paired + aggregation (InfoNCE) + one of CDD /
    contrastive / DAT (`align_combo_cdd`, `_contrastive`, `_dat`), then two follow-ups of
    `align_combo_cdd`: `align_combo_cdd_agg2` (aggregation weight 8) and
    `align_combo_cdd_contrastive` (+ contrastive at half weight, 2.05);
  - each alignment loss + aggregation InfoNCE (weight 4, no paired batches): `align_cdd_agg`,
    `align_contrastive_agg`, `align_dat_agg`, `align_mmd_agg`; and `align_combo_mmd`
    (paired + aggregation InfoNCE + MMD, the fourth combo).

  The loss weights are calibrated by `align_calib` (see "Calibrating loss weights").
  - **Batches** (every run, controls included): 128 rows = 51 bulk + 51 pseudobulk + 26
    cells (`bulk_ratio`/`pb_ratio` 0.4); the class-aware sampler puts 80% of bulk and
    pseudobulk on 8 shared tissues, about 5 rows per tissue per domain, so contrastive and
    CDD rest on more than 2 to 3 rows. `n_sc_per_pseudobulk` 4 in the base config:
    aggregation runs add 4 cells per pseudobulk (about 332 rows) and paired batches 4 cells
    per pair (about 306 rows), so the cell views match across runs (the default 10 gave
    paired batches of 12 rows per pair). Keep 128 only if `align_calib`'s peak-memory lines
    stay at or below about 20 GiB; else 3 cells, then batch 96 with 6 tissues.
  - **Memory:** `mha` builds dense `[B*heads, L, L]` tensors, which do not fit at that size
    even with `--grad-checkpoint`, so the ablation uses `--attn-impl flex` (same weights and
    inference; no attention-weight dropout in training) plus `--grad-checkpoint`. The parent
    trained at 64 rows with `mha`: read effects against `align_ctrl`.
    Flex is compiled per input shape and state; past dynamo's recompile limit (8) it ran
    eagerly as dense attention and `align_calib_all` ran out of memory after ~80 batches.
    `layers.py` raises the limit to 256 and sets `fail_on_recompile_limit_hit`, so a hit is
    an error, never a silent switch to dense attention.
  - **DAT** (`align_dat`, `align_combo_dat`): `--dat-ramp-steps N` (here 1000) ramps the
    gradient reversed into the encoder 0 -> 1 from `--dat-start-step`, while the fresh
    discriminator (warm starts never copy `heads`) trains at full strength
    (`AdversarialDiscriminator.rev_factor`, a non-persistent buffer, so no recompiles and no
    checkpoint change; `train/dat_ramp`). 0 = no ramp. The probe cannot calibrate DAT: its
    pre-trained discriminator saturates (ratio ~0.009, i.e. weight ~34); weight 10 comes from
    the early batches (5-11). `python scripts/check_dat_ramp.py` self-checks it (torch).
  - **Recalibrate after any sampler or batch change** (delete
    `checkpoints/align_calib/loss_balance.json`). The probe prints, for the first normal and
    the first paired batch, the row count and the peak GPU memory, and names the settings to
    lower on an out-of-memory error.
  MMD, contrastive and CDD (trained or monitored) skip paired batches; only the paired
  loss acts there. The paired loss is `--paired-loss infonce` here (a calibration
  after any change to it: the term's scale changes); `align_paired_mse` is the same run
  with the original MSE, so the two paired objectives are compared on identical batches.
  The probe measures both forms on the same paired batches (term `paired_alt`, the form
  the probed model does not train) and prints `paired forms: ... override
  loss_weight_paired <w>` for runs that switch `paired_loss`; that weight is never in the
  shared snippet. Every run logs the alignment losses it does not train on. The evaluation config is
  `evaluate/configs/leiden_s1_alignment_evaluation.yaml`.
- `--cdd`: Contrastive Domain Discrepancy (class-conditional MMD between pseudobulk and
  bulk, keyed on `--class-column`), **fully supervised on the given labels**: a tissue
  counts only when it is in both domains of a batch (≥ `--class-min-count`), so
  `--class-exclude-labels` (default `unknown`) and bulk-only tissues get no CDD signal.
  `--cdd-warmup-steps` (old name `--cdd-cluster-warmup-steps`, also accepted as a config
  key) keeps CDD at 0 while MMD aligns, then `--cdd-ramp-steps` hands MMD over to CDD.
  The former target-label inference (`--cdd-infer-labels` and the `--cdd-cluster-*`
  flags) is removed; its config keys are refused with a message. Checkpoints trained
  with it hold its label buffers (`known_label`, `pseudo_label`, ...), which
  `on_load_checkpoint` and `load_for_inference` drop
  (`checkpoint.drop_removed_cdd_state`), so they still resume and embed.

### Experiments root and layout
Everything a run produces lives under ONE root: `--root`, else `$UNIFIEDFM_ROOT`, else
`/cluster/work/boeva/rquiles/unifiedFM_experiments`. `experiments/layout.py`
(`ExperimentLayout`) is the ONE place paths under it are composed, and it is
torch-free so data_preprocess, embed and evaluate all import it. Never build these
paths by hand.

```
data/{single_cell,bulk,pseudobulk}/{name}.h5ad          raw counts in X, metadata in obs
data/<modality>/splits/<split>/{train,test}.txt + split.json [+ train/test.h5ad]
data/<modality>/pipeline_ready/<split>/                 training store from the train rows
data/pipeline_ready/<mix>/ (+ mix.json)                 multi-modality store for --unified
checkpoints/<model>/                                    *.ckpt, run.json, model_config.json, wandb/
checkpoints/_launches/*.json, checkpoints/_renames.jsonl
embeddings/<model>/{sc,bulk,pseudobulk}_{test,train_subset}.h5ad + embed.json
embeddings/<model>/<variant>/...                       the same, embedded differently (e.g. own_panel)
embeddings/<model>/geneicl_<suite>/<dataset>.npz + embed.json   GeneICL benchmark inputs
results/representation/<model>/[<variant>/], results/representation/_alignment/<model>/[<variant>/]
results/representation/_palettes/<column>.json, _legends/<name>/   joint category colors; legend-only figures
results/reconstruction/<model>/<plan>[_mvc]/                     one model's run on a mask plan
results/reconstruction/_compare/<plan>/<name>/, _plots/<plan>/<name>/   comparison tables / figures (+ manifest.json)
results/geneicl_<suite>/<model>/, _compare/<name>/, _plots/<name>/      (e.g. geneicl_benchmark/)
results/scib_benchmark/<name>/ (+ manifest.json)                 one scIB analysis over several models
results/integration/<name>/ (+ manifest.json)                    cross-level link metrics + summary with scIB
results/_checks/<check>/, results/_eval_runs/<config>_<timestamp>/
```

`results/` holds **one directory per evaluation task** (`representation`, `reconstruction`,
`geneicl_benchmark`, `scib_benchmark`, `integration`); there is no `tasks/` or `assessment/`
level. Inside a task: one directory per model, plus the reserved `_compare/` (tables,
`compare.py`) and `_plots/` (figures) of named comparisons (default name `default`).
`scib_benchmark/` and `integration/` hold analyses only, never model directories
(`ExperimentLayout.model_task_roots`). Their manifests' `"models"` and `"row_labels"` keys
are renamed by `rename_model`.
Results from the old layout move with `python -m experiments.migrate_results_layout`
(dry run; `--apply` moves, rewrites paths in the JSON files, removes the emptied
`tasks/` and `assessment/`; see "Migrating results" below).

**Migrating results** (`experiments/migrate_results_layout.py`):
`results/tasks/<task>/...` -> `results/<task>/...`, `assessment/reconstruction_<plan>[_<name>]` ->
`reconstruction/_compare/<plan>/<name|default>`, `assessment/geneicl_<suite>[_<name>]` ->
`geneicl_<suite>/_compare/<name|default>` (plan and suite read from the manifest),
`assessment/scib_<name>` -> `scib_benchmark/<name>`, `assessment/store_check_<mod>_<split>` ->
`_checks/store_<mod>_<split>`. Anything else stays and is listed; an existing destination
stops the run before any move; a failure moves everything back.
`python -m experiments.check.check_migrate_results` self-checks it.

A model is identified by its **name alone**; there are no ablation directories. Two rules
keep `rename_model.py` exact, so every new writer must follow them: per-model output goes
under a directory named after the model (never into a filename), and an analysis that
spans models lists them in its `manifest.json` under `"models"`. Pairing is not a
modality: paired rows keep `sc`/`bulk`/`pseudobulk` and carry a pair id in obs `paired`
(0 = unpaired). The PCA baseline is the reserved pseudo-model `pca`.

### Splits and training stores (`data_preprocess/`)
```bash
cd data_preprocess
# any h5ad, any parts
python split_train_test.py --input data.h5ad --out-dir splits/s0 --stratify-by tissue_general \
    --group-by donor_id paired:0 --fractions train=0.7 val=0.1 test=0.2
# experiments-layout shorthand: data/<modality>/<modality>.h5ad -> data/<modality>/splits/<split>/
python split_train_test.py --modality single_cell --split-name tissue_s0 --stratify-by tissue_general --group-by donor_id paired:0
python split_train_test.py --modality single_cell --split-name leiden_s0 --cluster leiden [--cluster-rep X_pca]
python split_train_test.py --modality pseudobulk --split-name tissue_s0 \
    --inherit-from single_cell:tissue_s0 --link-col pseudobulk_id --build-store --obs-columns tissue_general paired
# one store from parts of several splits (e.g. for --unified)
python build_mix.py --name sc_bulk_pb_tissue_s0 --source single_cell:tissue_s0 bulk:tissue_s0 pseudobulk:tissue_s0 \
    --obs-columns tissue_general assay paired --pb-id-column pseudobulk_id
# any h5ads straight to a store
python bulk_sc_data_preprocessing.py --h5ad-path a.h5ad b.h5ad --data-path out/ --obs-columns tissue_general [--rows rows.txt]
```
- **Sources are only ever read** (`h5ad_io.SourceReader`, h5py read-only, `uns` never
  parsed). Nothing is normalized at any point: the store holds the source `X` values.
  `--cluster-transform` only shapes the features Leiden clusters on.
- **Transient h5ads are unavoidable.** SCDL converts only h5ad *files*, and
  the loaders read each gene's token id from a `_cf_gene_id` var column and expect every
  stored column to be in the vocabulary. So `build_pipeline_ready` writes the selected rows
  and in-vocabulary genes, plus that column, to `<store>/_transient/`, converts it, and
  deletes it before reading the next one.
- **Transients are chunked and int32.** SCDL 0.1.2 stores column indices as uint32 and,
  on its large-file path, copies int64 indices byte for byte, so every row reads the wrong
  genes (half of them collapsing on gene 0). Each source is therefore written in
  consecutive chunks of at most `MAX_TRANSIENT_NNZ` (5e8, `--max-transient-nnz`) entries,
  each as float32 data with int32 `indices`/`indptr` (`_transient_matrix`). After
  `flatten`, `verify_store` reads random rows plus every chunk's first and last row back
  through `SingleCellDataset` and raises on any difference from the source; `store.json`
  records `verified` and `transient_dtypes`. Stores built before this fix are corrupt if
  their source had more than 2^31 entries: check them with
  `data_preprocess/check_store_alignment.py` (`--only-diagnose` for the mechanism check).
- **Which losses a store supports**: `python data_preprocess/check_store_losses.py
  --store DIR | --mix NAME | --pipeline-ready MOD:SPLIT [--losses ...] [--pb-source
  both|on-the-fly|precomputed]` reads only obs/mapping/vocab/store.json (no torch) and
  checks, per loss (all by default: reconstruction, mmd, dat, contrastive, cdd,
  class_aware, aggregation, paired) and per pseudobulk source, what the loaders and
  sampler will need: modality labels `bulk`/`sc`/`--pb-label`, the class and group
  columns, classes shared by bulk and source (with the share of bulk rows they cover),
  rows per tissue in a class-aware batch, `--pb-id-column` links of precomputed
  pseudobulks to cells, and pair ids shared by pseudobulk and bulk (code 0 = unpaired).
  Training options it depends on take the training defaults (`--class-min-count`,
  `--batch-size`, `--bulk-ratio`, ...). Exit code 1 when a requested loss is not ready in
  any source mode.
- **Training opens stores read-only** (`dataset.open_store_memmap`, SCDL `Mode.READ`).
  SCDL's default `r+` maps the arrays shared and writable, and several jobs on one large
  store then stalled in `datamodule.setup()` right after `Seed set to 0`. `pretrain.py`
  prints `[startup] opening the training store ...` / `store ready` around that step.
- **Store contract**: `modality` is always stored (the file's own column, else the
  source's label, else `--default-modality`). An absent obs column is filled with `0`, and
  category `"0"` means "none" to the loaders (unpaired, no pseudobulk). The
  `--pb-id-column` is stored as `pb:<id>`, and `paired` as its id. A value that links to
  nothing (empty, NaN, 0, -1: `utils.sampling.link_keys`, shared with the splits) is
  stored as that fill `0`. Unlinked rows therefore never form one shared fake
  pseudobulk (`pb:0`) or one giant pair (`nan`). Census pseudobulk 0 (`pseudo_bulk:000000`)
  loses its link by this rule. `paired` is kept only if listed in `--obs-columns`.
- **Splits**: `--fractions` names any parts; `--test-size` is the train/test shorthand.
  `--group-by COL[:NOGROUP,...]` takes several columns, and units linked through any of
  them are merged, so a pair spanning two donors keeps both donors together. `paired:0`
  says 0 means "unpaired"; without it, every 0 row would be one group.
  - **Inheritance:** `--inherit-from` takes one or more `MODALITY:SPLIT` or split
    directories, and `--link-col` one or more columns. A row takes its part from the
    first parent whose link matches (parents in order, then columns); disagreeing
    matches are counted (`n_inherit_conflicts`). A parent's h5ad is the source in its
    `split.json` (so `BULK_pretraining.h5ad` works), else `--parent-input` (one parent
    only), else the layout's file. `build_mix.py`, `embed_splits.py` and `mask_plan.py`
    also read a split's rows from the h5ad in its `split.json`
    (`ExperimentLayout.split_source`), never from another file with the same names.
  - **`--stratify-links COL[:NOLINK,...]`** adds a `linked_<COL>` yes/no stratum. With
    `--group-by` on the same column, whole pairs / pseudobulks land in test in proportion,
    so test holds links unseen in training (`linked_keys_per_part` in `split.json`).
  - `--filter` restricts which rows are split at all. An empty part is refused.
- **Linked splits** (single cell, bulk, pseudobulk; `data_preprocess/scripts/rebuild_leiden_s1.sbatch`, bionemo container by default, `--conda [ENV]` for a conda env):
  - **Order:** single cells first (`--group-by pseudobulk_id:0,-1 paired:0
    --stratify-links ...`), then bulk inheriting through `paired`, then pseudobulk
    inheriting through `pseudobulk_id` from the cells and through `paired` from bulk.
  - **Then:** `check_split_links.py`, the joint store, and the single-modality stores with
    the joint store's `vocab.json` (all models share the genes). `check_store_losses.py`
    reports the result.
  - **Stores only:** `--stores-only [--stores mix bulk ...]` keeps the splits on disk and
    rebuilds just those stores (e.g. after `map_archs4_tissue.py apply` relabelled
    `BULK_pretraining.h5ad`; leiden_s1 rows do not depend on `tissue_general`).
  - `python data_preprocess/check_split_links.py --split S --modalities single_cell bulk
    pseudobulk --links pseudobulk_id:0,-1 paired:0 [--max-leak N]` reports link keys per
    part and modality, keys spanning parts (exit 1 above `--max-leak`), and keys carried
    by one modality only.
- **ARCHS4 tissue labels** (`map_archs4_tissue.py`, `map_archs4_tissue.sh`; the notebook
  `notebooks/map_archs4_tissue.ipynb` as a script):
  - `build-map --metadata metadata.csv --uberon-obo uberon-basic.obo` maps every ARCHS4
    sample to a CellxGene `tissue_general` through UBERON (characteristics keys, rule-based
    matcher, `cellxgene_ontology_guide`) and writes
    `archs4_tissue_map/archs4_tissue_map.csv.gz` + `.json` (run card with statistics).
  - Categories, decided per sample: `cell line` (a cell-line key or a cell-line name
    wins over an organ), `xenograft`, `in vitro`, `tissue`, `unmatched` (reason in
    `match`). `tissue_general` holds the CellxGene label or the category name, and is
    empty when unmatched.
  - The hand-curated tables are in `archs4_tissue_rules.py`, with UBERON terms by label;
    a missing or ambiguous label stops the run.
  - `apply --h5ad X.h5ad (--out Y | --overwrite | --dry-run) [--column tissue_general]
    [--id-column COL]` relabels the rows whose id (obs index) the map resolves; the rest
    keep their value. Only `obs/<column>` is rewritten, with h5py on a copy, and the rest of
    the file is checked unchanged before `--overwrite` replaces the input.
  - **`curate`: `tissue_general` holds curated labels only**, for the class-aware losses,
    the plots and scIB.
    - Usage: `curate --h5ad X --modality bulk|single_cell|pseudobulk (--in-place | --out Y
      | --dry-run)`; `map_archs4_tissue.sh --curate-only` runs it on the three sources.
    - **Bulk:** the old column moves to `tissue_noncurated`. The new one is the map's
      CellxGene label or `cell line` / `in vitro` / `xenograft`; everything else is
      `unknown`. That covers `unmatched` ARCHS4 rows and non-ARCHS4 rows (GTEx and
      others), whose labels came from `add_fields.py` keywords plus a centroid fill.
    - **Optional keyword labels:** `--trust-heuristic --keyword-columns ...` keeps a
      non-ARCHS4 label, renamed by `tissue_names.CELLXGENE_NAME`, when keyword matching
      alone (`keyword_tissue`) reproduces it. The renamed label must exist in the
      vocabulary: map labels plus `--vocab-h5ad`.
    - **Overwritten labels:** `--noncurated-from ORIG.h5ad` restores the labels an
      earlier `apply --overwrite` replaced.
    - **Single cell / pseudobulk:** the labels stay.
    - **Every modality** gets `tissue_label_source` (cellxgene, archs4, archs4_culture,
      keyword, heuristic, none). It is stored in the leiden_s1 stores, and the leiden_s1
      scIB steps filter on `tissue_label_source=cellxgene,archs4`.
    - **Writing:** `--in-place` touches obs only (group moves, new groups, column-order),
      with no copy of the file. Every step is undone on failure, and a curated file is
      refused.
    - **Re-embed after curating:** embedding files keep the obs of embed time.
  - **`rename-category --h5ad X --rename OLD=NEW [--source-value V] (--in-place | --out
    | --dry-run)`:** renames labels of one obs column, obs only (a NEW that exists merges).
    The `--curate` step of the .sh first renames single-cell / pseudobulk tissue `0` (the
    paired datasets) to `paired`, with source `paired`; `curate` gives such rows source
    `paired` and `unknown` rows `none`. So the curated-label filters leave both out, and
    the class-aware configs exclude `paired` from the class losses.
- `utils/sampling.py` holds the filtering, stratified subsampling and group split used here,
  by embed and by the figures.
- `python data_preprocess/check_preprocessing.py` self-checks all of this, with SCDL and
  `DatasetDir` faked, so no torch is needed. SCDL's own conversion still needs one real run
  in the container.

### Launching models (`experiments/`)
```bash
python -m experiments.launch --config experiments/configs/example_unifiedfm.json [--dry-run] [--only NAME ...]
```
A launch config is `base_config` + `base_overrides` + `models: [{name, overrides}]`.
`trainer.save_dir` is **derived** (`checkpoints/<name>`) and a hand-written one is
refused, as is `output_dir`; that is why every config in `experiments/configs/legacy/`
fails fast. `wandb_name` defaults to the name. `data.train_path` may be a literal path or a
reference, `{"pipeline_ready": "<modality>:<split>"}` or `{"mix": "<name>"}`. Duplicate
names are an error, and an existing model directory is refused unless
`resume_from_checkpoint` is set. A dry run never submits: it prints the `sbatch` line and
writes a placeholder `dry_run.ckpt` plus a card flagged `dry_run`, which does not block a
later real launch. The SLURM image, binds and project path are config keys under `slurm`.

- **`base_from`:** a launch config may set `"base_from": "<other launch config>"` to take
  its `base_config` (or `model_config_path`), `base_overrides`, `slurm`,
  `experiments_root` and `train_entrypoint` wherever it does not set them; its models are
  not taken. A small config (one test model) then shares one source of truth with the full
  one.

### Calibrating loss weights (`utils/loss_balance.py`)
`--calibrate-loss-steps N` (config `trainer.calibrate_loss_steps`) turns `pretrain.py`
into a probe: it builds the store, sampler and warm start exactly as for training, then,
instead of training, measures over N batches each loss term's gradient norm on the shared
backbone (`utils.warm_start` group `backbone`) against reconstruction's
(`w_rec * (expr + w_mvc * mvc + gen)`, `use_cell_embedding` on, CDD at full weight).
- **Rule:** `ratio_k = ||g_k|| / ||g_recon||` per batch (raw term, weight 1); suggested
  weight `w_k = R / median(ratio_k)`, R = `--calibrate-target-share` (0.3). At the parent
  every alignment term then pulls with R times reconstruction, on the batches where it acts
  (the paired loss on its paired batches). A combination applies the sum of the single-run
  pressures. The alignment losses shrink as they are optimized, so R is a starting share.
- **Verbose:** the setup (backbone size, active terms, current weights, excluded class
  codes), progress every 25 batches with running median ratios, then a table per term
  (batches seen, loss, ratio median and IQR, weight now, share now, suggested) and one line
  per decision (`ratio x -> R / x = w`), with flags for terms seen in fewer than 10 batches,
  never computed (weight kept) or varying across batches (IQR/median > 1).
- **Output:** `checkpoints/<name>/loss_balance.json` (every statistic and the snippet) and
  a printed `features` snippet to paste. No optimizer step, no W&B run; an existing json is
  not recomputed (delete it to calibrate again). The module records the raw terms through
  the runtime attribute `TransformerModule.loss_terms` (not an `__init__` argument).
- **Turn every loss on** in the calibration model; a term that is off gets no suggestion.
  `align_calib_all` in `leiden_s1_alignment.json` does that (300 batches, a paired batch
  every 5), including DAT.
- **DAT** (`dat`, weight `loss_weight_dat`): the discriminators start untrained after a
  warm start, so with `--do-dat` the probe first trains them alone for
  `--calibrate-dat-steps` batches (100) on the frozen model (`_train_discriminators`, only
  their parameters move), then measures the reversed gradient on the backbone like any
  other term. It prints the discriminator's `modality_confidence` before and after.
- `python scripts/check_loss_balance.py` self-checks the arithmetic and `base_from`
  offline (numpy).

### Renaming a model
```bash
python -m experiments.rename_model OLD NEW [--config <launch cfg> ...]      # dry run
python -m experiments.rename_model OLD NEW --apply
```
The script moves every `model_owned_dirs` entry and rewrites JSON key by key (name fields,
`models` lists and dicts, paths under a moved directory). It never does text replacement.
It refuses when NEW exists, OLD owns nothing, or `squeue` shows a job named `*_OLD`. Any
failure rolls everything back. `run.json` keeps `previous_names`. `.ckpt` files and the W&B
run are not touched; the script prints the W&B rename command.

### Continuing a model
Relaunch the same name with `trainer.resume_from_checkpoint` (`"last"` or a path) and a
higher `epochs`. **`epochs` is the total**, so 5 -> 100 trains 95 more, and a target that
is already reached is refused. The epoch and step counters continue, new checkpoints go
into the same `checkpoints/<name>/`, and the W&B run recorded in `wandb_run.json` is
reused (`wandb_new_run: true` opts out). `trainer.resume_mode` decides the LR schedule:
- `continue` (default) starts a fresh warmup + cosine at the restored step, spanning the
  remaining epochs. `warmup_ratio_or_step` applies to that segment.
- `exact` restores the checkpoint's own schedule. Use it to recover an interrupted run,
  with the same `epochs`, warmup and `lr`; a mismatch is warned about at train start.

Mechanics (`utils/resume.py`, `pretrain.py`, `CancerFoundation.on_load_checkpoint`):
- **LR segments.** `configure_optimizers` spans `estimated_stepping_batches -
  lr_segment_start`. `continue` empties `checkpoint["lr_schedulers"]`, which must stay a
  present (empty) key or Lightning raises. Every checkpoint stores `lr_segment`, so
  `exact` rebuilds the right one; checkpoints from before this have a segment from 0.
- **Nothing is deleted.** `KeepExistingCheckpoint` never removes a `.ckpt` that existed
  when the process started (plain `save_top_k=1` would delete the previous segment's last
  file). Its `state_key` matches `ModelCheckpoint`'s so old checkpoints restore its state.
- **No replay.** The training order comes from `EpochRandomSampler`, seeded by
  `(seed, epoch)`, so a resumed epoch k is the one an uninterrupted run would have seen.
  The global seed is offset by the restored step, so masking differs too. `metrics.csv`
  rows after the restored step move to `metrics.discarded_<time>.csv`.
- **Refused before any data loads:** an architecture hparam that differs from the
  checkpoint. Changes to `lr`, `data_path`, `batch_size` and similar are printed.
- **Records.** `segments.jsonl` gets one line per process start (mode, checkpoint file
  name, start epoch and step, seed, commit, SLURM job, W&B id), and the previous
  `config.resolved.json` is kept as `config.resolved.seg<k>.json`. `find_last_checkpoint`
  ignores `dry_run.ckpt`, and a launcher dry run prints what it would continue from.
- Continuing from a mid-epoch (step) checkpoint is allowed but warned about: the
  dataloader is not resumable, so the rest of that epoch is drawn afresh.

`python -m experiments.check.check_resume` self-checks the helpers offline.

### Warm-starting a new model
A **new** model (its own name, store, conditions, heads, losses, sampler) can start
from another model's weights. Unlike a resume, nothing of the parent's training state is
kept: fresh optimizer, LR schedule over the new `epochs`, step and epoch from 0, new W&B
run. Set `trainer.init_from` in the launch config:
```json
"trainer": {"init_from": {"model": "unified_v1", "checkpoint": "last", "include": ["backbone", "decoders", "conditions"]}}
```
`init_from` also takes a `.ckpt` or directory path (`{"path": ...}` or a bare string;
`--init-from` on the CLI). The launcher pins the checkpoint file at launch and refuses a
parent without one (a dry run writes none). The dry-run output shows a `warm start from`
line, `run.json` records `init_from` (model, file, path), and the child's directory
gets `warm_start.json` with a per-key report.

Mechanics (`utils/warm_start.py`, torch-free except `warm_start_model`):
- **Groups** (`classify`):
  - `backbone`: gene/value encoders, transformer, generative flag. Must match the parent
    in name and shape, else refused (`init_loose_backbone` re-initializes instead).
  - `decoders`: copied when the shape matches and the decoder's input concatenates the
    same encoded conditions (`decoder_condition_layout`: the MVC decoder whenever
    conditions are encoded, the expression decoder only with `where_condition="end"`).
  - `conditions`: `modality` (fixed codes) is copied as is. Other columns are remapped
    **by category name**, since each store's codes are its own sorted categories; new
    categories keep their initialization.
  - `heads` (DAT discriminators): off by default; with `include: [..., "heads"]`, copied
    only with an identical shape and class mapping (so the old 3-class modality head is
    never loaded into the 2-class one).
  - Anything else (e.g. CDD state) is never transferred, only reported.
- **Parent category names:** `init_parent_mapping` if given, else the checkpoint's
  `condition_mapping` (written by `on_save_checkpoint` since this feature), else
  `<hparams.data_path>/mapping.json`, else the `train_path` in the parent directory's
  `config.resolved.json`. Without one, a non-modality condition is re-initialized and
  never copied by raw code.
- **Existing checkpoints work as they are.** The parent is never rebuilt, only its
  `state_dict` and `hyper_parameters` are read, and `_orig_mod.` keys are stripped. The
  vocabulary must be identical.
- **Resume wins:** when `resume_from_checkpoint` finds a checkpoint in the model's own
  directory, `init_from` is ignored, so relaunching a warm-started model continues it.
  Its later checkpoints keep the `warm_start` record.
- **Freezing:** `freeze_groups` (e.g. `["backbone"]`) keeps groups out of the optimizer;
  `backbone_lr_scale` scales the backbone's LR. Both work with or without a warm start,
  and changing them on resume is refused, since the optimizer groups would differ.
- **Renaming a parent** rewrites its children's `run.json` / `warm_start.json`, because
  `model_reference_files` lists every model's top-level JSON files.

`python -m experiments.check.check_warm_start` self-checks it offline. Its tensor-copy
part runs only where torch imports.

### Embeddings (`embed/`)
Three scripts, one output format: `<dir>/<name>.h5ad` holding obs + `obsm["X_emb"]` (no X),
plus `<dir>/embed.json` (one entry per file: method, checkpoint or options, `panel_hash`)
and `<dir>/panel_<hash>.txt`. Evaluation treats every model the same way because of this.
```bash
# embed.py: one h5ad + a CancerFoundation checkpoint -> a directory
python embed/embed.py --checkpoint model.ckpt --input data.h5ad --out-dir out/ [--normalize cpm_log1p] \n    [--subsample 20000 --stratify-by tissue_general]
# embed_splits.py: test split + stratified train subset of each modality -> embeddings/<model>/
python embed/embed_splits.py --model NAME --split tissue_s0 --modalities sc bulk pseudobulk \n    --parts test [train_subset] [--test-subset 20000] [--train-subset 5000] [--stratify-by tissue_general]
python embed/embed_splits.py --embedder pca --split tissue_s0 --parts test train_subset   # any embed_any embedder
# embed_any.py: one h5ad + any registered embedder -> a directory
python embed/embed_any.py --list
python embed/embed_any.py --embedder pca --input data.h5ad --out-dir out/ --option n_pcs=50
```
- `embed.py` holds the machinery the other two use: `load_model`, `embed_adata` and
  `write_embeddings`. `embed_adata` chunks large inputs. It fits the panel once on
  `--panel-sample` rows and passes it as `gene_subset` to every chunk.
- **Input mode** (`--input-mode`, config `input_mode:`; `embed.py`, `embed_splits.py`,
  `geneicl/embed_suite.py`), the same for sc, bulk and pseudobulk:
  - `train_matched` (the scripts' default): each row is binned over ALL its vocabulary
    genes first, as the collator does. The panel scorers then give a gene *ranking*
    (`gene_panel.gene_ranking` / `shared_gene_ranking`, joint or per modality as before),
    not a cut. Each cell takes its top-ranked zero genes, at most
    `round(--zero-fraction * (max_seq_len - 1))` (default 0.4, the middle of training's
    0.2/0.4/0.6; like training's `_sample`, an absolute count capped by the zeros the row
    has), then fills the remaining slots with its top-ranked expressed genes.
    `preprocess.train_matched_input` builds one cell's sequence. Sequences are padded per
    batch.
  - Results are deterministic: quantile ties are seeded per cell from its obs name, so an
    embedding does not depend on the batch or the subsample. `--panel-size N` restricts
    the ranking to its top N.
  - Single-cell rows get about 480 zeros plus up to about 720 expressed genes, as in
    training. Bulk rows have few zeros, so almost all of their slots are expressed genes.
  - `nonzero` is `train_matched` without zeros.
  - `legacy_panel` (and `CancerFoundation.embed`'s own default, for other callers) is the
    old input: one fixed `n_top_genes` panel, binned *within the panel*, every zero kept.
    For a single cell that input is mostly zeros, which no training sequence was. Keep it
    only to reproduce older embeddings, e.g. `--input-mode legacy_panel --variant legacy_panel`.
  - `embed.json` records `input_mode`, `zero_fraction` and `panel_size`. A ranking's
    `panel_<hash>.txt` lists the mode, the zero fraction and the genes in rank order, and
    the hash covers all three; fixed panels keep the old sorted-set hash. A GeneICL
    directory embedded before input modes is refused with `--no-overwrite` (the default
    `--overwrite` re-embeds it; or `--input-mode legacy_panel`).
- **Test and train subsets** (`embed_splits.py`, `utils.sampling`):
  - **`--stratify-mode`:** `proportional` (default: the data's tissue mix), `balanced`
    (equal rows per tissue, capped at what it has, leftovers passed on) or `sqrt`.
  - **`--unknown-frac F`:** caps unknown strata at `F * n` (0 = none); the freed share
    goes to the tissues.
  - **`--cap-labels LABEL=F ...`** (YAML: a mapping): caps any named category the same
    way (`utils.sampling.label_caps`). Used for the large non-tissue categories:
    single-cell `paired` (the paired datasets) and the ARCHS4 bulk annotations `cell
    line`, `in vitro`, `xenograft` (unrelated to the pairs).
  - **`--keep-linked paired:0`** (test part): keeps test pairs **in every modality or in
    none**. Keys are taken in a seeded hash order and accepted only while, in every
    modality of `--link-modalities`, their rows (at most `--linked-per-key`) fit
    `--linked-frac` of the subset and their tissue's quota (`select_linked_rows`). One
    call per modality (own_panel) therefore keeps the same pairs.
    Linked rows not selected are excluded from the random fill, so a pair never enters
    one modality only.
  - **`--linked-quota`:**
    - `budget` (default): pairs are bounded by `--linked-frac` only. Their rows count toward
      their stratum, which may exceed its quota or cap through pairs alone; the other
      strata are re-allocated, so the total stays `n`.
    - `stratum`: the pairs must also fit their stratum's quota. That admits few pairs when
      they form a stratum of their own, as the single-cell `paired` cells do.
  - Kept rows count toward their tissue's quota. All values and the kept keys and rows
    go to `embed.json`.
  - **Per-link budgets:** `--keep-linked` takes several columns (a row belongs to the
    first one that links it). `--linked-frac` and `--linked-per-key` take one number, or
    `COL=VALUE` per column (a YAML mapping; `utils.sampling.parse_per_link`).
    - With a per-column `--linked-frac`, each column's keys have their own budget
      (`frac_col * n`), filled in `--keep-linked` order, so pseudobulks never crowd out
      the pairs.
    - Numbers alone keep the old behaviour exactly: one shared budget, one order.
    - **`--linked-exclusive`** (true, or `COL=BOOL`): an exclusive column's keys not kept
      are left out of every modality (pairs: all modalities or none). A non-exclusive
      column's other keys stay ordinary rows (a modality taken in full keeps them, the fill
      may draw them); only a kept key's rows beyond `--linked-per-key` are left out
      (`utils.sampling.linked_exclusions`). Without it, keeping 600 pseudobulks cut the
      pseudobulk file from 2035 rows to 635 and the fill lost every other pseudobulk's cells.
    - The `[keep-linked]` line and `embed.json` (`linked_keys.per_link`) give the keys and
      rows per column.
  - **The leiden_s1 configs** (baselines and alignment, which must stay identical because
    the alignment evaluation reuses `unified_baseline` and `pca_leiden_s1` files embedded
    by the baselines one):
    - 30000 rows, proportional, 5% unknown, 10% caps on `paired` and `cell line`, 5% on
      `in vitro` and `xenograft`;
    - `keep_linked: [paired:0, pseudobulk_id:0,-1]`, `linked_frac: {paired: 0.06,
      pseudobulk_id: 0.30}`, `linked_per_key: {paired: 50, pseudobulk_id: 15}`, `budget`,
      `linked_exclusive: {paired: true, pseudobulk_id: false}`.

    That gives all 35 test pairs (up to 50 cells each), about 600 test pseudobulks with 15
    cells each (for the integration `pb_cells` edge, `min_cells: 15`), about 19000
    fill cells (some from the other pseudobulks), and all 2035 test pseudobulks. A pseudobulk's 30 stored cells are a sample of the ~1000 it was made
    from, so 15-cell means over many pseudobulks beat 30-cell means over few.
  - The defaults draw exactly the rows they drew before. The plot scripts take
    `--stratify-mode` and `--unknown-frac` for their own subsample.
- `embed_splits.py` embeds every requested modality and part **in one call, through one
  shared gene panel**, so alignment plots compare like with like.
  - **Each file keeps its own modality's full obs.** The pooled AnnData is an inner
    `ad.concat` (shared genes), which also keeps only the obs columns every modality has, so
    files are written from each piece's own obs (`piece_spans`, `piece_obs`).
  - **Files made before this fix** lack such columns, e.g. `pseudobulk_id` in the sc and
    pseudobulk files (bulk has none), which leaves the integration `pb_cells` edge and
    `plot_alignment --cell-means` with nothing to link. Repair them without re-embedding:
    `python -m embed.restore_obs --model M ... [--variant V] [--dry-run]`.
    - It adds the missing obs columns from the split source, matched by obs name, falling
      back to the name without the `-<n>` suffix `obs_names_make_unique` gave rows whose
      name another modality also had (more than 0.1% unmatched rows stops it). Only a fixed set by default (`DEFAULT_COLUMNS`: the
      link keys `pseudobulk_id`, `paired` and the labels the evaluation reads,
      `tissue_general`, `tissue_label_source`, `tissue_noncurated`, `cell_type`, `assay`,
      `dataset_id`, `donor_id`; ones the source lacks are skipped). `--columns` names others,
      `--all-columns` takes every source column.
    - It rewrites only the small embedding h5ad (obs + obsm).
    - It records `obs_restored` in `embed.json`. `--parts` picks `test`,
  `train_subset` or both, and defaults to `test` only. `--test-subset` and
  `--train-subset` take a stratified subsample on `--stratify-by` (0 or unset for the
  test part = all rows). `--max-test` and `--train-stratify-by` are kept as aliases. With
  `--embedder`, the model is fitted on the train-subset rows, so request `train_subset`
  too; with `test` only it is fitted on the test rows, with a warning.
- **Variants** (`--variant NAME`, config `variant:`): write to `embeddings/<model>/<variant>/`
  instead, so a second way of embedding the same model sits next to the first. The use
  case is `own_panel`: one `embed_splits` call per modality (`modalities: [sc]`, then
  `[bulk]`), so each modality keeps all its genes and gets its own panel, next to the
  joint-panel files a multi-modality call writes (a joint call pools the modalities on
  their shared genes and fits ONE panel). `plot_umap`, `plot_pca`, `plot_alignment` and
  `scib_benchmark` read a variant with `--variant` (figures go to
  `representation/<model>/<variant>/`, `_alignment/<model>/<variant>/`; titles get
  `{variant}`). Variant names follow the model-name rules and may not start with
  `geneicl_`. They live inside the model's directories, so `rename_model` moves them.
- `embed.py --subsample N` embeds a stratified subsample (`--stratify-by`, `--seed`) of
  the input. The file is opened backed and only those rows are read.
- `embed_any.py` is the plug-in point for baselines and other foundation models:
  subclass `Embedder`, decorate it with `@register("<name>")`, and implement `embed`
  (plus `fit` if the model learns from data). `--option key=value` becomes a constructor
  kwarg, parsed as YAML. `pca` and `bulkformer` are implemented.
- `bulkformer` wraps **bulkformer-latest** (github.com/KangBoming/bulkformer-latest),
  following its `feature_extraction` notebook with an h5ad instead of a CSV. It imports
  that checkout's `utils/latest` as `bulkformer_latest` (a plain `utils.latest` import
  would collide with this repo's `utils`) and calls its own `normalize_data`,
  `main_gene_selection` and `extract_feature`, so its preprocessing is theirs. Genes match
  the 19,973 Ensembl IDs of the release vocabulary (version suffixes stripped; symbols
  only via `match_on=symbol`, with ambiguous ones dropped). Vocabulary genes the input
  lacks are fed as `-10` (missing), never as 0. Raw counts become ln(TPM+1) with the
  release gene lengths, summing over vocabulary-matched genes only. The embedding is the
  mean of the observed genes' contextual vectors (768-d).
  - **`input=auto` (default) decides per row** (`recover_counts`), since sources mix
    scales (the single-cell source holds both counts and normalized rows):
    - an integral row is used as counts;
    - a normalized row is converted back to counts. A log row (max <= 30) tries ln(x+1),
      then log2(x+1); a linear one (CPM, CP10K) is used as is. Either is then divided by
      its smallest non-zero value (one count in UMI data).
    - **Labels:** an integral result confirms the guess and is rounded (`log1p->counts`,
      `log2p->counts`, `linear->counts`). Otherwise it stays unrounded and is flagged
      approximate (`...~`, e.g. TPM).
    - **Why this is exact:** ln(TPM+1) divides by the row's own total, so the unknown
      scale does not matter, only the log base.
  - **Flagging:** every conversion prints a `[WARNING] k of n rows ... were converted`
    line. The provenance gets `input_conversion` (counts per label, row names per label),
    so `embed.json` and BulkFormer's reconstruction `metrics.json` record it.
  - `input=counts|cpm|log1p_cpm|tpm|log_tpm|log2_tpm` applies one scale to every row;
    with `counts`, non-count rows are skipped.
  - **Unusable rows** (negative, non-finite, or zero over the vocabulary genes, or not
    counts with `input=counts`) are skipped with a warning instead of crashing. They come
    back as all-NaN rows, which `write_embeddings` leaves out of the file and records in
    `embed.json` (`n_dropped`, `dropped_rows`).
  - Options: `repo` (or
  `$BULKFORMER_REPO`), `model_dir`, `gene_column`, `batch_size` (8), `chunk_rows`,
  `device`, `amp_dtype`. It runs in **BulkFormer's own conda env** (torch_geometric,
  performer_pytorch) plus `anndata` and `pyyaml`. It never imports `cancerfoundation`,
  which is also why `embed_any.py` reads with `anndata`, not scanpy.
- `pca` takes the same `normalize` choices as the model (`--option normalize=...`) but
  defaults to **`cpm_log1p`**, since PCA on unnormalized values is not a fair baseline;
  `normalize=none` keeps the values as stored. Its HVGs come from
  `gene_panel.select_panel` (scanpy `seurat` on the scoring view), so the panel does
  not depend on `normalize`. The old `normalized`/`log1p_only` options are refused.
  It imports `cancerfoundation`, whose package init loads torch, so `check_embed` skips
  the PCA runs where torch does not load.
- **Integration references `scvi` and `harmony`** (`SCVIEmbedder`, `HarmonyEmbedder`):
  methods built to remove a batch effect, given the batch label (`batch_key`, default
  `modality`), which no CancerFoundation model sees when it embeds. They are reference
  rows for the scIB tables, not competitors on equal terms.
  - **Input:** every row back to raw counts (`counts_matrix` -> `recover_counts`, as
    BulkFormer; unusable rows become NaN rows, left out of the file), then HVGs ranked
    across the batches (`select_hvgs`: scanpy `seurat_v3` on counts, needs scikit-misc,
    else `seurat` on log1p CP10K).
  - **scvi:** `fit` trains `scvi.model.SCVI` on the train-subset rows (counts rounded,
    zero-library rows left out); `embed` is the latent mean. A batch not in the fit rows
    is refused. Options `n_hvg` (4000), `n_latent` (30), `n_hidden`, `n_layers`,
    `gene_likelihood`, `max_epochs` (scvi-tools' default), `train_batch_size`,
    `early_stopping`, `accelerator`, `seed`.
  - **harmony:** PCA of log1p CPM (library over all genes) on `n_hvg` (2000) HVGs fitted
    on the train subset, then `harmonypy` on the batch label over ALL rows of the
    `embed` call. Transductive: `embed_splits` corrects test and train-subset rows of
    every modality together. `harmony_correct` accepts both `Z_corr` orientations.
  - Neither imports `cancerfoundation`, so they run in a light conda env (scvi-tools,
    scanpy, scikit-misc, harmonypy, pyyaml; environment `integration_ref` in
    `leiden_s1_baselines_evaluation.yaml`). `embed.json` records `uses_batch_labels`, the
    conversions, and for Harmony `transductive`.
  - In the leiden_s1 evaluations: `scvi_leiden_s1` (20000 train rows per modality) and
    `harmony_leiden_s1`, embedded by the baselines config on the joint test rows, are rows
    of every cross-modality scIB run, the integration summaries and the matched UMAPs
    (baselines). They have no own-panel files, so the bio-only runs leave them out.
- Set `self.genes` to the genes a model actually reads, so its files get a `panel_hash`.
- **Modality.** The obs column `modality` (`--modality-col`) picks the gene-selection
  scheme: one value names the file's modality, several share one panel. Without the
  column, `--modality` (default `sc`) applies to every row.
- **Model input is not normalized by default**, matching training (the store holds the
  source `X`). `--normalize log1p|cpm_log1p|cp10k_log1p` (`embed(normalize=...)`)
  transforms it first, scaling by each row's total over ALL input genes, taken before
  the vocabulary intersection and the panel subset. `embed(normalized=, log1p_only=)`
  still works but is deprecated and mapped onto `normalize`.
- **Panel selection normalizes for itself**, independently of `--normalize`:
  `gene_panel.scoring_view` checks the values (`preprocess.value_scale`: counts, linear
  or log) and gives each scorer what it assumes: CP10K + log1p for single-cell `seurat`
  HVG, raw counts for `seurat_v3` (else it falls back to `seurat`), CPM + log1p for the
  bulk/pseudobulk MAD. Linear values (TPM, CPM) get log1p only; log values are used as
  they are.
- `python -m embed.check_embed` self-checks all three with a fake model (no torch).

### Running all evaluation (`evaluate/run_evaluation.py`)
```bash
sbatch evaluate/run_evaluation.sh                                   # CONFIG=... to pick the config
python -m evaluate.run_evaluation --config evaluate/configs/example_evaluation.yaml --list
python -m evaluate.run_evaluation --config <cfg> [--dry-run] [--preflight-only] [--no-preflight]     [--only TASK[.STEP] ...] [--skip TASK[.STEP] ...] [--from TASK[.STEP]] [--continue-on-error] [--run-dir DIR]
```
One YAML runs any evaluation step of every task, sequentially (tasks in config order,
then their steps). The per-script configs and `.sh` wrappers stay for standalone runs.
- **Pass-through.** The coordinator knows no script option. Per step it merges top
  `shared` < `tasks.<task>.shared` < step `args` < `foreach` values (minus `drop`),
  writes them to a flat YAML and runs `python -m <module> --config <file>`; the script's
  own `parse_with_config` validates them. A new or renamed option is a config edit; a
  new task, step or environment is a new block. Keys that are `_cli.SECTIONS` names are
  refused (they would be ignored).
- **Steps:** `script` (alias, default = the step key; the `SCRIPTS` dict holds the
  section names `umap`, `scib`, `reconstruction`, `geneicl_probe`, ..., the module names,
  and `embed_splits`), or `module` (any python module, passed as CLI flags unless
  `pass_as: config`), `environment`, `args`, `foreach` (cartesian product, one run per
  combination), `drop`, `argv` (raw extra args), `enabled`, `continue_on_error`.
  `--only` also runs steps with `enabled: false` (e.g. the example's `embed` task).
- **Environments** (`environments:`, `default_environment`): `command` (argv up to
  python; the container one is `singularity run ... python -u`) or `setup` (shell
  lines run by bash, then `exec python -u -m ...`), plus `env`. `host` = `python` on
  PATH. The `geneicl` env exports `GENEICL_PYTHON`, which `run_probe` reads.
- **Where it runs.** `run_evaluation.sh` takes ONE allocation (GPU) and starts the
  coordinator on the host in a light env with pyyaml (`CONDA_ENV`, default `bulkFM`); each
  step starts its own environment, so singularity is never nested. The coordinator is
  torch-free.
- **Preflight** (default; `--preflight-only` stops after it): every run is parsed by its
  script's `build_parser()` in its own environment (`evaluate/_preflight.py`), so unknown
  keys, wrong types and bad choices fail before any step runs. Checks a script makes
  after parsing (e.g. "--model or --embedder") still fail at run time.
- **Flagging and records:** a numbered plan, a banner per run (`==== [3/9]
  reconstruction.cancerfoundation (model=x) | env: container` with module, config, log,
  command, start time), an OK / FAILED footer with the duration, and a final summary.
  The first failure stops the rest unless `--continue-on-error`; exit code 1 if any
  failed. Everything goes to `results/_eval_runs/<config stem>_<timestamp>/`
  (`ExperimentLayout.eval_runs_dir`): `config.yaml`, `steps/NN_<task>.<step>[.<k=v>].yaml`,
  `logs/*.log`, `summary.json`. `--dry-run` writes the step configs to a temp dir and
  prints the commands.
- `embed/embed_splits.py` reads `--config` too (section `embed_splits`), so embeddings
  can be a step.
- **`definitions:`** (top level) is never read: it holds YAML anchors (model lists,
  labels) that the tasks reference with aliases.
- **Model labels** (`--row-labels`, config `row_labels:`; `evaluate/_cli.py`
  `add_row_labels_arg`, `load_row_labels`, `display_name`, `row_labels_or_exit`): readable
  model names in the titles, legends, tick labels and table rows of every figure script
  (`plot_umap`, `plot_pca`, `plot_alignment`, `reconstruction_plot`, `scib`,
  `integration`, `geneicl_plot`, `geneicl_transfer`).
  - **Values:** `MODEL=LABEL ...`, a YAML mapping, or a YAML file holding one (a relative
    path resolves from the project root). The shared file is
    `evaluate/configs/model_labels.yaml`; the leiden_s1 and `compare_models` configs point
    `definitions.row_labels` at it, so a name is edited once for every figure.
  - **Rows:** a row without a label keeps its name; `model@mvc` is drawn `<label> (MVC)`
    (another `@tag` as `<label> (tag)`) unless it has its own key; GeneICL `ref:<tag>` is
    `<label or tag> (GeneICL)`. One label may name several models (`pca`,
    `pca_leiden_s1`), but rows drawn in one figure must differ, else the script stops.
  - **Titles:** `plot_umap` / `plot_pca` / `plot_alignment` have a `{label}` field, and
    their default titles use the label.
  - **Data stays by name:** CSVs and parquets keep model names; manifests record the map
    as `row_labels`. Only figure steps take the key (compare and scoring scripts refuse
    it), so it goes in their `args` or a task `shared` of figure steps, never top-level
    `shared`. A step whose `args` is an alias shared with a compare step adds it with a
    merge: `args: {<<: *cmp_main, row_labels: *row_labels}`.
  - `python -m evaluate.check.check_labels` self-checks it offline (pyyaml only).
- **Cross-evaluation figures** (`evaluate/configs/compare_models.yaml`): comparisons over
  the models of several evaluations, built from results already on disk.
  - Reconstruction: `compare` / `reconstruction_plot` with an "all" set (tables) and a
    "focus" set of up to 8 models (line plots).
  - GeneICL: `geneicl_compare` / `geneicl_plot`.
  - Integration: `integration --links-from ... --scib-runs GROUP=...`.
  - Every output has its own `name` (`baselines_vs_alignment*`). A new figure is a new
    step with another name and model list; UMAP and alignment templates are included,
    disabled.
- **`recompute`** (`evaluate/_recompute.py`; a `shared` key, `--recompute/--no-recompute` on
  the coordinator overrides it; dropped for `module:` steps outside `SCRIPTS`). With
  `false`, a per-model result **present at its usual location** is skipped (`[skip]` in the
  log, `[compute]` for what is missing); there is no staleness check, so results made
  before the switch count and a retrained model needs `--recompute` or its results deleted.
  Comparisons are always redone. Every `SCRIPTS` module accepts it; the scripts default to
  `true` (standalone runs as before). What "present" is per script:
  - `embed_splits`: every file it would write plus `embed.json` (the whole call is skipped);
  - `plot_umap` / `plot_pca` / `plot_alignment`: each model's `.png`;
  - `run_reconstruction`: `metrics.json` + `entries.parquet`; `mask_plan`: the plan file;
  - `geneicl_embed`: each dataset's `.npz` (no identity refusal); `geneicl_probe`:
    `run.json` + the probe CSVs;
  - `integration`: a model already in the analysis's own `links.csv` keeps its rows (manifest
    `links_reused`); the summary, figure and scIB columns are rebuilt;
  - `scib_benchmark`: a model already a row of the run's `scib.csv` keeps its raw metrics;
    only the others go through the Benchmarker (on the same row selection, which still
    loads every model), then `scib_plot.merge_results` rebuilds the aggregates (mean per
    metric type, Total = 0.4 batch + 0.6 bio), `scib_minmax.csv` and the figures over all
    rows. The stored aggregates are re-derived first (`check_aggregates`, else stop), and a
    changed row count (`meta.json` `n_rows`) is warned about. `meta.json` lists `computed`
    and `reused`.
  - comparison scripts (`compare`, `reconstruction_plot`, `geneicl_compare`,
    `geneicl_plot`) accept the key and say they are always redone.

  The leiden_s1 configs set `recompute: false`, so adding a model to their lists computes
  only that model. `python -m evaluate.check.check_recompute` self-checks the helpers and
  the scIB merge offline.
- `python -m evaluate.check.check_run_evaluation` self-checks it offline (fake steps).

### Representation figures (new `evaluate/`)
```bash
python -m evaluate.representation.plot_umap --models m1 pca --modality sc \
    --filter tissue_general=lung --subsample 20000 --stratify-by tissue_general --color tissue_general
python -m evaluate.representation.plot_alignment --models m1 --per-modality sc=5000 --connect-pairs
python -m evaluate.representation.plot_umap --config evaluate/representation/configs/example_umap_config.yaml
python -m evaluate.representation.plot_pca --models m1 pca --modality bulk --already-pca pca [--components 1 2]
```
Filtering happens before subsampling. Each figure is saved with a `.parquet` of coordinates
plus obs. `plot_alignment` fits ONE UMAP over all modalities and refuses files whose
`panel_hash` differ (`--allow-mixed-panels` overrides).
- **Cell means** (`plot_alignment --cell-means --link-col pseudobulk_id|paired
  [--min-cells 5]`): one star per link key, the mean embedding of its single cells.
  - It is taken over every loaded cell before the subsample and fitted with the UMAP
    (modality `cell_mean`), so it sits where `integration.py` measures it.
  - A segment joins each star to its key's pseudobulk.
  - With `--connect-pairs`, each bulk point is joined to its pair's pseudobulk, so
    `--link-col paired --paired-only` draws the chain cells mean -> pseudobulk -> bulk
    (`alignment_test_paired.png`).
  - **Link styles** (`render.LINK_STYLES`; `link_segments` / `pair_segments` return
    segments by kind): same color, cells mean - pseudobulk solid, pseudobulk - bulk
    dashed (cells - bulk dotted without `--cell-means`), with a "Links" legend.
  - **`--zoom MOD ...`** (config `zoom: [bulk, pseudobulk]`, on both leiden_s1 paired
    steps): a second figure `<stem>_zoom.{png,parquet}` with the same rows of those
    modalities (`cell_mean` for the stars) and a UMAP **refitted on them alone**. A crop
    would not help where the full layout collapses bulk and pseudobulk into one island;
    the refit resolves it, but its coordinates are its own (the title says so).
    `--zoom-mode refit|exact` (both = one figure each): `refit` (default) is that UMAP;
    `exact` keeps the full figure's coordinates with the axes fitted to those rows (a
    true zoom, `<stem>_zoom_exact`), comparable with the full figure but unable to spread
    points the full layout packed together.
    `--zoom-title` sets the titles: one template, or `MODE=TITLE` per mode (a mapping in
    YAML); fields of `--title` for the zoomed rows plus `{zoom}`, `{zoom_mode}`, `{title}`.
  - `--row-labels` (see "Model labels") fills the `{label}` title field; `--tag NAME` appends
    `_<NAME>` to the file names so a figure with other settings does not replace an
    evaluation's own. `compare_models.yaml` task `paired_umaps` uses both (bulk only, sc
    only, + aggregation InfoNCE, + CDD; files `alignment_test_paired_compare[_zoom|_zoom_exact]`, both zoom modes).
- **Pseudobulks with their cells** (`plot_alignment --pb-cells`): sample identity at the
  pseudobulk level, the figure counterpart of the integration `pb_cells` edge.
  - **Contents:** `--pb-tissues` tissues (6), each with `--pb-per-tissue` pseudobulks (4)
    that have at least `--pb-min-cells` cells (10, after `--filter`). Each pseudobulk
    comes with up to `--cells-per-pb` of its own cells (50) and its star.
  - **The star** is the mean of ALL its cells in the file, as the metric measures it, and
    is joined to its pseudobulk.
  - **UMAP and panels:** one UMAP over those rows only, colored by `--link-col`
    (`pseudobulk_id`) and tissue (`--pb-label-key`), with the `paired` marker style.
  - **Selection** (`select_pb_cells`, pandas only): tissues with the most eligible
    pseudobulks first. Pseudobulks without a tissue (unknown, `paired`) are never chosen.
    The choice depends only on obs and `--seed`, so every model shows the same rows.
  - **Output:** `alignment_<part>_pb_cells[_<tag>].{png,parquet}` plus `.selection.json`.
  - **Refused** when a file lacks the link column (run `embed.restore_obs`) or when no
    tissue qualifies.
- **Matched modalities** (`plot_alignment --match-labels [--match-key COL] [--match-cap N]`):
  per label (default the first `--stratify-by`, `tissue_general`), the same number of rows
  from every modality, the smallest count, drawn with `--seed` by
  `utils.sampling.match_label_rows`. The matched scIB runs use that function in the same
  pooling order, so with the same `--filter`, modalities (in the same order) and seed the
  figure shows the rows its scIB table scored (up to the few rows scIB drops because not
  every model embedded them). It replaces the per-modality subsample (`--per-modality`,
  `--stratify-mode`, `--unknown-frac`, `--cap-labels` are not used) and is refused with
  `--paired-only` / `--pb-cells`. Output `alignment_<part>_<mods>_matched[_<filter>]`. Both
  leiden_s1 evaluations have a step `alignment_matched` (pairs and all three, curated
  tissues; the baselines one adds `alignment_matched_bulk_pb` with BulkFormer).
- **PCA** (`plot_pca.py`, `plot_pca.sh`, config block `pca:`): the same inputs, filter,
  subsample, colours, titles and labels as `plot_umap`, but a PCA (centred, not scaled)
  fitted on the plotted rows, drawing `--components` (default PC1 vs PC2) with the
  explained variance on the axes. `--already-pca` says the embedding already holds PCs
  (the `pca` model, an `X_pca`), so the chosen columns are plotted as stored: bare = every
  input, with names = only those models (`already_pca: [pca]` in YAML). A precomputed
  `X_pca` from `--input` shows its variance when `uns['pca']['variance_ratio']` exists.
  Outputs `pca_<modality>_<part>[_<filter>][_pc<a>-<b>].{png,parquet,json}`, the parquet
  with `pc<a>`/`pc<b>` columns and the json with the variance ratios. Title fields are
  `plot_umap`'s plus `{pcs}`.
- **Titles**: `--title` is a format string. `plot_umap` fields: `{model}`, `{modality}`,
  `{modality_name}`, `{part}`, `{filter}`. `plot_alignment` fields: `{model}`, `{part}`,
  `{modalities}`, `{counts}`, `{filter}`. An unknown field is an error, and without
  `--title` the automatic title is used.
- **Labels**: `--labels tissue_general=Tissue ...` (a mapping in YAML, usually top-level so
  both scripts share it) renames obs columns in panel and legend titles, including the
  modality legend. Category values and the saved parquet keep the raw names.
- **Markers** (`render.SINGLE_STYLE` / `JOINT_STYLE`, picked by how many modalities a figure
  holds):
  - one modality (`plot_umap`, `plot_pca`): circles, pseudobulk a little larger;
  - several (`plot_alignment`): circle = single cell, square = bulk, triangle =
    pseudobulk, at about equal size, and the star for cell means.
  - Colored by modality: single cell blue, bulk red, pseudobulk green
    (`MODALITY_COLORS`). Other panels keep the shapes, and a gray shape legend explains
    them.
  - Draw order: single cells, then pseudobulk, then bulk, cell means on top
    (`DRAW_ORDER`). `plot_alignment --draw-order bulk pseudobulk` (config `draw_order:`;
    `render.resolve_draw_order`) reorders the listed modalities within their slots, here
    putting pseudobulk over bulk. File names do not change, so combine it with `--tag`.
    `evaluate/configs/poster_evaluation.yaml` uses it (all-row and matched alignment UMAPs
    tagged `poster*`, scIB runs `poster_<set>` plus own-panel bio runs, all without cLISI /
    iLISI, and a summary with chosen scIB columns, from embeddings on disk).
  - `plot_alignment --paired-only` colors by pair only, unless `--color` is given. It uses
    `PAIRED_STYLE`: bulk and pseudobulk larger than the cells, with a bold black edge
    (`draw_umap_panels(marker_style=...)` sets the table explicitly).
- **Legends** (`render.draw_umap_panels`, shared by UMAP, PCA and alignment): a categorical
  panel always gets its legend, however many categories it has (single-cell
  `tissue_general` has more than 60, which used to drop it). The legend wraps every 30
  entries and sits in its own column, sized to it, so it never runs into the next panel.
  `--max-legend-entries N` (`max_legend_entries:`) lists the N most frequent categories
  plus a "+K more" line. A numeric column with more than 20 values gets a color bar and
  a `[note]` in the log instead (e.g. tissue stored as codes).
- **Joint colors** (`render.PaletteRegistry`, `--palette joint`, the default of
  `plot_umap`, `plot_pca`, `plot_alignment`): a category has the same color in every
  figure, model, run and config.
  - **Storage:** one append-only file per obs column,
    `results/representation/_palettes/<column>.json` (`ExperimentLayout.palettes_dir`). A
    new category takes the next free color of a fixed sequence (`palette_color`: 54 tab20 /
    tab20b / tab20c colors, dark shades first, then stable per-index hues), so stored colors
    never change. Writes are atomic under a `.lock` file, so parallel jobs keep each other's
    entries.
  - **Order:** the first figure that meets a category stores it (new ones in natural
    order). `python -m evaluate.representation.palette seed --column C --h5ad ...` registers
    every category of some files first; `palette show` prints the colors and writes a
    swatch `_palettes/<column>.png`. Deleting a json starts that column over.
  - **Exceptions:** unknown labels are never stored (mid grey when drawn, faded grey when
    skipped); the modality column keeps `MODALITY_COLORS`; numeric columns keep viridis.
    `--palette-file YAML` (`{column: {category: color}}`) pins colors, wins over the
    stored ones and is never written. `--palette local` gives the per-figure colors of
    before (each figure numbers its own categories).
  - Without the experiments root on the machine (`--input` on a laptop) the colors are
    joint within the call only, with a note.
- **Figures combined from several panels** (`render.add_color_args`, the same three
  scripts):
  - `--no-legend` (`no_legend: true`): no category legend, colour bar, modality inset or
    links legend, and no legend column. Files get `_nolegend`
    (`umap_bulk_test_nolegend.png`), so they never replace the legend version.
  - `--legend-only` (`legend_only: true`; refused with `--no-legend`): no UMAP or PCA is
    fitted. The call loads and selects the rows exactly as for the figure (filters,
    subsample, alignment modes, pair highlighting) for every listed model, and draws one
    wide legend per `--color` key of their union, in several rows (`--legend-columns N`,
    default up to 6; entries read left to right). When the rows hold several modalities, a
    second row gives the marker shapes.
  - **Output:** `results/representation/_legends/<name>/legend_<key>.{png,pdf}` plus
    `manifest.json` (`"models"`, so `rename_model` rewrites it; the keys and categories
    drawn). `--legend-name` (default `umap_<modality>_<part>[_<filter>]`, `pca_...`,
    `alignment_<part><mode>[_<filter>][_<tag>]`); with `--input`, next to the output.
  - `compare_models.yaml` has the disabled template pair `umap_bulk_pb_selected_nolegend`
    / `umap_bulk_pb_selected_legend`.

**Config files** (`evaluate/_cli.py`, shared by every evaluate script): top-level keys are
shared, and a block named after the script's section applies to that script only
(`umap`, `pca`, `alignment`, `mask_plan`, `reconstruction`, `compare`, `reconstruction_plot`,
`scib`, `geneicl_embed`,
`geneicl_probe`, `geneicl_compare`, `geneicl_plot`, `embed_splits`). Unknown keys are
errors, so keep only options every reader has at the top level (usually `root`). Mappings
(`labels`, `condition`) may be YAML dicts or `KEY=VALUE` lists.

### Reconstruction (`evaluate/reconstruction/`)
```bash
# 1. a model-independent mask plan -> data/<mod>/splits/<split>/masks/<part>_<name>.npz
python -m evaluate.reconstruction.mask_plan --modality bulk --split leiden_s0 --part test --name r25 \
    --mask-ratio 0.25 --seq-len 1200 --n-samples 2000 [--gene-universe genes.txt] [--zero-fraction 0.4]     [--no-overwrite]   # an existing plan of the name is replaced by default
# 2. score models on it -> results/reconstruction/<name>/<plan>/
python -m evaluate.reconstruction.run_reconstruction --model unified_v1 --plan bulk:leiden_s0:test:r25 [--head mvc]   # mvc -> row unified_v1@mvc
python -m evaluate.reconstruction.run_reconstruction --reconstructor bulkformer --name bulkformer \
    --plan bulk:leiden_s0:test:r25 --option repo=/path gene_column=gene_id [--context plan]
# 3. compare on the entries all of them scored -> results/reconstruction/_compare/<plan>/<name>/
python -m evaluate.reconstruction.compare --models unified_v1 bulkformer --plan bulk:leiden_s0:test:r25
# 4. figures -> results/reconstruction/_plots/<plan>/<name>/<group>/
python -m evaluate.reconstruction.plot_reconstruction --plan bulk:leiden_s0:test:r25 --name cf_vs_bf \
    [--models unified_v1 bulkformer] [--plots mae_by_bin metrics_table] [--baselines] [--list]
```
- **The plan fixes the masked entries for every model.** Per sample it draws `seq_len - 1`
  genes, uniformly or with `--zero-fraction` zeros, and masks `int((seq_len-1)*mask_ratio)`
  of them, as in "both" training. The rest are CancerFoundation's context. Restrict the
  genes with `--gene-universe` (e.g. the CF ∩ BulkFormer vocabularies) so no model drops
  entries. Dropped entries are counted in `metrics.json`.
- **CancerFoundation (space `bins`).**
  - **Targets:** bins of the full sample. Each row is binned over all its vocabulary genes
    before any gene is chosen, as in training; ties are seeded.
  - **Binning method:** targets are binned with the model's `binning_method`; with
    `midrank` there are no ties, so `target_lo == target_hi` and the tie-aware metrics equal
    the plain ones.
  - **Tied bins:** when quantile edges repeat, `binning` gives a value on them a random
    bin among several equally correct ones. `bin_tie_range` records that range per entry
    (`target_lo`, `target_hi` in `entries.parquet`), and `metrics.native` adds tie-aware
    `mae_tie`, `mse_tie`, `mae_nonzero_target_tie`, `acc_exact_tie` and `acc_within1_tie`,
    where the error is the distance to the nearest correct bin. The raw metrics stay. Runs
    made before this have no ranges; rerun `run_reconstruction` to get them.
  - **Tied bins in correlations:** with those ranges, the correlation metrics (per-sample
    Pearson / Spearman, non-zero, global Spearman) and `rank_mae_by_target` use the range
    midpoint `(target_lo + target_hi) / 2` as the target (`metrics.correlation_target`), so
    genes with the same raw value tie instead of being ordered by the random bin, as they
    would for a continuous target (BulkFormer). Flagged as `tie_midpoint_target` in every
    space-free result (metrics.json, compare's table.csv, the plot CSVs), as
    `tie_midpoint_models` in the plot manifest, and in the figure footnotes.
  - **Generative models:** context in the perception stream and masked genes as gen tokens,
    the training layout. Gen tokens see only the context and themselves, so many masked
    genes in one pass is exact.
  - **Perception-only models:** `mask_value` in one sequence.
  - **Conditions:** passed whenever the model has them. Modality uses the fixed
    model-facing codes (bulk 0, sc 1, pseudobulk 2); the rest go through the training
    store's `mapping.json` (`--mapping`, `--condition COL=VALUE`).
  - **Decoding:** mse as is (×`n_bins` if normalised); ordinal CE
    `sum(sigmoid(logits[1:]))`, which fixes the legacy off-by-one; CORN
    `sum(cumprod(sigmoid))`. zinb is refused.
- **BulkFormer (space `ln_tpm1`):** its imputation mode. It reuses `BulkFormerEmbedder`'s
  loading and preprocessing, computes ln(TPM+1) targets from the full sample, and sets the
  masked genes to -10.
  - **Mixed scales:** with `input=auto`, normalized rows (e.g. part of the single-cell
    test set) are converted back to counts per row.
  - **Flags:** `metrics.json["input_conversion"]` gives the samples per label, and
    `per_sample.csv` has an `input_conversion` column.
  - **Unusable rows** get no targets and count in `n_dropped`. `--context full` (default) leaves every other gene visible;
  `--context plan` hides all but the plan's context genes, for an equal-context comparison.
- **New models**: subclass `Reconstructor`, `@register("<name>")`, implement `predict`
  returning the full target matrix (NaN = unknown) plus `row`/`gene`/`pred` of the masked
  entries, and name the target `space`.
- **Heads and rows.** A CancerFoundation model can be scored with either decoder:
  - `--head gen` (default) is the expression decoder. It predicts a masked gene from its
    own output token, which sees the context genes, so it does not need CLS.
  - `--head mvc` is the MVC decoder. It predicts from the CLS cell embedding and the gene
    identity, so it measures what the embedding itself holds.

  An MVC run is written to `<model>/<plan>_mvc/`, beside the gen run (`run_subdir`), and
  `metrics.json` records `head`; runs without it count as gen. `compare` and
  `plot_reconstruction` take a run as a row, `model` or `model@mvc` (`parse_row`,
  `run_dir`), and check the head the run recorded. Their manifests keep plain model names
  in `"models"` and the row labels in `"rows"`. `rename_model` rewrites `"rows"` entries
  by their model part (`OLD@mvc` -> `NEW@mvc`). A row label is never stored anywhere else,
  since it would not be renamed.
- **Context gain** (`metrics.context_gain`): `spearman_gain`, `spearman_nonzero_gain` and
  `auroc_zero_gain` are the row's metric minus that of its own `gene_mean` baseline, on the
  entries both predicted. They appear in `compare`'s `table.csv` and in the
  `space_free_table` (n/a for baseline rows). A gain near 0 means the row ranks a sample's
  masked genes no better than each gene's usual level: it learned gene identity, not the
  sample.
- **Line plots take any number of rows**: the first 8 models get the `SERIES` palette, the
  next ones `EXTRA_SERIES` and then evenly spaced hues (`_plot_style.series_colors`), never
  grey (grey marks the baselines). Past ~10 curves a plot gets hard to read, so splitting
  (tables for all rows, line plots per head, as `evaluate/configs/sc_pretrain_evaluation.yaml`
  does) is still an option, not a requirement.
- **Metrics** (`metrics.py`), each also for two baselines on the same entries (`gene_mean`
  over the plan's unmasked samples, `sample_mean` over the sample's context):
  - **native:** mse and mae (also split by zero / non-zero target); for bins, exact and
    ±1-bin accuracy; MAE by true bin or by decile;
  - **space-free:** per-sample Pearson / Spearman (also non-zero only), zero-vs-non-zero
    AUROC and the global Spearman. Only these are compared across spaces in `compare.py`.

  `entries.parquet` keeps every scored entry, so new metrics need no rerun.
- **Figures** (`plot_reconstruction.py`): `--name` (required; `name:` in the
  `reconstruction_plot` block) names the comparison, written to
  `results/reconstruction/_plots/<plan>/<name>/`, so one plan can hold several
  comparisons of different models. No `--models` means every model with results on the
  plan. Rerunning a name overwrites its figures.
  - **Groups:** models are grouped by space, and bins models also by `n_bins` and binning
    method (`bins51`, `bins51_midrank`, `ln_tpm1`; `metrics.space_group`, also used by
    `compare.py`, which leaves native metrics out across groups); each group is compared on the entries all its models scored. With two or
    more models, the group `all` holds every model on their shared entries.
  - **Per space group:** `mae_by_bin` (bins: MAE by true bin, tie-aware when the runs have
    ranges, `--bin-width`), `mae_by_target` (other spaces: zeros, then quantiles of the
    non-zero targets) and `metrics_table` (MAE, accuracy for bins, Pearson, Spearman, plus
    zero AUROC outside bins; top `--highlight-top` per column shaded, see "Metric tables").
  - **Cross-space (`all`):** `space_free_table`, `per_sample_spearman` and
    `rank_mae_by_target` (per-sample percentile ranks, mean rank error by target decile).
    These never show baselines; `--baselines` adds them to the per-space plots only.
  - **Baselines:** one `baseline: gene mean` and one `baseline: sample mean` row per space
    group (grey dashed / dotted lines), not one per model: on one plan the models of a group
    share their targets, so their stored baselines agree. They come from the group's first
    model; if another model's differ (e.g. another vocabulary), the figures and the manifest
    (`baseline_source`, `notes`) say so.
  - **Extending:** add a plot with a `compute` and a `draw` function plus a `PlotSpec` in
    `PLOTS`, and give a new space its own columns in `TABLE_COLUMNS` (else `"*"`). Every
    plot also writes its numbers as `<plot>.csv`.
  - The styling (palette, metric table) is shared with `plot_benchmark` through
    `evaluate/_plot_style.py`.
- **Environments:** CF runs in the container (`run_reconstruction.sh`, GPU); BulkFormer in
  its own env; `mask_plan.py`, `compare.py` and `plot_reconstruction.py` (CPU,
  `plot_reconstruction.sh`) anywhere with pandas and pyarrow.

### Integration: scIB (`evaluate/integration/`, was `evaluate/alignment/`)
```bash
python -m evaluate.integration.scib_benchmark --name tissue_s0_test --models m1 m2 bulkformer \
    --pre-integrated pca --modalities bulk pseudobulk --per-modality bulk=all pseudobulk=all \
    --label-key tissue_general [--kbet] [--leiden] [--dry-run] [--row-labels m1="CF unified" ...]
# redraw the results table from the saved CSVs (new labels, no rerun; needs only plottable)
python -m evaluate.integration.scib_benchmark --name tissue_s0_test --plot-only --row-labels m1="CF unified"
./evaluate/integration/scib_benchmark.sh          # bulkFM conda env (scib_metrics is not in the container)
```
- **Rows:** only the rows every model embedded are kept (row names `<modality>:<obs name>`).
  `--filter` runs first, then a label-stratified per-modality subsample, once for all
  models.
- **Batch and label:** batch is `--batch-key` (default `modality`), label is
  `--label-key`; NaN labels become `unknown`.
- **Benchmarker metrics:**
  - **bio:** isolated labels, silhouette, cLISI, k-means NMI/ARI, plus Leiden with
    `--leiden`;
  - **batch:** BRAS, iLISI, graph connectivity, plus kBET with `--kbet`;
  - **PCR comparison:** only with `--pre-integrated <model>` (normally `pca`), the
    reference. Listed under `--models` too, it is also a row (the unintegrated baseline,
    as in scIB tables), as the leiden_s1 configs do. The embedding files hold no X, so without a reference
    the first model stands in for Benchmarker's PCA and PCR is off.
- **Pre-flight:** the label x batch crosstab and how many labels BRAS/kBET can use (both
  batches, ≥ `--min-label-cells`). Fewer than 2 is warned about: rank on iLISI then.
- **Shared labels** (`--shared-labels`, config `shared_labels: true`): after `--filter`,
  only labels every modality of the run has are kept. A tissue one modality lacks stays
  apart rightly, but the label-free iLISI and PCR count that as a batch effect. BRAS and
  kBET skip such labels anyway. Isolated labels is off then, since every label would be
  "isolated". `meta.json` lists `dropped_labels`. The leiden_s1 batch runs use it; the
  bio-only runs keep every tissue.
- **Matched modalities** (`--match-labels`, config `match_labels: true`; `--match-cap N`):
  after `--filter` and `--shared-labels`, each label gets the same number of rows from
  every modality of the run: the smallest count (at most N), drawn with `--seed`
  (`scib_benchmark.matched_rows`). Otherwise the larger modality (bulk is about 9x
  pseudobulk in leiden_s1) fills the kNN neighborhoods and per-label silhouettes, and iLISI,
  graph connectivity, kBET, PCR and BRAS mostly describe it. It replaces `--per-modality`
  (a quota with it is refused) and is refused with `--bio-only`. `meta.json` records
  `matched_per_label`. Every leiden_s1 cross-modality run (`*_bulk_pb`, `*_sc_pb`,
  `*_sc_bulk`, `*_all`) uses it; the bio-only runs do not.
- **Stored results and the row selection:** with `recompute: false`, a stored `scib.csv`
  whose `meta.json` used another row selection (modalities, part, variant, keys, filter,
  shared labels, matching, quotas, seed; `selection_changes`) is not merged: every model is
  recomputed, since the stored rows were scored on other rows.
- **Bio conservation only** (`--bio-only`, config `bio_only: true`): the batch-correction
  group is off (`batch_correction_metrics=None`), so a single modality is accepted
  (several are pooled); without the flag one modality is refused. The table has a "Bio
  conservation" score and no "Total". `--kbet` and `--pre-integrated` are refused with
  it; list `pca` under `--models` to show it as a baseline row.
- **Skipping metrics** (`--skip-metrics`, config `skip_metrics:`): `isolated_labels`,
  `silhouette_label`, `clisi`, `nmi_ari_kmeans`, `bras`, `ilisi`, `graph_connectivity` are not
  computed (`metric_flags`); the Bio / Batch aggregates are the means of the rest. A group
  left with no metric is refused. `meta.json` records `skip_metrics`. With `recompute: false`,
  the stored `scib.csv` decides (`align_stored_metrics`, not meta.json): its rows are reused
  minus the columns of skipped metrics (aggregates rebuilt on merge); a metric computed now
  that the stored table lacks has every model recomputed.
- **`n_jobs` is 1** by default (`--n-jobs`), and every config sets 1.
- **XLA autotuning off by default.** scib_metrics' JAX stalled for minutes per metric on the
  GPU nodes while XLA autotuned kernels ("Very slow compile?"). `--xla_gpu_autotune_level=0`
  is added to `XLA_FLAGS` unless a level is set there or `--xla-autotune` is given; the
  effective flags are in `meta.json` (`xla_flags`).
- **Outputs** in `results/scib_benchmark/<name>/`: `scib.csv`
  (`get_results(min_max_scale=False, clean_names=True)`, with the Metric Type row),
  `scib_minmax.csv`, `label_batch.csv`, `meta.json` (keys, counts, panel hashes) and
  `manifest.json` with `"models"`, `"row_labels"` and `"figures"`.
- **Results table figure** (`scib_plot.py`): the classical scIB table (scib_metrics'
  `plot_results_table`, redrawn from the CSVs), rows sorted by Total, as
  `scib_results.{png,pdf,svg}` (raw) and `scib_results_minmax.*` (min-max scaled);
  `--plot-formats` picks the formats. `--row-labels` (see "Model labels") names the rows;
  the CSVs keep the model names, and labels must be unique. A failed figure only
  warns, since the CSVs are the result.

### Integration: cross-level links (`evaluate/integration/integration.py`)
```bash
python -m evaluate.integration.integration --name leiden_s1 --models m1 m2 pca_leiden_s1 \
    --scib-runs leiden_s1_sc_pb leiden_s1_sc_bulk leiden_s1_bulk_pb leiden_s1_all \
    [--label-filter tissue_label_source=cellxgene,archs4] [--min-cells 5] [--row-labels m1="CF" ...]
```
- **Why not only scIB.** scIB measures label-level integration: within a tissue, do the
  modalities mix? It never sees which rows belong together, so a model that maps every
  sample of a tissue to one point scores perfectly there. This script measures the
  sample-level correspondence of the linked split. Torch-free (numpy, pandas).
- **Links** (`utils.sampling.link_keys`): `pseudobulk_id` joins a pseudobulk to its
  cells; `paired` joins a bulk sample, its pseudobulk(s) and their cells. Each level gives
  one vector per key, the mean `X_emb` of its rows. Cell means need `--min-cells` cells
  and come from the joint-panel `sc_<part>.h5ad`, so a subsampled file gives a mean over
  the cells it holds (the same cells for every model). `coverage.csv` reports keys and
  cells per key.
- **Edges:** `pb_cells` (cells mean <-> pseudobulk), `pair_cells_pb`, `pair_pb_bulk` and
  `pair_cells_bulk`. Each is computed in both directions (`links.csv`) and averaged in
  the summary.
- **Metrics** (cosine):
  - `top1`: the own partner is the nearest;
  - `rank`: the partner's normalized rank among all candidates (0 = nearest, 0.5 =
    chance, ties count half);
  - `rank_tissue`: the same among candidates of the key's tissue only, i.e. sample
    identity beyond tissue. Useful for `pb_cells`, where a tissue-only model already gets
    a low `rank`. Pairs carry no curated tissue (their cells and pseudobulks are labelled
    `paired`), so the pair columns of the table use `rank`; `rank_tissue` stays in the
    CSVs.
- **Tissue of a key:** the most common label among its rows that pass `--label-filter`
  (curated labels), looked up in the pseudobulk, then the cells, then the bulk rows.
  - A pair whose bulk row `curate` left `unknown` keeps its tissue. That is why the
    evaluation step drops the scIB task's row `filter`: the filter only decides which
    labels count.
  - Embeddings made before `curate` have no `tissue_label_source`; their labels are used
    unfiltered, with a warning.
- **Summary** (`--scib-runs`; `scib` itself is a config section name): reads the
  aggregates of each `results/scib_benchmark/<name>/scib.csv`.
  - The figure is ONE table (`_plot_style.draw_metric_table`):
    - *Pseudobulk vs its cells*: top-1, rank, rank in tissue;
    - *Pairs: rank*: pb→bulk top-1, then the rank of cells→pb, pb→bulk and cells→bulk;
    - *scIB batch*: one column per run, headed by its modalities;
    - *scIB bio*: the run with the most modalities.
  - A model without a modality (BulkFormer has no cells) or outside a scIB run (the
    pre-integrated PCA) shows n/a.
  - **A link column missing from an embedding's obs** makes its edges n/a.
    - It prints `[warn] <modality>: no '<col>' column ...`, pointing to `embed.restore_obs`.
    - It is recorded in the manifest (`missing_link_columns`).
    - An edge n/a for every model is named in the figure footnote, since its columns drop
      out of the table.
  - **Chosen columns** (`--columns`, config `columns:`): the figure's columns in order, each a
    link column key (`integration.LINK_COLS`, e.g. `pb_cells_rank`) or
    `RUN:batch|bio|total[=HEADER]` for a `--scib-runs` group (header = its modalities unless
    given). Without it, the default above. `summary.csv` keeps every column; the manifest
    records `columns`. Bad specs stop the run before anything loads.
  - Shading: `--highlight-top` (see "Metric tables" below).
  - **From saved results only** (`--links-from NAME ...`): the link metrics are read from
    earlier analyses' `links.csv`, with no embedding read. Each model's rows come from the
    first analysis that has it. **Grouped scIB runs** (`--scib-runs GROUP=RUN1,RUN2`) merge
    runs made over different model sets into one column group. Each model takes its values
    from the first run listing it, and the log warns when models in several runs differ
    or the runs kept different row counts. The manifest records `links_from` and
    `scib_runs`.
- **Outputs** in `results/integration/<name>/`: `links.csv`, `coverage.csv`, `summary.csv`,
  `manifest.json` (`"models"`, `"row_labels"`, the scIB runs), `integration.{png,pdf}`.

**Metric tables** (`_plot_style.draw_metric_table`: GeneICL `summary_table`, reconstruction
`metrics_table` / `space_free_table`, the integration summary). In each column the top
`--highlight-top` values (config `highlight_top`, default 2; 0 = none) are shaded, the 1st
darkest, opacity `(k - place + 1) / k`; the best is bold. Places use competition ranking
(`top_ranks`: ties share a place and the next is skipped, 1, 1, 3), count columns are never
shaded, and the footnote (`highlight_note`) and the manifest (`highlight_top`) state k. Only
the figures change, so applying it means rerunning the plot steps, not the analyses. The
scIB results table (`scib_plot.py`) is drawn by scib_metrics and is not affected.
  Config section `integration:`; run in the bulkFM env (`environment: host`).

### GeneICL benchmark (`evaluate/geneicl/`)
The frozen bulk benchmark of GeneICL (52 tasks: 27 classification + 25 regression over 32
datasets, `<GeneICL>/eval/data/benchmark/`; `--suite non_benchmark` for its 6 monitor
tasks) as a downstream task. A GeneICL checkout must be on the machine: `--geneicl-repo`,
else `$GENEICL_REPO`, else `../GeneICL` next to this repo. It is only read, never edited.
Its task files are named `<dataset>::<task>.npz`, which Windows cannot check out, so it
runs on Linux. `git lfs pull` fetches the data.
```bash
# 1. embed every dataset (bionemo container, GPU) -> embeddings/<model>/geneicl_<suite>/<dataset>.npz
python -m evaluate.geneicl.embed_suite --model unified_v1 [--datasets GSE107422 ...]
python -m evaluate.geneicl.embed_suite --embedder pca          # any embed_any embedder
# 2. GeneICL's probe (GeneICL eval env) -> results/geneicl_<suite>/<model>/probe_*
python -m evaluate.geneicl.run_probe --model unified_v1 --geneicl-python <env>/bin/python [--resume]
# 3. compare on the shared tasks -> results/geneicl_<suite>/_compare/<name>/
python -m evaluate.geneicl.compare --models unified_v1 pca --reference scfoundation en --name main
# 4. figures -> results/geneicl_<suite>/_plots/<name>/
python -m evaluate.geneicl.plot_benchmark --name main [--models unified_v1 pca] [--plots summary_table heatmaps]
```
- **Embedding.** GeneICL datasets are log1p-CPM over gene symbols and are embedded as
  stored (`--normalize` off): binning is per-row quantiles, so a monotone transform
  changes nothing, and panel selection normalizes for itself. The panel is fitted per
  dataset on all of its rows, label-free, as GeneICL's own FM extractors do (`--modality
  bulk` by default). `--gene-ids auto` renames symbols to Ensembl IDs
  (`gene_mappings/symbol_to_ensembl.json`, first symbol per ID) when that overlaps the
  model vocabulary more. `pca` defaults to `normalize=none` here. Each `.npz` holds `emb`
  + `obs_names`, GeneICL's `emb_dir` format, and `embed.json` records the panel per
  dataset. Every dataset is re-embedded by default (`--overwrite`); with `--no-overwrite`
  existing files are skipped and a directory made by another checkpoint or embedder is
  refused. Non-finite rows stop the run, because the probe's imputer would hide them.
- **Probe.** `run_probe.py` is torch-free. It runs `_probe_shim.py` with the GeneICL env's
  python (`--geneicl-python`, `$GENEICL_PYTHON`). The shim imports GeneICL's
  `benchmark.py`, adds the probe key to its hard-coded `EMB_MODELS` and calls its `main`
  with `HYDRA_MAIN_MODULE=__main__` (otherwise Hydra looks for a config package). The CV
  (5 folds, patient-grouped when a task has `group`, seed 42), the PCA-95% + untuned
  elastic net / EN-logistic probe, the metrics and the files are GeneICL's own, so the
  numbers line up with the FM rows of the GeneICL paper. The CSVs' `model` column is the
  probe key (`cancerfoundation`, or `cf_<embedder>`), never the model name, so a rename
  only moves directories. `--datasets` scores a subset through a filtered copy of the
  index (`_suite_subset/`; the probe reads no `datasets/` in embedding mode). `run.json`
  records the GeneICL commit, the key, the probe and the panel hashes.
- **The default probe flattens models.** Its elastic net has a fixed penalty (alpha 1 on
  unscaled targets, C 1), so on low-variance targets (CCLE IC50 x10, GTEx telomere length,
  TARGET MRD) every embedding predicts a constant: R2 about 0, Spearman NaN. StandardScaler +
  PCA-95% also gives near-silent embedding dimensions the weight of informative ones. On
  the local suite, one set of 50 gene PCs scored R2 0.00 or up to 0.35 on CCLE depending only on
  its rotation, and padding it with low-variance noise dimensions dropped AUROC from 0.66 to 0.56.
- **`run_probe --probe tuned`**: `_probe_shim.py` (env `CF_PROBE_TUNED=1`) also puts the key
  in `benchmark.py`'s `CLASSICAL`, so its own tuned path runs on the embeddings (50-candidate
  random search, inner 5-fold CV, PCA-90%), on the same outer folds. That is the protocol of
  `ref:en` (tuned EN on genes). Results go to the run tag `tuned`
  (`<model>/tuned/`, row `<model>@tuned`, labelled `<label> (tuned)`). Steps
  `geneicl_probe_tuned` / `geneicl_compare_tuned` / `geneicl_plot_tuned` in both leiden_s1
  configs (the alignment one reads `unified_baseline@tuned` and `pca@tuned` from the baselines
  one), and `geneicl_*_vs_unified_tuned` in `compare_models.yaml`. `plot_benchmark --models`
  accepts `model@tag` rows whose probe files exist; its and compare's manifests list plain
  names under `"models"` and the rows under `"rows"`.
- **Compare.** It takes the tasks every row scored, averages folds and then tasks, and
  reports AUROC / AUPRC / balanced accuracy / MCC / macro F1, Spearman / Pearson / R2, the
  pooled out-of-fold R2 (the paper's regression number) and the mean per-task rank.
  **Each suite mean is over the tasks where every row has a finite value of that metric**
  (`complete_tasks`; `fold_summary` uses the same tasks), so a row that predicts a constant
  (no Spearman) is not averaged over only its easy tasks. `per_task.csv` has
  `pred_constant` (all folds NaN Spearman, or constant OOF predictions); the summary has
  `reg_n_corr_tasks` (tasks the correlation means use) and `reg_n_constant` (per row, also a
  "Constant" column of the summary table, explained in its footnote). A `[warn]` names the
  tasks left out.
  `--reference` adds GeneICL's own `<tag>_*.csv` from its `eval/benchmark/results/` as
  `ref:<tag>` rows, listed in the manifest apart from `"models"`.
- **Figures** (`plot_benchmark.py`). It recomputes the tables with `compare`'s own
  functions (`available_models`, `load_runs`, `per_task_table`, `summarize`), so it needs
  no earlier `compare` run and its numbers match `compare` on the same models. `--name`
  (required; `name:` in the `geneicl_plot` block) names the comparison, written to
  `results/geneicl_<suite>/_plots/<name>/` next to the per-model probe results, so
  several comparisons of different models can coexist. `--models` defaults to every model
  with `probe_*.csv` on the suite, in the given order otherwise. `--plots` (default all):
  `heatmap_<metric>` for auroc, auprc, balanced_accuracy, mcc, f1_macro, spearman, pearson,
  r2, r2_pooled_oof (`heatmaps` = all nine), a task x model grid with the best per task in
  bold and a mean row; `summary_table`, the `compare` summary with the top
  `--highlight-top` per column shaded and the best bold (lowest for the ranks; see
  "Metric tables"); `cv_barplot`, one panel per `compare.METRICS` metric, one bar per row
  (the suite mean, as in the summary) with an error bar = SD over the CV folds of the
  per-fold suite value (fold k = mean over the shared tasks of fold k's score;
  `fold_summary`, numbers in `cv_folds.csv`). `--cv-metrics` (config `cv_metrics:`) picks
  its panels and their order, `--cv-columns N` (`cv_columns:`) the panels per row (default:
  as many as fit in about 18 inches); the bars follow `--models`, then `--reference`. Pooled OOF
  R2 and the ranks have no per-fold value and are refused there.
  `compare_models.yaml` step `geneicl_plot_cv` (name `baselines_vs_alignment_cv`) takes
  both lists from `definitions` (`geneicl_cv_models`, `geneicl_cv_metrics`). A metric no row has is skipped and recorded in
  the manifest. `--reference` adds GeneICL rows as in `compare`. Each run also writes the
  plotted `per_task.csv` / `summary.csv` and `manifest.json` (`"models"`, so
  `rename_model` rewrites it). Rerunning a name overwrites its figures.
- **Transfer SIS** (`transfer.py`, config section `geneicl_transfer`). It adapts the
  Synergistic Information Score of Richter et al. (Nat. Mach. Intell. 2026) to bulk-only
  tasks by comparing models instead of fused modalities:
  `tSIS_t(m | B) = (P_t(m) - max_{b in B} P_t(b)) / max_{b in B} P_t(b)`.
  - `P` is the probe score, `f1_macro` and `r2_pooled_oof` by default (`--metrics`).
  - `--baselines SET=B1,B2` names the question: `align_ctrl` for the alignment, `bulk_baseline`
    for multimodal pretraining, `pca` for the FM itself. `--models` takes one list or
    `SET=M1,M2`.
  - Suite tSIS is a ratio of means over tasks whose baseline reaches `--min-baseline` (F1 0.2,
    R2 0.05; the others count only in `mean_delta`).
  - The 95 % CI comes from a cluster bootstrap over **datasets**. The sign-flip permutation p
    and the BH q are also over datasets.
  - **Noise floor:** `<--null-control>_s1` if its probes exist (seed variance). Else
    `<control>@<--null-cv-tag>`, the control re-probed with CV seed 43 by
    `run_probe --run-tag cv43` into `<model>/cv43/`, read as row `model@tag` (probe noise
    only; the verdicts say so). `--null-pairs A=B` sets the pair explicitly.
  - **Verdicts:** `gain` / `loss` when the CI excludes 0 and `|tSIS|` exceeds the floor, else
    `no gain`.
  - **Outputs** in `results/geneicl_<suite>/_compare/transfer/<name>/`: `per_task.csv`,
    `summary.csv`, `null.csv`, a forest plot `transfer_sis`, a table figure
    `transfer_sis_table`, and `manifest.json` (plain model names). A set with several
    baselines also gets `baseline_wins.{csv,png,pdf}` (`baseline_wins`): per baseline, the
    tasks where it is the reference, on eligible tasks, datasets won (majority of their
    tasks), mean margin over the runner-up, ties. It also gets `pairwise.csv` and
    `pairwise_<set>_<metric>.{png,pdf}` (`pairwise`, `pairwise_figure`): the tSIS of every
    baseline and model against every other one alone, with CIs, as a heatmap (row over
    column; bold when the CI excludes 0), so no reference is chosen.
  - **The max of several baselines is biased upward**, so a model equal to them scores
    below 0. Calibrate by scoring each baseline against the max of the others
    (leave-one-out: `--baselines loo_a=b,c --models loo_a=a ...`) and read the models'
    tSIS against that level.
  - **Configs:** the alignment config has `geneicl_probe_cv43` and `geneicl_transfer`, plus
    the unified models against the best of sc / bulk / bulk+sc baseline
    (`geneicl_transfer_vs_baselines`), against each separately
    (`geneicl_transfer_vs_each_baseline`) and the leave-one-out calibration
    (`geneicl_transfer_baseline_loo`);
    `compare_models.yaml` has the multimodal / pipeline / foundation sets.
  - `check_geneicl` checks it offline (the transfer part needs no anndata).
- **Environments:** `embed_suite.sh` (container), `run_probe.sh` (conda env from
  GeneICL's `eval/environment.yaml`, default name `geneicl-benchmark`); compare and
  plot_benchmark anywhere. Config blocks: `geneicl_embed`, `geneicl_probe`, `geneicl_compare`,
  `geneicl_plot`
  (`example_geneicl_config.yaml`).

Offline self-checks: `python -m experiments.check.check_layout`, `check_sampling` and
`check_rename`, `check_resume`, `check_warm_start`, `check_migrate_results` (no torch or anndata), plus `python -m evaluate.check.check_run_evaluation` and `check_labels` (no anndata) and `check_representation`,
`check_reconstruction`, `check_integration` and `check_geneicl` (need anndata/scanpy; the
Benchmarker itself is skipped without scib_metrics; `check_geneicl` runs against a fake
GeneICL checkout with a stub `benchmark.py`).

### `evaluate_old/` (archived)
**Everything from here to "Survival" below describes `evaluate_old/`**, the evaluation code
for the old per-ablation directory layout. It is frozen as it was, and its imports still say
`evaluate.`, so it does not run as is. Read `evaluate/...` in those sections as
`evaluate_old/...`.

### Post-training Analysis (UMAPs + unified metrics + benchmark plot)
```bash
# Inspect the exact commands without running anything
python evaluate/run_analysis.py --config evaluate/example_analysis_config.yaml --dry-run

# Submit (one SLURM job per experiment, or one job for all — set slurm.mode)
python evaluate/run_analysis.py --config evaluate/example_analysis_config.yaml

# Subset by experiment and/or step
python evaluate/run_analysis.py --config <cfg> --only monitor_align --step umap benchmark
```
One config drives N ablation directories. Steps: `build`, `metrics`, `scib`,
`diagnose`, `umap`, `paired_umap`, `downstream`, `benchmark`. **They do not all run in
the same environment** — `build`/`metrics`/`umap`/`downstream` need the bionemo
container, `scib` needs the conda env with `scib_metrics` (the container lacks it), and
`diagnose`/`benchmark` run anywhere. The orchestrator picks per step; do not run
`--scib` without having run the plain `metrics` pass in the container first, or
`recon_*` will have no live fallback.

`paired_umap` and `downstream` are opt-in and absent from the default step list.
`downstream` runs `evaluate/finetune/run_ablation_downstream.py`, producing the
`{model}/metrics/results_{task}.json` that `benchmark` plots — `benchmark` itself is
plot-only and computes nothing. Enabling `downstream` requires `downstream.tasks`.

### The `_eval_modality` vocabulary
`evaluate/utils.py` is the ONE place the labels are defined (`MOD_SC = "sc"`,
`MOD_BULK`, `MOD_PB`, `MOD_PAIRED_*`, `MOD_SYNTH_PB`). **A filename prefix is not a
label**: `build_eval_adata.py` globs `subsampled*.h5ad`, `partition*`,
`pretraining_sc*` … and writes `sc`, per `MODALITY_FILE_PREFIXES`. Consumers match on
the labels; matching on a prefix is what silently disabled `agg_synth_*`.

eval.h5ad files built before June 2026 stored the *prefix* in the column, which shows
up as `Modality rows available: {'subsampled': 5000, ...}` next to
`SKIPPED agg_synth_* missing 'sc' rows`. Every reader of eval.h5ad
(`unified_metrics.py`, `umaps.py`, `diagnose_scib.py`) therefore calls
`canonicalize_modality_column(adata)` right after `read_h5ad`; it rewrites known
aliases, leaves unknown labels alone and warns about them. Add a new SC/bulk filename
convention to `MODALITY_FILE_PREFIXES` and it becomes an alias automatically.
`python evaluate/check/check_modality_labels.py` self-checks this offline (no
anndata/torch needed).

`unified_metrics.json` stamps `modalities` and `metrics_version` alongside
`panel_hash`, and `--skip-existing` recomputes when any of the three differs — so an
old cache computed under the legacy labels is refreshed once rather than served back
without `agg_synth_*`, and a cache written before a metric family existed is refreshed
rather than served back missing whole columns. **Bump `METRICS_VERSION` whenever
`unified_metrics.py` starts emitting a metric it did not before**: the embeddings and
rows are unchanged in that case, so neither of the other two keys can see it.

### Downstream normalization (`--normalize`)
`run_ablation_downstream.py --normalize / --no-normalize` forces one normalization
policy across every task and model, overriding each task config's `normalize:` key;
`run_analysis.py` exposes it as `downstream.normalize`. Resolution is
CLI → task config `normalize:` → **off**. See `evaluate/finetune/normalization.py`.

- `--normalize`: CP10K+log1p is applied **once, centrally**, then every embedder is
  called as a pass-through via `policy.embed_kwargs()`. If a matrix does not look like
  raw counts (`looks_like_counts`) it is reported and skipped, never log1p'd twice.
- `--no-normalize`: nothing is applied at any point, for any task.

The decision is logged in a banner, per `[model/task]` line, under the summary table,
and recorded in each `results_{task}.json` under `"normalization"`.

**Mind the polarity.** Three nearby names mean different things:
`normalize` (do it) vs `embed(normalized=...)` (data is *already* normalized, so skip)
vs the analysis config's experiment-level `normalized` (same "already" sense, for
`build`/`metrics`). Never call an embedder with a bare `normalized=`/`log1p_only=` in
the downstream path — use `**policy.embed_kwargs()`, which pins both, since
`PCAEmbedder.embed(normalized=True, log1p_only=True)` still applies log1p.

### Cross-experiment comparison plots
Two config-driven scripts share one run-selection grammar (`groups`/`experiments` with
display names, `all_models`, `exclude` — see `evaluate/plot/experiment_selection.py`).
Both read metrics already on disk and recompute nothing.

```bash
# Downstream task results ({model}/metrics/results_<task>.json) as a bar grid
python evaluate/plot/plot_ablation_benchmark.py --config evaluate/plot/example_comparison_config.yaml

# Internal unified-FM metrics ({model}/metrics/unified_metrics.json, plus optional
# scIB columns from {ablation}/_scib_metrics/scib_<tag>.csv) as an annotated heatmap
python evaluate/plot/plot_unified_metrics_table.py --config evaluate/plot/example_unified_metrics_config.yaml --no-show
python evaluate/plot/plot_unified_metrics_table.py --config <cfg> --list          # what's available
python evaluate/plot/plot_unified_metrics_table.py --config <cfg> --style rank_table
```
Styles: `heatmap` (default), `rank_table`, `bars`. The **numbers printed in each cell
are the raw absolute values** straight from `unified_metrics.json`; only the *fill
colour* is a direction-aware, within-column normalisation (`normalize: minmax | zscore
| rank`). The best run in a column is always fully green, so read the numbers for
magnitude and the colours for ordering. `bars` shows the same absolute values with a
zero-anchored axis, so bar length is proportional to the value. Metrics with no
better/worse direction are drawn grey rather than ranked. `panel_warning: true` flags
runs that disagree on `panel_hash` — on stderr and as a red figure footnote — since
metrics computed under different gene panels are not comparable. It is **off by
default**: a cross-experiment figure spans panels by construction, so there the
warning fires on every run and says nothing the caption does not; turn it on for a
within-group figure, where a disagreement would be a real surprise. The
`contrastive_*` metrics are labelled **Domain alignment** in the family brackets.

**Font sizes** work exactly as in `plot_ablation_benchmark.py` — `font_scale`
(multiplies everything) and `font_sizes` (pins individual roles in points), as config
keys or `--font-scale` / `--font-size role=size`, with CLI roles merged over the
config's. The roles are this figure's own, being the fields of its `FontSizes`:
`row_label`, `col_label`, `value`, `group_name`, `family_name`, `colorbar_label`,
`colorbar_tick`, `suptitle`, `footnote`, plus `bar_value`, `metric_title`, `legend`
and `no_data` for `style: bars`. An unknown role is an error at config-load time.
Raising a size grows the figure — the rotated column headers and the left-margin row
labels each claim room in proportion to their own size — and the colour bar's pad is
computed from the family-bracket size, which is why a **short** table needs the
largest pad (a 3-row figure used to overlap even at the default size).

`python evaluate/check/check_unified_table.py` self-checks both scripts offline (no
cluster, GPU or checkpoints needed).

### One scIB table over several ablation directories
`evaluate/plot/plot_scib_joint.py` (+ `plot_scib_joint.sh`) merges named rows out of
several `{ablation}/_scib_metrics/scib_<tag>.csv` files and draws them with
**scib_metrics' own** `Benchmarker.plot_results_table`, so the figure is a real scIB
benchmark table rather than a lookalike. Nothing is recomputed.

```bash
./evaluate/plot/plot_scib_joint.sh <cfg> [output]      # needs the bulkFM conda env
python evaluate/plot/plot_scib_joint.py --config <cfg> --list      # what's on disk
python evaluate/plot/plot_scib_joint.py --config <cfg> --dry-run   # merge only
```

Those CSVs are exactly what `Benchmarker.get_results(min_max_scale=False,
clean_names=True)` returned, `Metric Type` row included — which is why the saved
table can be fed straight back. `_JointTable` subclasses `Benchmarker`, deliberately
**skips its `__init__`** (which would demand an AnnData and re-run the benchmark) and
supplies only the two things the renderer touches: `get_results()` and
`_embedding_obsm_keys`.

Three things to expect:
- **Row order is scIB's** — `plot_results_table` sorts by `Total` descending. The
  config only chooses which rows are read.
- **Values are plotted as saved.** `min_max_scale` rescales *inside* scIB's
  `get_results` before the aggregates are formed, so honouring it from a saved table
  means recomputing `Batch correction` / `Bio conservation` / `Total` — that
  arithmetic is the script's, not scIB's, and is off by default.
- **The container cannot run it.** `scib_metrics` lives only in the conda env, the
  same split that makes `scib` the one analysis step needing it; `--dry-run` works
  anywhere. Rows from different directories come from different `eval.h5ad` files, so
  the figure is several benchmarks side by side — it warns per source file.

`python evaluate/check/check_scib_joint.py` self-checks the merge offline and pins the
renderer contract against a stub; the real renderer still needs one run in `bulkFM`.

### Do the internal metrics predict downstream performance?
`evaluate/check/correlate_metrics_downstream.py` Spearman-correlates each
`unified_metrics.json` metric against one downstream result — by default
`results_canc_type_class.json["accuracy"]` — across the selected runs, and draws the
answer as a table. Same run-selection grammar; the target is read through
`plot_ablation_benchmark.collect_model_metrics`, so the `metrics_old/` fallback
applies. A run needs **both** files or it is dropped with a message.

```bash
python evaluate/check/correlate_metrics_downstream.py --config evaluate/check/example_correlation_config.yaml --no-show
python evaluate/check/correlate_metrics_downstream.py --config <cfg> --list           # runs and per-metric n
python evaluate/check/correlate_metrics_downstream.py --config <cfg> --scope within_group
```

Unlike the table above, the **colour is an absolute scale** (−1 → 0 → +1), so a pale
row is a weak correlation however the other rows look. Three things decide whether a
row means anything:

- **`n`, printed per row and varying between rows** — `paired_*` metrics are absent on
  datasets without paired inputs, so those rows describe far fewer runs. `min_runs`
  (default 5) leaves an under-powered row unscored rather than reporting a 3-point rho.
- **`q`**, Benjamini–Hochberg across the rows shown, because a figure tests every
  metric at once; `*` marks q < 0.05, `**` q < 0.01. Read q, not p.
- **`scope`** — `pooled` (default) correlates over all selected runs, which differ in
  training data and gene panel as well as in the metric, so a strong pooled rho can be
  carried entirely by between-experiment offsets. `within_group` computes rho inside
  each group and averages it, combining the p-values by Fisher's method. **A metric
  that only correlates pooled is describing the datasets, not the models** — run it
  both ways before concluding anything.

Sign follows the metric's own direction: a row marked ↓ should correlate *negatively*
if it predicts the target. `python evaluate/check/check_correlation_table.py`
self-checks the statistics against cases with an analytic answer.

Note display names must be unique config-wide, so `all_models: true` on several
ablation dirs collides on the shared model names (`unified`, `dat`, …) — name runs
explicitly, as the example configs do.

**Both scripts write a `{stem}.csv` beside every figure** holding exactly the numbers
plotted — for the benchmark one row per model (with its group and alias) and one
column per metric, for the table one row per run. `plot_ablation_benchmark.py` in
`per_task` mode writes one CSV per task, matching its PNGs; in combined mode the
columns are prefixed `task::metric`. Values are raw, never the within-column colour
scores. `--no-csv` on either script turns it off.

**`metrics_old` fallback.** `plot_ablation_benchmark.py` fills anything missing from
`{model}/metrics/` — a whole `results_{task}.json`, or individual metrics inside one —
from a sibling `{model}/metrics_old/`, so a partially recomputed sweep still plots in
full (`mv metrics metrics_old` before re-running). `metrics/` always wins where both
have a value; a model with only `metrics_old/` is still picked up, including by
`all_models: true`. Every substitution prints a `[metrics_old]` line plus a summary
count — those bars come from an earlier run and may not be comparable with their
neighbours. `evaluate/check/check_benchmark_fallback.py` self-checks it.

**Per-task layout.** `per_task` figures place at most `PER_TASK_MAX_COLS` (2) metrics
per row, wrapping onto further rows and centring a short row. The combined grid is
unaffected: one row per task, short rows left-aligned so columns line up across tasks.
Bar names, group names and the legend are sized by `BAR_NAME_FONTSIZE` /
`GROUP_NAME_FONTSIZE` / `LEGEND_FONTSIZE`; the y-range is then widened to fit the
rotated names, measured per axes.

**Bar aliases** (`bar_aliases`, default on): each bar is labelled with a short
`{group}.{member}` handle — 1.1, 1.2, 2.3 — numbered from the config's group order,
and the legend reads `1.2: base/contrastive`. Ungrouped runs are numbered straight
through. `--no-bar-aliases` prints full display names on the bars as before; those
are long enough to force the figure taller, since the reserved band above the bars
scales with the longest label.

**Font sizes** are set per figure by `font_scale` (multiplies everything) and
`font_sizes` (pins individual roles in points), as config keys or `--font-scale` /
`--font-size role=size`. Roles are the fields of `FontSizes`: `bar_name`, `value`,
`group_name`, `legend`, `metric_title`, `task_label`, `tick`, `suptitle`, `footnote`,
`no_data`. An unknown role is an error at config-load time. Raising `bar_name` widens
the figure — the rotated names must not touch, so the per-bar slot tracks that size.

**Y-axis upper limits** come from the metric. Anything in `METRIC_UPPER_BOUND`, or
matching a bounded family (pearson/spearman/auroc/auprc/f1/precision/recall/r2/
concordance/accuracy), gets an axis that stops at 1 instead of just above the best
run, so a 0.42 accuracy reads as 42% of the way and two figures of the same metric
are comparable by eye. Errors (`rmse`, `mae`) and unbounded statistics
(`d_calibration`) autoscale. `y_max: {metric: value}` (or `--y-max metric=value`)
caps an unbounded metric, and `0`/`null` restores autoscaling for a bounded one. A
value above its ceiling leaves the axis autoscaled rather than clipping the bar.
A capped axis cannot also be stretched to fit the rotated names, so those overflow
above the frame and the subplot title is measured up out of their way.

**Figure size is derived from the content** — `BAR_SLOT_INCHES` per bar for width,
`ROW_INCHES` per subplot row plus the legend for height — so `figsize` should not
normally be set. `figsize` describes the combined grid only and is **not** inherited
by per-task figures (`per_task_figsize` overrides those); inheriting it is what used
to make them come out at four columns' width for two columns of content. The width
floor is the rotated model name above each bar, so **`bar_names: false` is the lever**
when a dense figure is still too wide for a document — 48 runs give ~22x13in with
names, ~12x12in without. Below ~0.32in per bar the value labels rotate too, otherwise
adjacent numbers merge. `evaluate/check/check_benchmark_layout.py` self-checks all of
this, including that no two labels of adjacent bars overlap.

### Downstream Tasks
```bash
python evaluate/finetune/run_downstream_task.py \
    --config evaluate/finetune/cancer_annot_config_normalized.yaml
```

Available tasks: `cancer_annot` (cancer type classification), `deconv` (cell type deconvolution).
Config YAML files: `evaluate/finetune/cancer_annot_config_normalized.yaml`, `evaluate/finetune/deconv_config_normalized.yaml`.

### Survival: on-disk layout and the metrics pass
The `survival` task writes survival functions to
`{survboard_results_dir}/{COHORT}/{CANCER}/{ablation}_{model}/split_{fold}.csv`. The
`{ablation}_` prefix is **required for correctness**: model names (`unified`, `dat`,
`bulk_baseline`, …) repeat across ablation directories that share one
`survboard_results_dir`, so the older bare-`{model}` layout had several models writing
to, reading from and `_clear_survival_csvs`-ing the same files. `evaluate/finetune/
survival_layout.py` is the only place that name is composed; the writer
(`tasks/survboard_task.py`) and both readers go through it. **There is no fallback to
the old layout** — pre-cutover CSVs cannot be attributed to an ablation and are ignored.

The task itself writes only `c_index`. Antolini concordance, IBS and D-calibration
come from a separate CPU pass that must run before the `benchmark` plot:

```bash
# One ablation dir, from the survival task config (needs the SurvBoard env: pycox,
# sksurv, survival_evaluation)
python evaluate/finetune/tasks/evaluate_survboard_metrics.py --config <survival cfg> --ablation

# Many ablation dirs from one config; --dry-run needs none of that env and reports
# resolved directory names, collisions and orphaned pre-cutover CSVs
python evaluate/finetune/scripts/run_ablation_survboard_metrics.py \
    --config evaluate/finetune/scripts/ablation_survboard_metrics.yaml [--dry-run]
```

`evaluate/check/check_survival_layout.py` and `evaluate/check/check_survboard_sweep.py`
self-check both offline.

### Ablation Studies
Replaced by `experiments/` (see "Launching models" above). The old ablation configs are
kept, unchanged, in `experiments/configs/legacy/`.

### Linting
```bash
ruff check --fix    # Lint with auto-fix
ruff format         # Format code
```

Pre-commit hooks run automatically on commit. Install with `pre-commit install`.

### Development Environment
Uses Docker devcontainer with NVIDIA CUDA support. Launch via:
- VSCode: "Reopen in Container" prompt
- CLI: `devcontainer up --workspace-folder . && devcontainer exec --workspace-folder . bash`

## Architecture

```
cancerfoundation/
├── model/
│   ├── model.py              # CancerFoundation LightningModule (training wrapper)
│   ├── module.py             # TransformerModule (core transformer architecture)
│   ├── layers.py             # Custom attention layers, CFGenerator variants
│   ├── grad_reverse.py       # Gradient reversal layer (for DAT)
│   ├── perturbation_model.py # Gene perturbation prediction variant
│   └── utils.py              # Pretrained weight loading, gene mapping
├── data/
│   ├── data_module.py        # SingleCellDataModule (Lightning DataModule)
│   ├── dataset.py            # SingleCellDataset (memory-mapped h5ad loading)
│   ├── data_collator.py      # AnnDataCollator (masking, padding, binning)
│   ├── bulk_sc_data.py       # Bulk and single-cell paired dataset handling
│   ├── bulk_sc_collator.py   # Collator for bulk/SC paired data
│   ├── data_sampler.py       # Balanced sampling across metadata categories
│   ├── gene_panel.py         # Gene-panel selection for embedding (shared + per-modality)
│   └── preprocess.py         # Binning + looks_like_counts (counts vs log1p detection)
├── assets/
│   └── vocab.json            # Default gene vocabulary
├── loss.py                   # MSE, ordinal cross-entropy, ZINB losses
├── gene_tokenizer.py         # GeneVocab tokenizer for gene names
└── utils.py                  # Pretrained weight loading, gene mapping

utils/                        # project-wide helpers (was the top-level utils.py)
├── __init__.py               # lazily re-exports get_args, save_resolved_config, LossCSVLogger, MyProgressBar
├── training.py               # the old utils.py: get_args, resolved-config dump, Lightning callbacks
├── sampling.py               # filter_mask / stratified_subsample / stratified_group_split (numpy + pandas)
├── resume.py                 # continuing a model: checkpoint lookup, LR segments, W&B id, segments.jsonl
└── warm_start.py             # a new model from another's checkpoint: groups, remapping by name, report

experiments/                  # was ablate/; torch-free at import time
├── layout.py                 # ExperimentLayout: the ONE place experiment paths are composed
├── config.py                 # LaunchConfig, ModelRunSpec, load_launch_config
├── launch.py                 # launch_models: one checkpoints/<name>/ per model, local or SLURM
├── runtime.py                # config resolution, run card, training call
├── slurm_worker.py           # runs one model inside a SLURM job
├── rename_model.py           # rename a model across every directory and JSON file
├── migrate_results_layout.py # move results/tasks/ + results/assessment/ to one dir per task
├── configs/                  # example_unifiedfm.json; legacy/ = old ablation configs
└── check/                    # check_layout, check_sampling, check_rename, check_resume, check_warm_start (offline)

evaluate/                     # NEW, works on the experiments root
├── run_evaluation.py         # global coordinator: one config, every task's steps, sequentially
├── run_evaluation.sh         # its SLURM entry point (one allocation, per-step environments)
├── _preflight.py            # parses a step's arguments with the script's parser, runs nothing
├── configs/example_evaluation.yaml  # the global config (sections per task)
├── _cli.py                   # --config YAML sections, KEY=VALUE mappings, title templates
├── _plot_style.py            # shared palette, figure saving, best-highlighted metric table
├── io.py                     # load_embedding, load_external, panel_hashes
├── modalities.py             # sc / pseudobulk / bulk labels and display names
├── representation/
│   ├── render.py             # compute_umap, palettes, modality markers, panel drawing
│   ├── palette.py            # show / seed the joint category colors (_palettes/<column>.json)
│   ├── plot_umap.py          # per-model UMAP of one modality
│   ├── plot_pca.py           # per-model PCA of one modality (fitted, or --already-pca)
│   ├── plot_alignment.py     # joint UMAP of the three modalities
│   └── configs/example_umap_config.yaml, plot_umap.sh, plot_pca.sh, plot_alignment.sh
├── reconstruction/
│   ├── mask_plan.py          # model-independent masked/context genes per sample
│   ├── reconstructors.py     # Reconstructor registry: cancerfoundation (bins), bulkformer (ln TPM+1)
│   ├── run_reconstruction.py # one model x one plan -> metrics.json, entries.parquet
│   ├── metrics.py            # native-space + space-free metrics, baselines
│   ├── compare.py            # several models on their shared entries -> reconstruction/_compare/<plan>/<name>/
│   ├── plot_reconstruction.py # MAE by bin/target, metric tables -> reconstruction/_plots/<plan>/<name>/
│   └── example_reconstruction_config.yaml, run_reconstruction.sh, plot_reconstruction.sh
├── integration/              # was alignment/
│   ├── scib_benchmark.py     # scib_metrics Benchmarker over several models' embeddings
│   ├── integration.py        # cross-level link metrics (cells mean / pseudobulk / bulk) + summary table
│   ├── scib_plot.py          # classical scIB results table from the CSVs, custom row labels
│   └── example_scib_config.yaml, scib_benchmark.sh (bulkFM conda env)
├── geneicl/
│   ├── suite.py              # GeneICL checkout, suites, datasets, symbol -> Ensembl mapping
│   ├── embed_suite.py        # every suite dataset -> embeddings/<model>/geneicl_<suite>/*.npz
│   ├── run_probe.py          # GeneICL's benchmark.py probe via _probe_shim.py (GeneICL env)
│   ├── compare.py            # models (+ GeneICL reference rows) on shared tasks -> geneicl_<suite>/_compare/<name>/
│   ├── plot_benchmark.py     # task x model heatmaps + summary table -> geneicl_<suite>/_plots/<name>/
│   └── example_geneicl_config.yaml, embed_suite.sh, run_probe.sh
└── check/                    # check_representation, check_reconstruction, check_integration, check_geneicl, check_run_evaluation

evaluate_old/                 # ARCHIVED: the previous evaluate/ (does not run as is)
├── run_analysis.py           # Config-driven orchestrator: UMAPs + metrics + benchmark over N experiments
├── analysis_config.py        # Config schema/loader for run_analysis.py
├── example_analysis_config.yaml
├── check_analysis_plan.py    # Self-checks for the orchestrator (no cluster needed)
├── utils.py                  # The ONE place the `_eval_modality` vocabulary is defined
├── check/
│   ├── build_eval_adata.py   # Builds eval.h5ad: per-model embeddings + PCA baseline
│   ├── unified_metrics.py    # Unified-FM metrics + scIB batch-integration benchmark
│   ├── diagnose_scib.py      # Explains scIB numbers when they disagree with the UMAPs
│   ├── check_geometry_metrics.py # Self-check: energy distance + participation ratio
│   ├── compare_experiments.py# Cross-experiment bar charts from unified_metrics.csv
│   ├── correlate_metrics_downstream.py # Spearman: internal metrics vs a task result
│   └── check_*.py            # Standalone self-checks (no checkpoint needed)
├── finetune/
│   ├── normalization.py           # NormalizationPolicy: the ONE place input normalization is decided
│   ├── survival_layout.py         # The ONE place survival-CSV directory names are composed
│   ├── scripts/
│   │   ├── run_ablation_survboard_metrics.py  # SurvBoard metrics over N ablation dirs
│   │   └── ablation_survboard_metrics.yaml    # its config (the downstream-sweep dirs)
│   ├── downstream_task.py         # DownstreamTask abstract base class + TaskRegistry
│   ├── base_downstream_runner.py  # BaseDownstreamRunner (shared training loop, DDP, checkpointing)
│   ├── downstream_tasks_impl.py   # CancTypeClassTask, DeconvTask implementations
│   ├── run_downstream_task.py     # Unified CLI entry point for all downstream tasks
│   ├── task_template.py           # Template for implementing new tasks
│   └── utils.py                   # Downstream task utilities
└── plot/
    ├── experiment_selection.py     # Shared YAML run-selection (groups, display names, palette)
    ├── plot_ablation_benchmark.py  # Downstream-task bar grid (results_*.json)
    ├── plot_unified_metrics_table.py # Internal-metrics table (unified_metrics.json + scIB)
    ├── plot_scib_joint.py           # One scIB table over N ablations, drawn by scIB itself
    ├── example_comparison_config.yaml
    ├── example_unified_metrics_config.yaml
    ├── umaps.py
    └── utils.py

data_preprocess/
├── split_train_test.py           # Split any h5ad into named parts (strata, groups, leiden, inheritance)
├── h5ad_io.py                    # Read-only h5ad access (obs, var, obsm, rows of X)
├── build_mix.py                  # One training store from parts of several splits
├── data_processing.ipynb         # Interactive h5ad → memory-mapped conversion
├── bulk_preprocessing.ipynb      # Bulk RNA-seq preprocessing
├── bulk_sc_data_preprocessing.py # h5ads (or parts of them) -> training store; build_pipeline_ready
├── tissue_names.py               # Tissue-name tables, walk_tissue_names / keyword_tissue, CELLXGENE_NAME
├── map_archs4_tissue.py          # ARCHS4 sample -> CellxGene tissue_general map; apply it to an h5ad obs column
├── archs4_tissue_rules.py        # its hand-curated tables (manual map, tumor names, exclusion regexes)
└── protein_embeddings.py         # ESM3/RNABert embedding generation
```

Top-level scripts and config:
- `pretrain.py` — main training entry point
- `utils/training.py` — `get_args()` thin wrapper that reads from `utils_config.py` (still importable as `from utils import get_args`)
- `utils_config.py` — full argument parser with ~80 hyperparameters (canonical config definition)
- `scripts/h5ads_to_sc.py` — CLI batch conversion of h5ad files to memory-mapped format
- `bionemo_clariden.toml` / `bionemo_bristen.toml` — Enroot/Pyxis container configs for CSCS clusters

### Data Flow
1. Raw h5ad → SingleCellMemMapDataset (memory-mapped)
2. → SingleCellDataset (loads vocab, mappings, metadata)
3. → AnnDataCollator (masking, binning, padding)
4. → SingleCellDataModule (train/val splitting)
5. → CancerFoundation model

### Key Model Components
- **TransformerModule** (`module.py`): Gene encoder + value encoder → TransformerEncoder → decoder
- **CancerFoundation** (`model.py`): Lightning wrapper handling training loop, loss, optimization
  - `embed(adata)` method: produces cell embeddings directly from an AnnData object (handles gene intersection, HVG selection, binning, batched inference)
  - `embed(..., input_mode="train_matched")` builds each cell's input as training does
    (bin the whole row, then top-ranked zeros + expressed genes up to `max_seq_len`); the
    default `legacy_panel` keeps the old fixed dense panel. See "Embeddings".
  - `embed(..., modality_col=...)` on multi-modality data uses ONE shared gene panel across modalities by default (`shared_panel=True`, consensus rank aggregation). Per-modality panels make the model's input distribution differ *with* modality, which is indistinguishable from a batch effect — never compare bulk to pseudobulk embeddings fitted on different panels. Pass `shared_panel=False` only to reproduce that older behaviour.
- Optional features: MVC decoder, DAT (Domain Adversarial Training), explicit zero probability modeling, contrastive loss (pseudobulk vs bulk), aggregation consistency loss, denoising, ESM/RNABert gene embeddings

### Loss Functions (`cancerfoundation/loss.py`)
- `mse`: Mean Squared Error
- `ordinal_cross_entropy`: Ordinal cross-entropy for binned expression
- `corn`: CORN ordinal loss
- `zinb`: Zero-Inflated Negative Binomial (for sparse expression)

### Downstream Task Framework (`evaluate/finetune/`)
Plugin-based architecture: `DownstreamTask` defines what (data, head, loss, metrics); `BaseDownstreamRunner` implements how (training loop, DDP, checkpointing). Add a new task by subclassing `DownstreamTask` — see `task_template.py` for the required interface.

### Launch Framework (`experiments/`)
Config-driven: a JSON file specifies a base pretraining config plus a list of named models (each a dict of overrides). `launch.py` trains one model per entry into `checkpoints/<name>/` and optionally submits to SLURM via `slurm_worker.py`. Use `--dry-run` to validate configs without launching jobs.

### Data Format
Processed data structure:
```
DATA/{tissue}/processed_data/train/
├── vocab.json      # Gene vocabulary
├── mapping.json    # Category mappings for metadata columns
├── obs.parquet     # Cell metadata (categorical-encoded)
└── mem.map/        # Memory-mapped expressions
```

## Entry Points

- **Training**: `pretrain.py` — main training script
- **Data Processing**: `data_preprocess/data_processing.ipynb` (interactive) or `scripts/h5ads_to_sc.py` (CLI batch)
- **Embedding**: `embed/embed_splits.py` (splits into `embeddings/<model>/`), `embed/embed.py` (one h5ad, CancerFoundation), `embed/embed_any.py` (one h5ad, any registered model)
- **All evaluation (one config)**: `evaluate/run_evaluation.sh` / `python -m evaluate.run_evaluation`
- **Representation figures**: `evaluate/representation/plot_umap.py`, `plot_pca.py`, `plot_alignment.py`
- **GeneICL benchmark**: `evaluate/geneicl/embed_suite.py`, `run_probe.py`, `compare.py`, `plot_benchmark.py`
- **Reconstruction**: `evaluate/reconstruction/mask_plan.py`, `run_reconstruction.py`, `compare.py`, `plot_reconstruction.py`
- **Downstream Evaluation** (archived, not yet ported): `evaluate_old/finetune/run_downstream_task.py`
- **Training named models**: `python -m experiments.launch` — locally or on SLURM; `experiments/rename_model.py` to rename one
- **Splits**: `data_preprocess/split_train_test.py`, `data_preprocess/build_mix.py`
- **HPC submission**:
  - `submits_biomed/` — SLURM job scripts for LeoMed (Singularity + multi-GPU)
  - `submits_cscs/` — SLURM job scripts for CSCS Alps (Enroot/Pyxis + multi-GPU)
- **Tutorials**: `tutorials/` — notebooks adapted from scGPT

## Configuration

All hyperparameters defined in `utils_config.py:get_args()`. `utils/training.py` is a thin wrapper, re-exported lazily by `utils/__init__.py` so that `utils.sampling` stays torch-free. W&B integration configured via `.devcontainer/devcontainer.env` with `WANDB_API_KEY`.

**New `CancerFoundation.__init__` arguments must have a default**, chosen to reproduce the previous behaviour. `save_hyperparameters()` writes the signature into every checkpoint and Lightning replays it on load, so a new *required* argument breaks every checkpoint saved before it.

### Loading old checkpoints
Use `CancerFoundation.load_for_inference(path)` (see `cancerfoundation/checkpoint.py`), not `load_from_checkpoint`, anywhere a model is loaded to produce embeddings or reconstructions. It fills in hyperparameters the checkpoint predates, strips the `torch.compile` `_orig_mod.` key prefix, and drops the training-only DAT discriminators — whose `modality` head changed from 3 to 2 classes in July 2026. It is not for resuming training. `python scripts/inspect_checkpoint.py <ckpt>` reports hyperparameter and weight-shape drift for a checkpoint that will not load.
