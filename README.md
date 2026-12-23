# databuilder

Config-driven, distributed image dataset builder. Downloads HF datasets,
filters, deupes, then clusters embeds with DINOv3 + usearch k-means and then prunes over represented clusters. Emits a generator and cluster-balanced manifest.

Self-contained library.

```bash
pip install -e ./databuilder            # core pipeline
pip install -e "./databuilder[embed]"   # + torch/transformers for the embed stage
pip install -e "./databuilder[viz]"    # + FastAPI/uvicorn/umap for the viewer
```

## Pipeline

| # | Stage        | Scope     | What it does |
|---|--------------|-----------|--------------|
| 1 | `download`   | rank 0    | acquire configured source files with `download.max_workers`; preserve snapshots for stage 2 |
| 2 | `headerscan` | rank 0, then per node | prepare canonical shards with parallel whitelist filtering, then reject small/broken headers and extreme aspect ratios |
| 3 | `fingerprint`| per node* | one decode: Laplacian filter + xxh3 + phash (12x12) + colorhash |
| 4 | `dedup`      | rank 0    | global exact + near-duplicate selection (keep highest res, then largest file) |
| 5 | `embed`      | per node* | DINOv3 embeddings -> parquet shards (fp16) per GPU |
| 6 | `cluster`    | rank 0    | usearch/sklearn k-means; flag over-represented members (never deletes) |
| 7 | `manifest`   | rank 0    | balanced manifest; optionally compact shards to final survivors |

\* With `[daft] enabled = true` and `runner = "ray"`, fingerprint and embed run
from rank 0 on a Ray cluster instead (see [Daft execution path](#daft-execution-path)).

## Single machine

```bash
databuilder run --config build.toml --dry-run   # report deletions only
databuilder run --config build.toml             # real run
databuilder stage headerscan --config build.toml --wait   # one stage
```

## Subsample downloaded images

Export an exact number of images from the sources already downloaded for a config:

```bash
databuilder subsample --config aigc-datasets.prod.toml --count 100000 --output /path/to/subsample --seed 42
```

Sampling is proportional to each `(dataset, label, generator)` group's eligible
record count. Integer quotas use largest remainder rounding, then records are
chosen uniformly without replacement within each group. Small groups can receive
zero records. The same seed and unchanged sources reproduce the selection.
Each selected image column counts as one record in multi-image tables.

The command reads existing canonical shards, legacy images, or downloaded raw
snapshots, including sources acquired by the `download` stage before `headerscan`.
For raw sources it applies the configured label mappings, row filters/exclusions, whitelists,
multipart output selection, and WebP retention rules. `download_only` metadata
entries are skipped. Canonical shards use prepared records. Their folder-based
labels are recalculated from the original logical paths using the current TOML
mappings, allowing old `unknown` labels to be recovered without rebuilding shards.
Stored labels are used when folder rules cannot resolve a label and for datasets
with other label modes. Missing image datasets, unresolved labels, and requests
larger than the eligible population fail explicitly. Sources and pipeline state
are left unchanged; no downloads or other pipeline stages run.

The new or empty destination must be outside the source and configured pipeline
directories. A nonexistent configured work directory beneath the destination is
allowed; subsampling does not read or create `runtime.work_dir`. If that child
already exists, choose a new destination, such as a sibling `subsample` directory,
to keep the existing files intact.
It contains `shards/subsample-*.tar`, `index.parquet`, `dataset.json`, and
`sample.json` with population and selected counts for every group. Each sample
has its original encoded image and a JSON sidecar with `label` (`real`/`fake`),
`label_id` (`0`/`1`), original `dataset`, `generator`, `path`, and source provenance.
Original source splits are retained; configured `assign_split` overrides are
recorded in `source_metadata.assign_split`.

Shard limits default to `[storage]`; override them with `--target-shard-bytes`
and `--max-samples-per-shard`. Run as one process. The command makes two passes
with bounded sampling memory: canonical indexes avoid reading unselected image
payloads, while raw snapshots are parsed twice. Sampling uses all eligible records
currently present, without headerscan, deduplication, or manifest balancing.
Keep sources unchanged during the export. The destination is published only
after the requested sample is complete.

## Multi-node (shared filesystem)

The config, `work_dir`, `data_dir`, and any configured SQLite whitelist must be
readable from every node on the shared FS. World size and whitelist selection
are pinned per work directory; barriers are `_SUCCESS` marker files. SLURM is
detected automatically (below).

Rank and world size are resolved with this precedence (first hit wins):

1. `--rank` / `--world-size` flags
2. `DATABUILDER_RANK` / `DATABUILDER_WORLD_SIZE`
3. `RANK` / `WORLD_SIZE`
4. `SLURM_PROCID` / `SLURM_NTASKS` (then `SLURM_NODEID` / `SLURM_NNODES`)

The log states which source was used. Rank 0 runs download and the global
stages (dedup, cluster, manifest); other ranks never contact Hugging Face and
wait at the download barrier before starting their sharded work.
Re-running skips completed stages.
Whitelist metadata and pinned selection are checked before those skips. Rank
0 verifies the full whitelist artifact before acquisition. Stage 1 downloads
source files without filtering images or writing canonical shards. At the start
of stage 2, rank 0 prepares those shards using `runtime.num_workers` whitelist
worker processes; other ranks wait at a preparation barrier before scanning.
Each filtering worker reuses its own read-only SQLite connection. Archive copying
and canonical shard writing still have a single owner, so the worker count is
not a multiplier for the entire preparation pass. Compressed or streaming TAR
member filtering remains sequential to avoid repeated decompression.

To restart `picollect/a` from a fresh download, stop the old job and remove both
the canonical `data/artstation-pre20221021` directory and its staged snapshot.
For the current production configuration, those directories are:

```text
/e/data1/mmlaion/playground/ogburn1/aigc/data/artstation-pre20221021
/e/data1/mmlaion/playground/ogburn1/aigc/.databuilder/ogburn1/download/.hf_snapshots/artstation-pre20221021
```

Keep `whitelists/artstation-pre20221021.sqlite`. Use a fresh `runtime.work_dir`
in the rerun configuration so existing stage SUCCESS markers cannot skip the
download or preparation. Other completed datasets under the same `data_dir`
are reused. Stage 1 acquires all configured ArtStation archives; stage 2 applies
the unchanged whitelist. Hugging Face/Xet may still reuse its own cached chunks.

### Manual launch (no scheduler)

```bash
# node i (i = 0..7):
databuilder run --config build.toml --rank $i --world-size 8
```

### SLURM

Under `srun`/`sbatch` no flags or env vars are needed — each task picks up its
rank from `SLURM_PROCID` and the world size from `SLURM_NTASKS`. Launch
**one task per node** (`--ntasks-per-node=1`): the embed stage uses every GPU
on the node, and databuilder logs a warning if the allocation has more than
one task per node. See
[examples/slurm_build.sbatch](examples/slurm_build.sbatch):

```bash
sbatch examples/slurm_build.sbatch build.toml          # 8 nodes (script default)
sbatch --nodes=16 examples/slurm_build.sbatch build.toml  # override node count
```

Do not pin `rank` in the TOML for SLURM runs — the auto-detected values
override the config, but leaving it unset avoids confusion. Re-submitting the
same job resumes from the last completed stage.

## Daft execution path

With `pip install "databuilder[daft]"` and `[daft] enabled = true`, the
fingerprint and embed stages run on [Daft](https://docs.daft.ai): file hashing
(xxh3), perceptual hashing (12x12 phash + colorhash), and image decoding run in
Daft's Rust kernels; HEIC/AVIF/JXL fall back to Pillow plugins automatically.
Artifacts are byte-compatible with the default path, so the two can be mixed
freely across runs (not within one work_dir stage).

- `runner = "native"` — each SLURM rank runs Daft locally on its own shard;
  topology and barriers are unchanged.
- `runner = "ray"` — rank 0 submits the whole stage to an existing Ray cluster
  (`ray_address = "auto"` or `"ray://head:10001"`); the other ranks wait at the
  stage barrier. For embed, set `embedding.concurrency` to the number of model
  replicas (one GPU each) Ray should schedule.

### End-to-end engine benchmark

The standalone benchmark compares the fallback implementation with Daft's
native runner using the pipeline settings and four sources in
`examples/smoke.toml`:

```bash
pip install -e ".[embed]"
python benchmarks/benchmark_engines.py
```

The local dataset path configured in `examples/smoke.toml` must exist, the
benchmark output directory must be writable, and the Hugging Face datasets and
DINOv3 model must be accessible (and authenticated if required) on the first
invocation. Setup is deliberately outside the timed interval: the script acquires
and prepares sources against the smoke config's own work/data directories
(already-materialized data is reused, never re-downloaded),
samples exactly 125 images from each source with seed 42, copies that fixed
500-image corpus, and caches the model files. Later invocations reuse and
hash-validate the corpus; pass `--rebuild-corpus` to sample it again.

Each measurement starts a fresh process and work directory, then times all
seven stages through the normal `databuilder run` CLI. Three runs are made per
engine, with their order alternated between rounds. Process and model startup,
inference, and artifact writes are included in the wall-clock duration; source
preparation and model download are not. Timed child processes use the local
model cache in offline mode and are forced to rank 0 with a world size of 1.

Individual timings, mean/min/max values, and
`fallback mean / Daft mean` are printed. A speedup above 1 means Daft was
faster. Raw results and run artifacts are retained under
`.manual/benchmark/`, with the newest result also written to
`.manual/benchmark/latest.json`. Dedup survivor sets and manifest row counts
are checked across all six runs so diverging outputs are not presented as
comparable timings (full manifest contents are not compared: usearch k-means
is unseeded, so cluster assignments legitimately vary between runs). This
hardware-dependent benchmark is not part of the normal pytest suite and has no
pass/fail performance threshold.

## Cluster viewer

```bash
databuilder viz-prepare --config build.toml --sample 200000   # stratified per-cluster sample + UMAP/PCA
databuilder viz --config build.toml --port 8765               # binds 127.0.0.1 ONLY
```

### Accessing the viewer over SSH (secure, no ports opened)

The server binds to `127.0.0.1` and refuses non-loopback hosts. It is invisible
to the network and opens **no** ports on the cluster. From your laptop, reuse
your existing SSH access as an encrypted tunnel:

```bash
ssh -L 8765:127.0.0.1:8765 user@compute-node
# via a bastion/login node:
ssh -J user@bastion -L 8765:127.0.0.1:8765 user@compute-node
```

Then open <http://localhost:8765> locally. Traffic rides inside the SSH
session; nothing is exposed to the internet and no firewall changes are made.

## Config (TOML)

See [examples/build.example.toml](examples/build.example.toml). Key sections:

- `[runtime]` - `work_dir`, `data_dir`, `num_workers`, `world_size`/`rank`.
  `num_workers` controls stage-2 whitelist filtering processes as well as the
  subsequent CPU scan workers.
- `[download]` - Hugging Face `snapshot_download` concurrency and ephemeral
  staging. `max_workers = 1` means one dataset-file transfer at a time on rank
  0; all other ranks wait and never contact Hugging Face. `staging_dir` can be
  placed on a filesystem with enough temporary capacity. Xet owns transfer
  resume and all transfer tuning remains at the user/Hugging Face defaults;
  databuilder only points `HF_XET_CACHE` at staging. Stage 1 always preserves
  acquired files. Successful stage-2 preparation removes snapshots and Xet cache
  unless `retain_snapshots` or `retain_xet_cache` is explicitly enabled. Allow
  enough staging space for all configured sources before preparation begins.
- `[storage]` - canonical `webdataset` output. The default limits—3,000,000,000
  bytes or 100,000 samples per shard—match WebDataset's performance-oriented
  `ShardWriter` defaults. `compact_after_manifest = true` rewrites shards to
  contain only final manifest rows and bounds temporary space to one shard.
- `[filters]` - `min_longest_side`, `max_tall = "9:23"`, `max_wide = "23:9"`, `laplacian_min/max`
- `[dedup]` - `phash_size = 12`, `phash_max_hamming`, `colorhash_max_hamming`
- `[embedding]` - DINOv3 `model` id (any size), `batch_size`, `devices = "auto"`,
  `concurrency` (Daft runner only: model replicas, one GPU each)
- `[daft]` - `enabled`, `runner = "native"|"ray"`, `ray_address` (see below)
- `[clustering]` - `aggressiveness` (0..1; 0.5 = ~sqrt(N) clusters, 1.0 = ~4x more)
  or explicit `k`; `prune_trigger_sigma` (only clusters sized above
  mean + sigma*std are examined for pruning) and `semdedup_threshold` (inside
  those, members with cosine similarity above the threshold to an already-kept
  member are flagged as `semantic_duplicate`; unique images always survive)
- `[balance]` - `max_per_generator`, `per_generator_cluster_cap`, `max_label_ratio`
  (trim the majority label to <= minority x ratio, round-robin across generators;
  0 disables), `val_fraction`, `emit_csv`
- `[[datasets]]` - one per source. HF repo: `repo_id`; HF Storage Bucket:
  `bucket` (`hf://buckets/<namespace>/<bucket>[/<prefix>]`, pull-only, no
  `revision` or `whitelist`); local: `path` (+ explicit `format`).
  Publisher downloads use `[[datasets.files]]` entries with `url`, `filename`,
  optional `checksum` (`md5:<hex>` or `sha256:<hex>`), and optional byte `size`.
  For publisher CSV lists, `[datasets.file_list]` accepts the CSV `url`, the
  URL-bearing `column`, and an optional CSV `checksum`.
  Choose exactly one source type. Rank 0 streams publisher files into staging,
  resumes interrupted HTTP transfers when possible, and verifies supplied
  checksums before materialization. Offline migration never downloads files.
  `label` = `real`/`fake` (static), `folder` (infer from path segments), `auto`
  (automatch a column / folder inference), or `column:<c>`. `generator` = static
  name, `folder`, or `column:<c>`. `[datasets.columns]` maps roles explicitly
  (`image`, `label`, `generator`, `split`); automatch covers common names and
  hard-errors listing the schema when a required role cannot be matched.
  `[datasets.label_map]` maps custom folder names / column values to real/fake.
  ZIP sources can join CSV ground truth with `[datasets.archive_labels]`
  (`path`, `filename_column`, `label_column`) and `label = "auto"`; the join
  requires exactly one known label for every image and rejects unmatched rows.
  `row_filter = { column = value }` keeps matching rows; `row_exclude =
  { column = [values] }` drops listed values before image decoding (string
  comparisons are case-insensitive).
  `[datasets.whitelist]` selects numeric image IDs using a prepared SQLite
  artifact. Its `path` is relative to the TOML file; it supports tar/WebDataset
  and local imagefolder sources. See the ArtStation and Danbooru workflows below.
  `[datasets.webp_sampling]` samples only lossy WebP within that dataset, while
  retaining PNG, lossless WebP, and other image formats (see below).
  `images = [{ column = "image1", generator_column = "model1" }, ...]` maps
  tables with multiple image fields. Supported materializers are parquet,
  Arrow, JSONL with local image paths, zip, tar/WebDataset, concatenated
  `multipart_tar` chunks, split zip, imagefolder, and `raw`. External image
  URLs found inside table rows are never fetched individually.
  `download_only = true` with `format = "raw"` acquires the selected repository
  files in stage 1 and packs them into a tar during stage-2 preparation. These
  sources are excluded from image scanning and every downstream stage.
  `source_split` picks
  the HF split to download; `assign_split = "test"` forces
  the whole dataset into one output split (forced val/test bypass balancing
  caps and cluster pruning).

The curated 41-repository corpus is configured in
[`examples/aigc-datasets.toml`](examples/aigc-datasets.toml). It pins every
revision, writes only canonical tar/WebDataset output below
`/p/data1/datasets/mmlaion/aigc/data`, selects generated outputs (not source
references) from UniPic, and preserves URL-only repositories as raw tar
archives. Its snapshot/Xet staging is configured separately and is removed
after successful conversion. The card/schema audit and real/fake decisions are recorded in
[`docs/aigc-dataset-labels.md`](docs/aigc-dataset-labels.md).

`aigc-datasets.prod.toml` also includes seven evaluation image sources forced
to the test split. Their formats, real/fake labels, and remote download setup
are documented in [docs/evaluation-datasets.md](docs/evaluation-datasets.md).

### Hugging Face Storage Buckets

[Hugging Face Storage Buckets](https://huggingface.co/docs/hub/en/storage-buckets)
are non-versioned, mutable Xet object stores (`hf://buckets/...`). `databuilder`
supports pull-only ingestion via `bucket` (see the `bucket-example` placeholder
in [`examples/build.example.toml`](examples/build.example.toml) and
`aigc-datasets.prod.toml`).

1. **Update `huggingface-hub` / `hf` CLI** on both the upload machine and the
   remote build machine so `hf buckets` and `hf-xet` stay aligned:

   ```bash
   uv sync                                            # when deploying this repo
   # or: pip install --upgrade "huggingface-hub>=1.33.0,<2"
   ```

2. **Copy or upload the dataset to a private bucket** with the `hf` CLI:

   ```bash
   hf auth login
   hf buckets create my-private-bucket --private
   hf buckets sync /path/to/dataset hf://buckets/<namespace>/my-private-bucket/my-dataset
   ```

3. **Add a `[[datasets]]` entry** to your config (keeping `runtime.data_dir`
   the same to reuse already-materialized datasets):

   ```toml
   [[datasets]]
   name = "bucket-example"
   bucket = "hf://buckets/<namespace>/my-private-bucket/my-dataset"
   format = "webdataset"                  # or tar, parquet, zip, imagefolder, auto, etc.
   allow_patterns = ["*.tar", "**/*.tar"] # optional fnmatch inclusion filter
   label = "fake"                         # or real, folder, auto, column:<name>
   generator = "my-generator"
   ```

4. **Run with a fresh `runtime.work_dir`** so earlier `_SUCCESS` markers do not
   skip the new source. Authenticate via `hf auth login` or `HF_TOKEN`; never
   store credentials in TOML. `revision` and `whitelist` are not supported on
   bucket sources.

   ```bash
   databuilder stage download --config build-with-bucket.toml --rank 0
   databuilder run --config build-with-bucket.toml
   ```

### OJ-1 AIGC WebDataset and download stage

The production `oj1-aigc` entry downloads `data/*.tar` from the gated
[OJ-1/aigc repository](https://huggingface.co/datasets/OJ-1/aigc), pinned to
`cd87b1f620ef51f33814991ba326d6c5d813d3df`. Authenticate on the destination
machine using `hf auth login` with the approved account, or supply its
`HF_TOKEN` through the environment. The downloader uses Hugging Face's
existing authentication; credentials do not belong in the TOML.

This source stores original encoded image bytes in `<key>.image` members
and UTF-8 generator names in `<key>.generator`. The explicit WebDataset
field mapping (`columns.image = "image"`, `generator = "column:generator"`)
reads those fields together and preserves each image's generator, including
`unknown`. All images have label `fake`. Other fields, including the original
filename, prompt, metadata, and warnings, remain in companion metadata
archives. WebDataset fields belonging to a sample must be contiguous; their
order within that sample does not matter. Missing configured fields fail
ingestion instead of silently discarding samples.

To run only the download stage from the deployed repository:

```bash
databuilder stage download --config aigc-datasets.prod.toml --rank 0
```

This stage acquires source files and leaves them in staging. Filtering and
canonical shard creation run at the beginning of stage 2 (`headerscan`) without
network access. Both existing ArtStation and Danbooru whitelists are validated
automatically from `whitelists/artstation-pre20221021.sqlite` and
`whitelists/danbooru2026-filtered.sqlite`, relative to the TOML's directory.
Deploy both SQLite files alongside the config; no whitelist CLI switches
are needed. Missing or mismatched artifacts fail startup.

If this work directory already records a completed download stage, the CLI
will skip it. For a new preparation pass, use a separate config beside the
original, with a fresh `runtime.work_dir` and the same `runtime.data_dir`:

```bash
sed 's|^work_dir = .*|work_dir = "/p/data1/datasets/mmlaion/ogburn1/aigc/data/.databuilder-download-oj1"|' \
  aigc-datasets.prod.toml > aigc-datasets.download.toml
databuilder stage download --config aigc-datasets.download.toml --rank 0 --world-size 1
```

Existing prepared datasets are reused. Keep this download config for
interrupted-run retries; use the production config for the later full build,
which prepares the acquired sources during stage 2.

### Dataset-specific lossy WebP sampling

The production `kblueleaf-aigc-sample` entry labels every image `fake` and applies:

```toml
[datasets.webp_sampling]
lossy_keep_fraction = 0.05
seed = 42
```

The [source repository](https://huggingface.co/datasets/KBlueLeaf/aigc-sample)
is pinned to `508c1bfeaef3002f4769f7e96f9a1ea3535109f0`. Only its
`nai/*/*.tar` image archives are downloaded; its metadata-only Parquet files
are excluded. The repository is gated, so the remote Hugging Face account
(via `HF_TOKEN` or saved login) needs approved access.

This retains approximately 5% of **lossy WebP images**, not 5% of the entire
dataset. All PNGs, lossless WebP, and other image formats pass this sampling
step. Existing quality, deduplication, and balancing stages still apply later.
Set the fraction to `0.0` to remove all lossy WebP, or `1.0` to retain them all;
omitting the table leaves the dataset unaffected.

Classification uses the actual [WebP container encoding](https://developers.google.com/speed/webp/docs/riff_container),
including extended WebP with transparency and animation. An animation with any
lossy frame is treated as lossy. Unclassifiable or malformed WebP containers are
excluded and counted separately. Retained files are copied byte-for-byte; no
decoding or reencoding is used for this filter. Lossless encoding describes the
current file and cannot establish whether earlier processing was lossy.

Selection hashes the dataset name, seed, and logical relative filename with
SHA-256. It is independent of traversal order, machine paths, and SLURM rank;
the fraction is a stable random sample rather than an exact quota. Rank 0
applies it during stage-2 image materialization, before writing canonical shards, and
workers use the shared prepared dataset. Source files still download in full.
Sampling counts are logged and recorded under `webp_sampling.counts` in each
dataset's `.materialized.json` for the materialization pass.

The sampling policy and source are pinned in the dataset and run state.
Changing the rate or seed, or adding/removing sampling, requires fresh output
for that dataset and a fresh `work_dir`; existing completed or partial output
is not silently reused with a different policy.

### ArtStation publication-date whitelist

The production configuration is `aigc-datasets.prod.toml`. Its ArtStation
dataset downloads indexes and image archives from Hugging Face `picollect/a`
on the remote machine, at commit `61684a53f3e2278b16d808115a4ade8ea52ea838`.
`examples/aigc-datasets.toml` includes the same dataset as an example.
Build the portable whitelist from local project metadata first. A project is
eligible only when its `published_at` is
strictly before `2022-10-21T00:00:00Z`; the entire 21 October date is excluded.
The whitelist contains its image asset IDs. Missing or invalid dates are
excluded, and a project may contribute several image assets.

From the repository root in PowerShell:

```powershell
databuilder whitelist artstation `
  --projects 'D:\artstation_private\art.projects.zip' `
  --projects 'D:\artstation_private\art.new_p.zip' `
  --dataset artstation-pre20221021 `
  --before '2022-10-21T00:00:00Z' `
  --output .manual/whitelists/artstation-pre20221021.sqlite `
  --export-ids .manual/whitelists/artstation-pre20221021.txt
```

This streams project JSON from the metadata ZIPs and writes the SQLite artifact
atomically. It does not open image TARs or image payloads. Repeated `--projects`
arguments also accept uncompressed JSON arrays. The optional text export has
one sorted image ID per line; the pipeline consumes the SQLite file. The
artifact is bound to the exact `--dataset` name. Existing output is preserved
unless `--overwrite` is explicitly supplied.

Copy `aigc-datasets.prod.toml` and the completed SQLite file to shared storage
on the remote machine, with this layout:

```text
deployment/
  aigc-datasets.prod.toml
  whitelists/
    artstation-pre20221021.sqlite
```

The whitelist path is resolved relative to the TOML. The local metadata ZIPs
are needed only to build the whitelist; their recorded paths are provenance
and are never accessed during remote ingestion. The text export is optional
and does not need to be deployed.

Only the ArtStation dataset has this whitelist configured. Stage 1 fetches
`index/*.json` and all configured `images/{stem}.tar` files from Hugging Face,
without consulting the whitelist's image IDs. Stage 2 intersects the local
indexes with allowed IDs in parallel and opens only archives containing eligible
images. Member names are filtered in parallel before accepted image payloads
are copied into canonical shards. Each source archive transfers in full, even
if none of its images qualify.

On the remote machine, run the production configuration:

```bash
databuilder run --config aigc-datasets.prod.toml
```

For a JSC SLURM job, keep the configuration, whitelist, `data_dir`, and
`work_dir` on storage accessible to every node, and launch one process per node:

```bash
sbatch examples/slurm_build.sbatch aigc-datasets.prod.toml
```

Rank 0 downloads from Hugging Face in stage 1, then prepares the canonical
dataset in stage 2 while other ranks wait at the respective barriers. Set
`runtime.num_workers = 8` for eight whitelist filtering processes on rank 0;
`download.max_workers = 8` independently allows eight concurrent source-file
transfers. The SLURM script uses
`srun --kill-on-bad-exit=1` so a failed process terminates the job.

Treat the finalized SQLite file as immutable during a run. Changing its cutoff
or allowed IDs, adding/removing the whitelist, or changing the pinned source
selection requires fresh dataset output and a fresh `work_dir`; existing
SUCCESS and dataset markers will reject the mismatch. Moving an identical
artifact to another path preserves its identity. If downloading on one node
before a multi-node build, use separate preparation and build work directories
with the same `data_dir`, staging directory, dataset configuration, and whitelist.
The later build reuses acquired sources or completed canonical shards while
pinning its own world size. A download-only run leaves source-ready receipts
beside each dataset; canonical completion is recorded separately after stage 2.

### Danbooru SQL whitelist and Hugging Face source

`aigc-datasets.prod.toml` downloads `nyanko-devs/danbooru2026` at revision
`ebb02a630201c7b51487e45fb90b3fcf4cbedc20` into the dataset
`danbooru2026-filtered`. Its images come from Hugging Face on the destination
machine. Filtering uses a separate whitelist of Danbooru post IDs exported
from your SQL query.

Export one positive post ID per line, or a one-column CSV with an optional
`id` header, then prepare the portable SQLite file:

```powershell
databuilder whitelist danbooru `
  --ids danbooru-allowed-ids.csv `
  --dataset danbooru2026-filtered `
  --output whitelists/danbooru2026-filtered.sqlite
```

The importer deduplicates and validates IDs. The SQL export determines which
posts qualify; importing an ID list cannot independently verify artist history,
scores, or dates. Use the export from the agreed artist/AI-history/score filters.
If you also want the optional post-date restriction, apply
`p.created_at < TIMESTAMPTZ '2022-10-21 00:00:00+00'` before exporting IDs.

Copy the completed SQLite file into `whitelists/` beside the deployed production
TOML, alongside the separate ArtStation whitelist. Each file is bound to its
own dataset name. Changing a whitelist requires fresh output and work state;
the pipeline fails before downloading if a configured whitelist is missing.

The [publisher's layout](https://huggingface.co/datasets/nyanko-devs/danbooru2026)
assigns each post to `original/data-{post_id % 1000:04d}.tar`. The TOML records
this as `id_modulus = 1000` and
`archive_template = "original/data-{bucket:04d}.tar"`. Stage 1 downloads all
available buckets matching the configured paths. Stage 2 selects local buckets
containing allowed IDs, then checks numeric WebP filenames against the whitelist
in parallel before reading their image payloads. There are no
per-TAR JSON indexes to download for this source. The large metadata snapshots
and repository banner are also excluded.

Every configured TAR transfers in full. The whitelist reduces the materialized
image collection in stage 2 without reducing stage-1 network transfer. IDs absent
from this processed Hugging Face release simply contribute no image.

The same stage split and shared, read-only whitelist work with the
existing SLURM launch. The Danbooru source uses the normal train/validation/test
assignment policy; it is separate from the seven explicitly held-out evaluation
datasets.

### Canonical storage and offline migration

Materialized image datasets contain uncompressed tar shards under `shards/`.
Each WebDataset sample is a stable `<image-id>.<extension>` plus
`<image-id>.json` pair. `index.parquet` maps the existing logical image path
to its shard, member, byte offset, size, label, generator, and source split;
`dataset.json` is the shard descriptor. Headerscan, fingerprint, Daft,
embedding, manifests, and the viewer read those byte ranges directly. They do
not reconstruct JPEG/PNG trees.

Tar/zip image paths include the full repository-relative archive name (including
its extension), followed by the member path. For example,
`dataset/buckets/wide/shard-000000.tar/nested/000000.png` stays distinct from
the same member in another bucket. Canonical sample JSON records the original
`source_archive` and `source_member` under `source_metadata`.

Non-image archive members, including JSON/text sidecars, invalid JSON, binary
attachments, and unpaired metadata, are retained byte-for-byte in
`metadata/<archive-id>.tar`. The matching `.json` descriptor records the source
archive, member count, and payload size. Each image's
`source_metadata.archive_metadata` points to its companion tar. Source JSON is
kept separate from canonical sample JSON so source fields cannot overwrite
databuilder's labels or provenance. Tar directory/link entries are retained
without following links; unsafe member paths are skipped with a warning.
Compaction preserves sample provenance and leaves companion archives intact,
including metadata for removed images. `databuilder.wds.read_sample_metadata`
reads the canonical JSON for an indexed image without scanning the whole shard.

Existing JSC data can be converted without any Hugging Face request:

```bash
databuilder storage inventory --config examples/aigc-datasets.toml
databuilder storage migrate --existing-only --config examples/aigc-datasets.toml
databuilder storage inventory --config examples/aigc-datasets.toml
```

Migration consumes whatever is already local: completed or partial loose
materializations, legacy `.hf_snapshots`, configured staging snapshots, and
local filesystem sources. A loose source image is removed only after its
containing shard has been closed, validated, fsynced, and committed. Existing
snapshots and Xet cache are removed after the dataset marker is committed.
Rows reported as `needs_download` are left untouched; `storage migrate` never
calls Hugging Face. Regular `databuilder run` also auto-packs a completed
legacy loose dataset before considering a download.

If the old `work_dir` already contains downstream `SUCCESS` markers, point the
next run at a fresh `work_dir`; stage artifacts written before this storage
schema do not contain shard locators. The committed dataset markers still
prevent any re-download.

With `compact_after_manifest = true` (enabled in the AIGC config), filtering,
deduplication, clustering, and balancing first operate as metadata decisions.
The manifest stage then rewrites each shard once with only selected samples and
updates all offsets in `manifest.parquet`. To compact an already-built
manifest manually:

```bash
databuilder storage compact --config examples/aigc-datasets.toml
```

### URL-backed image datasets

The main pipeline snapshots URL metadata but deliberately does not issue one
HTTP request per image. `kafked/anycrap` and `lehduong/seaart-hq` can instead
be downloaded independently with:

```bash
python scripts/download_url_datasets.py \
  --data-dir ./data \
  --staging-dir ./databuilder-staging \
  --workers 16 \
  --request-delay 2
```

Use `--dataset anycrap` or `--dataset seaart-hq` to select one source,
`--limit 100 --dry-run` to inspect its metadata count, and
`--skip-metadata-snapshot` to make no Hugging Face call when the pinned
metadata snapshot is already present. Downloads are streamed, size-limited,
decoded before acceptance, then committed into the same 3 GB/100k-sample
WebDataset layout. Validated temporary images are deleted after their shard is
committed; an interrupted run reuses them. Metadata snapshots and Xet cache
are removed after success. Only the compact `url-downloads.jsonl` and
`url-failures.jsonl` logs remain beside the shard index—there is no loose
`url-images/` tree. HTTP request starts are globally spaced by two seconds
across all workers by default; set `--request-delay 0` to disable the delay.

This standalone download does not edit the TOML. To admit a successfully
downloaded URL dataset to a later build, change that existing entry from
`format = "raw"`/`download_only = true` to `format = "webdataset"`, remove
`download_only`, and retain its static `label = "fake"` and generator. The
committed storage marker makes the download stage reuse the shards.

### Private Data Archetype archive sample

Private `data-archetype` repositories are added through a generated config so
their current commit SHA and chosen archive are pinned without committing
private API output. The audit uses repository metadata only: it lists paths,
sizes, and Git/LFS/Xet identities, but never opens or downloads a repository
file. It excludes the lower-value `data_v2_512`, `large_p_half_1024`, and
`vef_subset_1024` variants, treats the numbered movie-scene and PN-HQ sources
as separate batches, and chooses the smallest standalone tar/zip archive from
each of the remaining 14 repositories. Byte-identical chosen archives are
admitted once.

Run the audit on a machine that can access the private repositories:

```bash
export HF_TOKEN=hf_read_only_token
python scripts/audit_private_hf_datasets.py \
  --output .manual/private-hf/audit.json
```

Generate and inspect the combined config without transferring payloads:

```bash
python scripts/download_private_hf_datasets.py \
  --audit .manual/private-hf/audit.json \
  --base-config examples/aigc-datasets.toml \
  --output-config .manual/private-hf/aigc-datasets.toml \
  --work-dir /p/data1/datasets/mmlaion/aigc/data/.databuilder-work-data-archetype
```

Add `--download` to materialize exactly the pinned archive from each eligible
private source. Downloads are sequential and resumable; a committed dataset
marker prevents the same archive being transferred again. A failed or
unreadable archive is reported without trying another archive, and processing
continues with the remaining sources.

The base config may already contain audited entries (for example, the
private-only `audit.toml`). Matching entries are reused, and only missing
entries are appended. If an existing name has different settings, generation
reports the conflicting fields so you can reconcile it with the audit.

For a one-archive trial of a full private config, use `--trial-dir`. This
creates a separate config containing only audited sources, narrows each source
to its chosen archive, and preserves the base's other dataset settings. It
overrides data/work/staging paths into the trial directory and retains source
snapshots for comparison with the converted WebDataset output:

```bash
python scripts/download_private_hf_datasets.py \
  --audit audit.json --base-config audit-finalised.toml \
  --output-config .manual/private-hf/trial-v1/config.toml \
  --trial-dir .manual/private-hf/trial-v1 --download
```

Omit `--download` to inspect the trial config first. Set `HF_TOKEN` in the
environment when downloading. Trial mode keeps the full config unchanged;
its completion markers and converted data live separately from a full build.
Keep the entire trial directory, including `staging/.hf_snapshots`, for the
subsequent source/output audit. `download-results.json` records each source's
result. Use a fresh trial directory for a new verification attempt after
changing conversion behavior; existing completed outputs are reused.

If a pinned private revision is no longer accessible, re-audit only the affected
repositories with the account/token that can access them. This metadata-only
command produces a separate audit and full config; it preserves all other pins
and the full archive patterns rather than switching downloads to `main`:

```bash
python scripts/audit_private_hf_datasets.py \
  --refresh-from audit.json \
  --repo data-archetype/data_v2_1024 --repo data-archetype/pn_hq3_1024 \
  --output .manual/private-hf/audit-refreshed.json \
  --base-config audit-finalised.toml --output-config audit-finalised-refreshed.toml
```

Use those two refreshed files as `--audit` and `--base-config` for the next
trial. If the metadata request fails too, check repository access for the
active credential; a replacement commit cannot be inferred from a 404.

```bash
python scripts/download_private_hf_datasets.py \
  --audit .manual/private-hf/audit.json \
  --output-config .manual/private-hf/aigc-datasets.toml \
  --work-dir /p/data1/datasets/mmlaion/aigc/data/.databuilder-work-data-archetype \
  --download
```

Use the generated config—not the base example—for every subsequent pipeline
stage:

```bash
databuilder run --config .manual/private-hf/aigc-datasets.toml
```

The fresh `work_dir` is required because success markers from an earlier build
would otherwise make downstream stages reuse artifacts that predate the new
sources. The `data_dir` is preserved, so all previously committed datasets are
reused. `HF_TOKEN` is read only from the environment and is never stored in the
audit report or generated TOML. Metadata identities cannot reveal renamed,
resized, or repackaged duplicate images; the normal fingerprint/dedup stages
handle that residual overlap after the selected archives are materialized.

### Local filesystem datasets

New local `imagefolder` datasets are packed into canonical shards. Their source
files remain untouched unless `allow_delete = true`; legacy in-place datasets
are still readable under the same protection rule. With
`label = "folder"`, label folders (`real`, `fake`,
`generated`, `ai`, `aigc`, or `label_map` entries) are matched up to two levels
deep, and the run fails immediately at startup when none can be inferred.
Local parquet/archive sources are streamed into `data_dir` shards; the local
source files are never deleted.

## Canonical data layout (`data_dir`)

```text
<dataset>/shards/<dataset>-NNNNNN.tar  image + JSON WebDataset samples
<dataset>/index.parquet                logical paths, labels, and byte ranges
<dataset>/dataset.json                 shard list and sizes
<dataset>/.materialized.json           committed storage state
<raw-dataset>/raw/<dataset>.tar        download-only repository payload
```

## Artifacts layout (`work_dir`)

```
state/<stage>/rank_XXXXX.SUCCESS      barriers + resume
artifacts/headerscan/                 kept/removed per rank
artifacts/fingerprint/                hashes + laplacian per rank
artifacts/dedup/survivors.parquet     global post-dedup table
artifacts/embeddings/*.parquet        image_id, path, fp16 embedding (swap-in point for pgvector later)
artifacts/clustering/                 assignments, summary, centroids.npy
artifacts/manifest/manifest.parquet   final balanced manifest (+ .csv when <= 1M rows)
viz/viz.parquet                       sampled 2D projection for the viewer
```

Deletion policy: archive-backed filter/dedup rejects are metadata-only until
manifest compaction; compaction physically removes every row not selected for
the final manifest. Legacy loose and explicitly deletable in-place sources
retain the old immediate-delete behavior. Cluster pruning itself only flags
rows.
