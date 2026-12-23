# Additional evaluation image sources

These entries are configured in `aigc-datasets.prod.toml`. All images are forced
to `assign_split = "test"`, including images originally designated as training
data by a publisher. The images pass through Databuilder's usual quality and
duplicate filters; benchmark scoring code is not run. The ArtStation date
whitelist does not apply to any of these datasets.

The following formats and labels were checked against publisher cards, file
listings, and label metadata on 2026-09-27. Image payloads were not downloaded
for this audit.

| Source | Selected images and format | Real/fake labels | Generator attribution |
|---|---|---|---|
| [CommunityForensics-Eval](https://huggingface.co/datasets/OwensLab/CommunityForensics-Eval) | 51,836 images in 413 `data/CompEval-*.parquet` files; `image_data` contains encoded binary image bytes | `label`: 0 = real, 1 = fake | `model_name`, which identifies the benchmark's model grouping, including its paired real examples |
| [RAISE](https://loki.disi.unitn.it/RAISE/download.html) | Full 8,156-image collection; download TIFF URLs from the `TIFF` column of the official CSV ZIP | All real camera photographs | Static `raise` source group |
| [Synthbuster](https://zenodo.org/records/10066460) | `synthbuster.zip`, 9,000 PNG images, 1,000 per model | All fake; its paired RAISE photographs are a separate source | Model directory inside the ZIP |
| [NTIRE public test](https://huggingface.co/datasets/deepfakesMSU/NTIRE-RobustAIGenDetection-test-public) | `test_images.zip`, 2,500 JPEGs; join `test_labels.csv` by `image_name` | Published CSV: 1,200 real (0), 1,300 fake (1) | Static `ntire-test-public`; no generating-model attribution in the CSV |
| [AIGenImages2026](https://huggingface.co/datasets/pthan12/AIGenImages2026) | All 5,439 images in `aigenimages2026.tar.gz`, including the publisher's original train and test subsets | All fake | Static `aigenimages2026`; internal model-folder attribution was not verified |
| [Mirage-Test](https://huggingface.co/datasets/Yunncheng/Mirage-Test) | 49,000 loose images under `Animal`, `Anime`, `Human`, `Object`, `Scene`; skip the duplicate `test.parquet` representation | Explicit folder mapping: `0_real` = real, `1_fake` = fake | Immediate model directory for generated images; dataset name for real images |
| [Qwen-Image-Bench](https://huggingface.co/datasets/Qwen/Qwen-Image-Bench) | 18,000 generated images under `images/<model>/`; exclude benchmark plots, prompts, scoring code, and result tables | All fake, across 18 models | Model directory |

NTIRE's dataset card still says labels are unavailable, but the pinned
repository includes `test_labels.csv`. Its filenames match all 2,500 ZIP images.
The [official challenge code](https://github.com/msu-video-group/NTIRE-2026-DeepFake-Detection)
defines 0 as real and 1 as generated. Databuilder rejects missing, duplicate,
ambiguous, invalid, or unmatched CSV labels rather than guessing classes.

Mirage's `Human` folder is a subject category. Explicit `label_map` entries take
precedence over general folder aliases, so `Human/1_fake/...` is correctly fake.

## Download and deployment

All five Hugging Face sources have full commit revisions pinned in the
production TOML. The remote machine downloads them directly from Hugging Face.
RAISE and Synthbuster download from their original publishers on rank 0.
Other SLURM ranks wait at the normal download barrier before processing images
from shared canonical storage.

RAISE's public `getFile.php?p=all` endpoint returns a ZIP containing one CSV.
The [publisher's guide](https://loki.disi.unitn.it/RAISE/guide.html) describes
the NEF and TIFF URL columns. `[datasets.file_list]` selects TIFF and follows
the published URLs. Camera RAW files and flat-field calibration images are
not selected. To use only RAISE-1k, change the manifest URL to
`https://loki.disi.unitn.it/RAISE/getFile.php?p=1k` and use a fresh dataset name
and output/work directories for that changed selection.

Synthbuster's ZIP is 12,372,557,226 bytes and is checked against the published
MD5 `0695bd328e16ea21c5c9cc2ae1d994ff` before ingestion. Publisher files are
streamed to staging and incomplete transfers can resume when the HTTP server
supports ranges. A partial download is never treated as a completed source.

Run on the destination machine:

```bash
databuilder run --config aigc-datasets.prod.toml
# Or launch one process per node:
sbatch examples/slurm_build.sbatch aigc-datasets.prod.toml
```

When adding these sources to a run that already has completed stage markers,
use a fresh `work_dir`. Keep the same `data_dir` to reuse already prepared
datasets. The existing ArtStation SQLite whitelist must still be deployed as
described in the README.
