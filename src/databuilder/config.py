from __future__ import annotations

import dataclasses
import re
import string
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

CSV_MAX_ROWS = 1_000_000

DATASET_FORMATS = {
    "auto",
    "parquet",
    "arrow",
    "jsonl",
    "zip",
    "tar",
    "webdataset",
    "multipart_tar",
    "multipart_zip",
    "imagefolder",
    "raw",
}
IMAGE_KINDS = {"auto", "embedded", "path"}
CLUSTER_BACKENDS = {"auto", "usearch", "sklearn"}
DAFT_RUNNERS = {"native", "ray"}
COLUMN_ROLES = {"image", "label", "generator", "split"}
SPLIT_NAMES = {"train", "val", "test"}
EMBEDDING_DTYPES = {"float16", "float32"}


class ConfigError(ValueError):
    """Raised for missing or invalid configuration."""


def parse_ratio(text: str, key: str = "ratio") -> float:
    parts = str(text).split(":")
    if len(parts) != 2:
        raise ConfigError(f"{key} must look like '9:23', got {text!r}")
    try:
        num, den = float(parts[0]), float(parts[1])
        value = num / den
    except (ValueError, ZeroDivisionError) as exc:
        raise ConfigError(f"{key} must look like '9:23', got {text!r}") from exc
    if value <= 0:
        raise ConfigError(f"{key} must be positive, got {text!r}")
    return value


@dataclass(frozen=True)
class RuntimeConfig:
    work_dir: Path
    data_dir: Path
    num_workers: int = 8
    world_size: int = 1
    rank: int = 0
    barrier_timeout_s: float = 86_400.0
    barrier_poll_s: float = 10.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "work_dir", Path(self.work_dir))
        object.__setattr__(self, "data_dir", Path(self.data_dir))
        if self.world_size < 1:
            raise ConfigError("runtime.world_size must be >= 1")
        if not 0 <= self.rank < self.world_size:
            raise ConfigError(
                f"runtime.rank must be in [0, {self.world_size}), got {self.rank}"
            )
        if self.num_workers < 1:
            raise ConfigError("runtime.num_workers must be >= 1")


@dataclass(frozen=True)
class DownloadConfig:
    """Hugging Face snapshot concurrency controls."""

    max_workers: int = 1
    staging_dir: Path | None = None
    retain_snapshots: bool = False
    retain_xet_cache: bool = False

    def __post_init__(self) -> None:
        if self.staging_dir is not None:
            object.__setattr__(self, "staging_dir", Path(self.staging_dir))
        if self.max_workers < 1:
            raise ConfigError("download.max_workers must be >= 1")
        if not isinstance(self.retain_snapshots, bool):
            raise ConfigError("download.retain_snapshots must be true or false")
        if not isinstance(self.retain_xet_cache, bool):
            raise ConfigError("download.retain_xet_cache must be true or false")


@dataclass(frozen=True)
class StorageConfig:
    """Canonical WebDataset storage settings."""

    # WebDataset's own ShardWriter defaults are a performance-oriented 3 GB
    # and 100k samples. Both remain configurable for filesystem-specific tuning.
    backend: str = "webdataset"
    target_shard_bytes: int = 3_000_000_000
    max_samples_per_shard: int = 100_000
    compact_after_manifest: bool = False

    def __post_init__(self) -> None:
        if self.backend != "webdataset":
            raise ConfigError("storage.backend must be 'webdataset'")
        if self.target_shard_bytes < 1_048_576:
            raise ConfigError("storage.target_shard_bytes must be at least 1048576")
        if self.max_samples_per_shard < 1:
            raise ConfigError("storage.max_samples_per_shard must be >= 1")
        if not isinstance(self.compact_after_manifest, bool):
            raise ConfigError("storage.compact_after_manifest must be true or false")


@dataclass(frozen=True)
class FiltersConfig:
    min_longest_side: int = 256
    max_tall: str = "9:23"
    max_wide: str = "23:9"
    laplacian_min: float = 2.0
    laplacian_max: float = 15_000.0

    def __post_init__(self) -> None:
        tall = parse_ratio(self.max_tall, "filters.max_tall")
        wide = parse_ratio(self.max_wide, "filters.max_wide")
        if tall >= wide:
            raise ConfigError("filters.max_tall ratio must be smaller than max_wide ratio")
        if self.laplacian_min >= self.laplacian_max:
            raise ConfigError("filters.laplacian_min must be below laplacian_max")

    @property
    def tall_ratio(self) -> float:
        """Delete when width/height is below this."""
        return parse_ratio(self.max_tall)

    @property
    def wide_ratio(self) -> float:
        """Delete when width/height is above this."""
        return parse_ratio(self.max_wide)


@dataclass(frozen=True)
class DedupConfig:
    phash_size: int = 12
    phash_max_hamming: int = 8
    colorhash_max_hamming: int = 6
    keep_removed_files: bool = False


@dataclass(frozen=True)
class EmbeddingConfig:
    model: str = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
    batch_size: int = 64
    image_size: int = 0
    dtype: str = "float16"
    devices: str = "auto"
    flush_rows: int = 20_000
    concurrency: int = 0

    def __post_init__(self) -> None:
        if self.dtype not in EMBEDDING_DTYPES:
            raise ConfigError(
                "embedding.dtype must be one of "
                f"{sorted(EMBEDDING_DTYPES)}, got {self.dtype!r}"
            )
        if self.concurrency < 0:
            raise ConfigError(
                "embedding.concurrency must be >= 0 (0 means auto)"
            )


@dataclass(frozen=True)
class DaftConfig:
    """Optional Daft execution path for the fingerprint and embed stages.

    runner "native" keeps the per-rank SLURM sharding and runs Daft locally on
    each node; runner "ray" submits the whole stage to a Ray cluster from
    rank 0 while the other ranks wait at the stage barrier.
    """

    enabled: bool = False
    runner: str = "native"
    ray_address: str = "auto"

    def __post_init__(self) -> None:
        if self.runner not in DAFT_RUNNERS:
            raise ConfigError(f"daft.runner must be one of {sorted(DAFT_RUNNERS)}")


@dataclass(frozen=True)
class ClusteringConfig:
    backend: str = "auto"
    k: int = 0
    aggressiveness: float = 0.5
    prune_trigger_sigma: float = 3.0
    semdedup_threshold: float = 0.96
    max_ram_gb: float = 64.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.backend not in CLUSTER_BACKENDS:
            raise ConfigError(f"clustering.backend must be one of {sorted(CLUSTER_BACKENDS)}")
        if self.k == 0 and not 0 < self.aggressiveness <= 1:
            raise ConfigError("clustering.aggressiveness must be in (0, 1]")
        if self.prune_trigger_sigma < 0:
            raise ConfigError("clustering.prune_trigger_sigma must be >= 0")
        if not 0 < self.semdedup_threshold <= 1:
            raise ConfigError("clustering.semdedup_threshold must be in (0, 1]")


@dataclass(frozen=True)
class BalanceConfig:
    max_per_generator: int = 0
    per_generator_cluster_cap: int = 0
    max_label_ratio: float = 0.0
    val_fraction: float = 0.02
    test_fraction: float = 0.0
    seed: int = 42
    emit_csv: bool = True

    def __post_init__(self) -> None:
        if not 0 <= self.val_fraction + self.test_fraction < 1:
            raise ConfigError("balance.val_fraction + test_fraction must be in [0, 1)")
        if self.max_label_ratio < 0:
            raise ConfigError("balance.max_label_ratio must be >= 0 (0 disables it)")


@dataclass(frozen=True)
class ImageColumnConfig:
    """One image-bearing field in a tabular dataset."""

    column: str
    kind: str = "auto"
    generator: str = ""
    generator_column: str = ""

    def __post_init__(self) -> None:
        if not self.column:
            raise ConfigError("datasets.images entries need a non-empty column")
        if self.kind not in IMAGE_KINDS:
            raise ConfigError(
                f"datasets.images kind must be one of {sorted(IMAGE_KINDS)}, "
                f"got {self.kind!r}"
            )
        if self.generator and self.generator_column:
            raise ConfigError(
                "datasets.images entries cannot set both generator and generator_column"
            )


@dataclass(frozen=True)
class WhitelistConfig:
    """A portable image-ID whitelist, optionally paired with archive indexes."""

    path: str
    index_glob: str = ""
    archive_template: str = ""
    id_modulus: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path.strip():
            raise ConfigError("datasets.whitelist.path must be a non-empty path")
        if not isinstance(self.index_glob, str) or not isinstance(self.archive_template, str):
            raise ConfigError("whitelist index_glob and archive_template must be strings")
        if type(self.id_modulus) is not int or not 0 <= self.id_modulus < 2**63:
            raise ConfigError("whitelist id_modulus must be a non-negative signed 64-bit integer")
        if self.id_modulus and self.index_glob:
            raise ConfigError("whitelist id_modulus and index_glob are mutually exclusive")
        if self.id_modulus and not self.archive_template:
            raise ConfigError("whitelist id_modulus requires archive_template")
        if not self.id_modulus and bool(self.index_glob) != bool(self.archive_template):
            raise ConfigError("whitelist index_glob and archive_template must be set together")
        if self.archive_template:
            try:
                parts = list(string.Formatter().parse(self.archive_template))
            except ValueError as exc:
                raise ConfigError("whitelist archive_template has invalid format syntax") from exc
            fields = [
                (name, spec, conversion) for _, name, spec, conversion in parts if name is not None
            ]
            allowed = {("bucket", "", None), ("bucket", "04d", None)} if self.id_modulus else {
                ("stem", "", None)
            }
            if not fields or any(field not in allowed for field in fields):
                expected = "{bucket} or {bucket:04d}" if self.id_modulus else "{stem}"
                raise ConfigError(f"whitelist archive_template only supports the {expected} field")
            rendered = self.archive_template.format(bucket=0, stem="index")
            for name, value in (
                ("index_glob", self.index_glob), ("archive_template", rendered)
            ):
                if value.startswith(("/", "\\")) or "\\" in value or ":" in value:
                    raise ConfigError(f"whitelist {name} must be a relative POSIX path")
                if ".." in value.split("/"):
                    raise ConfigError(f"whitelist {name} cannot contain '..'")


@dataclass(frozen=True)
class SourceFileConfig:
    """A downloadable source file, with optional publisher integrity metadata."""

    url: str
    filename: str
    checksum: str = ""
    size: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.url, str):
            raise ConfigError("datasets.files.url must be an HTTP(S) URL")
        parsed = urlsplit(self.url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ConfigError("datasets.files.url must be an HTTP(S) URL")
        if (
            not isinstance(self.filename, str) or not self.filename
            or self.filename.startswith(".")
            or any(char in self.filename for char in '/\\:\0')
            or self.filename.endswith((".partial", ".partial.json"))
        ):
            raise ConfigError("datasets.files.filename must be a plain source filename")
        if not isinstance(self.checksum, str) or (self.checksum and not re.fullmatch(
            r"(?:md5:[0-9a-fA-F]{32}|sha256:[0-9a-fA-F]{64})", self.checksum
        )):
            raise ConfigError("datasets.files.checksum must be md5:<hex> or sha256:<hex>")
        if type(self.size) is not int or self.size < 0:
            raise ConfigError("datasets.files.size must be a non-negative byte count")


@dataclass(frozen=True)
class FileListConfig:
    """Publisher CSV containing one source-file URL per row."""

    url: str
    column: str
    checksum: str = ""

    def __post_init__(self) -> None:
        SourceFileConfig(self.url, "file-list.csv", self.checksum)
        if not isinstance(self.column, str) or not self.column.strip():
            raise ConfigError("datasets.file_list.column must be a non-empty CSV column")


@dataclass(frozen=True)
class ArchiveLabelsConfig:
    """Ground truth joined to archive images by filename."""

    path: str
    filename_column: str
    label_column: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.path, str) or not self.path
            or self.path.startswith(("/", "\\"))
            or any(char in self.path for char in "\\:\0")
            or any(part in {"", ".", ".."} for part in self.path.split("/"))
        ):
            raise ConfigError("datasets.archive_labels.path must be a relative source path")
        if any(not isinstance(value, str) or not value.strip()
               for value in (self.filename_column, self.label_column)):
            raise ConfigError("datasets.archive_labels needs filename_column and label_column")


@dataclass(frozen=True)
class WebPSamplingConfig:
    """Dataset-local retention of lossy WebP; lossless images are never sampled."""

    lossy_keep_fraction: float
    seed: int = 42

    def __post_init__(self) -> None:
        if (
            type(self.lossy_keep_fraction) not in (int, float)
            or not 0 <= self.lossy_keep_fraction <= 1
        ):
            raise ConfigError("webp_sampling.lossy_keep_fraction must be a number in [0, 1]")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ConfigError("webp_sampling.seed must be a non-negative signed 64-bit integer")
        object.__setattr__(self, "lossy_keep_fraction", float(self.lossy_keep_fraction))


@dataclass(frozen=True)
class DatasetConfig:
    name: str
    label: str
    repo_id: str = ""
    bucket: str = ""
    path: str = ""
    generator: str = ""
    format: str = "auto"
    image_dir: str = ""
    source_split: str = ""
    revision: str = ""
    allow_patterns: tuple[str, ...] = ()
    keep_archives: bool = False
    allow_delete: bool = False
    assign_split: str = ""
    download_only: bool = False
    images: tuple[ImageColumnConfig, ...] = ()
    row_filter: dict = field(default_factory=dict)
    row_exclude: dict = field(default_factory=dict)
    metadata_file: str = ""
    output_column: str = ""
    multipart_glob: str = ""
    columns: dict = field(default_factory=dict)
    label_map: dict = field(default_factory=dict)
    whitelist: WhitelistConfig | None = None
    files: tuple[SourceFileConfig, ...] = ()
    file_list: FileListConfig | None = None
    archive_labels: ArchiveLabelsConfig | None = None
    webp_sampling: WebPSamplingConfig | None = None

    def __post_init__(self) -> None:
        if self.webp_sampling is not None and not isinstance(self.webp_sampling, WebPSamplingConfig):
            object.__setattr__(
                self, "webp_sampling",
                _build(WebPSamplingConfig, self.webp_sampling, "datasets.webp_sampling"),
            )
        if self.archive_labels is not None and not isinstance(
            self.archive_labels, ArchiveLabelsConfig
        ):
            object.__setattr__(
                self, "archive_labels",
                _build(ArchiveLabelsConfig, self.archive_labels, "datasets.archive_labels"),
            )
        if self.file_list is not None and not isinstance(self.file_list, FileListConfig):
            object.__setattr__(
                self, "file_list", _build(FileListConfig, self.file_list, "datasets.file_list")
            )
        files = tuple(
            entry if isinstance(entry, SourceFileConfig)
            else _build(SourceFileConfig, entry, "datasets.files")
            for entry in self.files
        )
        object.__setattr__(self, "files", files)
        if len({entry.filename.casefold() for entry in files}) != len(files):
            raise ConfigError(f"dataset {self.name!r}: files must have unique filenames")
        if self.whitelist is not None and not isinstance(self.whitelist, WhitelistConfig):
            if not isinstance(self.whitelist, dict):
                raise ConfigError(f"dataset {self.name!r}: whitelist must be a table")
            object.__setattr__(
                self, "whitelist", _build(WhitelistConfig, self.whitelist, "datasets.whitelist")
            )
        object.__setattr__(self, "allow_patterns", tuple(self.allow_patterns))
        images = tuple(
            image if isinstance(image, ImageColumnConfig) else ImageColumnConfig(**image)
            for image in self.images
        )
        object.__setattr__(self, "images", images)
        object.__setattr__(self, "row_filter", dict(self.row_filter))
        row_exclude = {}
        for column, values in dict(self.row_exclude).items():
            if not isinstance(column, str) or not column:
                raise ConfigError(
                    f"dataset {self.name!r}: [datasets.row_exclude] keys must be "
                    "non-empty column names"
                )
            if not isinstance(values, (list, tuple)) or not values:
                raise ConfigError(
                    f"dataset {self.name!r}: row_exclude.{column} must be a "
                    "non-empty array of values"
                )
            row_exclude[column] = tuple(values)
        object.__setattr__(self, "row_exclude", row_exclude)
        if not self.name:
            raise ConfigError("datasets entries need a non-empty name")
        if self.bucket:
            if not isinstance(self.bucket, str):
                raise ConfigError(
                    f"dataset {self.name!r}: bucket must be a valid "
                    "hf://buckets/<namespace>/<bucket>[/<prefix>] URI"
                )
            bucket = self.bucket.rstrip("/")
            object.__setattr__(self, "bucket", bucket)
            prefix = "hf://buckets/"
            remainder = bucket.removeprefix(prefix) if bucket.startswith(prefix) else ""
            parts = remainder.split("/") if remainder else []
            if (
                not bucket.startswith(prefix)
                or any(ch in bucket for ch in ("\\", "\0"))
                or len(parts) < 2
                or any(part.strip() != part or part in {"", ".", ".."} for part in parts)
            ):
                raise ConfigError(
                    f"dataset {self.name!r}: bucket must be a valid "
                    "hf://buckets/<namespace>/<bucket>[/<prefix>] URI"
                )
        if sum(map(bool, (self.repo_id, self.bucket, self.path, self.files, self.file_list))) != 1:
            raise ConfigError(
                f"dataset {self.name!r}: set exactly one of repo_id (HuggingFace), "
                "bucket (HuggingFace Storage Bucket), path (local directory), "
                "files (HTTP downloads), or file_list (publisher CSV)"
            )
        if self.bucket and self.revision:
            raise ConfigError(
                f"dataset {self.name!r}: storage buckets are non-versioned and "
                "do not support revision"
            )
        if self.format not in DATASET_FORMATS:
            raise ConfigError(
                f"dataset {self.name!r}: format must be one of {sorted(DATASET_FORMATS)}"
            )
        if self.webp_sampling is not None and (self.download_only or self.format == "raw"):
            raise ConfigError("webp_sampling requires image materialization, not raw/download_only")
        if self.archive_labels is not None and (self.format != "zip" or self.label != "auto"):
            raise ConfigError("archive_labels requires format = 'zip' and label = 'auto'")
        if self.whitelist is not None:
            if self.bucket:
                raise ConfigError(
                    "whitelist selection does not support storage bucket sources"
                )
            if self.files or self.file_list:
                raise ConfigError("whitelist selection does not support direct HTTP sources")
            if self.format not in {"tar", "webdataset", "imagefolder"}:
                raise ConfigError(
                    f"dataset {self.name!r}: whitelist requires format = 'tar', 'webdataset', "
                    "or a local 'imagefolder'"
                )
            if self.format == "imagefolder" and (
                self.repo_id or self.whitelist.index_glob or self.whitelist.id_modulus
            ):
                raise ConfigError(
                    f"dataset {self.name!r}: whitelisted imagefolder must be local "
                    "and cannot configure archive indexes"
                )
            if self.repo_id and (
                not re.fullmatch(r"[0-9a-fA-F]{40}", self.revision)
                or not (self.whitelist.index_glob or self.whitelist.id_modulus)
            ):
                raise ConfigError(
                    f"dataset {self.name!r}: remote whitelist requires a pinned 40-character "
                    "commit revision and index_glob or id_modulus with archive_template"
                )
        if self.path and self.format == "auto":
            raise ConfigError(
                f"dataset {self.name!r}: local datasets need an explicit format "
                f"({', '.join(sorted(DATASET_FORMATS - {'auto'}))})"
            )
        if self.download_only and self.format != "raw":
            raise ConfigError(
                f"dataset {self.name!r}: download_only datasets must use format = 'raw'"
            )
        if self.format == "raw" and not self.download_only:
            raise ConfigError(
                f"dataset {self.name!r}: format = 'raw' requires download_only = true"
            )
        if self.format == "multipart_zip":
            if not self.multipart_glob or not self.metadata_file or not self.output_column:
                raise ConfigError(
                    f"dataset {self.name!r}: multipart_zip requires multipart_glob, "
                    "metadata_file, and output_column"
                )
        elif self.multipart_glob or self.metadata_file or self.output_column:
            raise ConfigError(
                f"dataset {self.name!r}: multipart_glob/metadata_file/output_column "
                "are only valid with format = 'multipart_zip'"
            )
        if self.assign_split and self.assign_split not in SPLIT_NAMES:
            raise ConfigError(
                f"dataset {self.name!r}: assign_split must be one of {sorted(SPLIT_NAMES)}"
            )

        columns = dict(self.columns)
        # legacy 'column:<name>' syntax feeds the columns table
        if self.label.startswith("column:"):
            columns.setdefault("label", self.label.removeprefix("column:"))
        elif self.label not in {"real", "fake", "folder", "auto", "unknown"}:
            raise ConfigError(
                f"dataset {self.name!r}: label must be 'real', 'fake', 'folder', "
                "'auto', 'unknown', or 'column:<name>'"
            )
        if self.generator.startswith("column:"):
            columns.setdefault("generator", self.generator.removeprefix("column:"))

        unknown_roles = sorted(set(columns) - COLUMN_ROLES)
        if unknown_roles:
            raise ConfigError(
                f"dataset {self.name!r}: [datasets.columns] keys must be within "
                f"{sorted(COLUMN_ROLES)}, got {unknown_roles}"
            )
        if any(not isinstance(v, str) or not v for v in columns.values()):
            raise ConfigError(
                f"dataset {self.name!r}: [datasets.columns] values must be column names"
            )
        object.__setattr__(self, "columns", columns)
        if images and "image" in columns:
            raise ConfigError(
                f"dataset {self.name!r}: set either columns.image or images, not both"
            )

        label_map = {}
        for key, value in dict(self.label_map).items():
            if value not in {"real", "fake"}:
                raise ConfigError(
                    f"dataset {self.name!r}: [datasets.label_map] values must be "
                    f"'real' or 'fake', got {key!r} = {value!r}"
                )
            label_map[str(key).strip().lower()] = value
        object.__setattr__(self, "label_map", label_map)

    @property
    def is_local(self) -> bool:
        return bool(self.path)

    @property
    def in_place(self) -> bool:
        """Local imagefolder datasets are scanned in place; their files are only
        physically deleted when allow_delete is set."""
        return self.is_local and self.format == "imagefolder"

    @property
    def label_column(self) -> str | None:
        return self.columns.get("label")

    @property
    def generator_column(self) -> str | None:
        return self.columns.get("generator")

    @property
    def image_column(self) -> str | None:
        return self.columns.get("image")

    @property
    def split_column(self) -> str | None:
        return self.columns.get("split")


@dataclass(frozen=True)
class Config:
    runtime: RuntimeConfig
    download: DownloadConfig = field(default_factory=DownloadConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    filters: FiltersConfig = field(default_factory=FiltersConfig)
    dedup: DedupConfig = field(default_factory=DedupConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    balance: BalanceConfig = field(default_factory=BalanceConfig)
    daft: DaftConfig = field(default_factory=DaftConfig)
    datasets: tuple[DatasetConfig, ...] = ()


def _build(cls: type, data: dict[str, Any], section: str) -> Any:
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ConfigError(f"Unknown key(s) in [{section}]: {unknown}")
    try:
        return cls(**data)
    except TypeError as exc:
        raise ConfigError(f"[{section}]: {exc}") from exc


def load_config(path: Path | str, overrides: dict[str, Any] | None = None) -> Config:
    """Load and validate a TOML config. `overrides` patches [runtime] keys."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    with path.open("rb") as handle:
        raw = tomllib.load(handle)

    runtime_raw = raw.pop("runtime", None)
    if not isinstance(runtime_raw, dict):
        raise ConfigError("Config must contain a [runtime] table with work_dir and data_dir")
    if overrides:
        runtime_raw.update({k: v for k, v in overrides.items() if v is not None})

    datasets_raw = raw.pop("datasets", [])
    if not isinstance(datasets_raw, list):
        raise ConfigError("[[datasets]] must be an array of tables")

    sections = {
        "download": DownloadConfig,
        "storage": StorageConfig,
        "filters": FiltersConfig,
        "dedup": DedupConfig,
        "embedding": EmbeddingConfig,
        "clustering": ClusteringConfig,
        "balance": BalanceConfig,
        "daft": DaftConfig,
    }
    parsed: dict[str, Any] = {}
    for key, cls in sections.items():
        section_raw = raw.pop(key, {})
        if not isinstance(section_raw, dict):
            raise ConfigError(f"[{key}] must be a table")
        parsed[key] = _build(cls, section_raw, key)

    if raw:
        raise ConfigError(f"Unknown top-level section(s): {sorted(raw)}")

    for i, entry in enumerate(datasets_raw):
        if isinstance(entry, dict) and "split" in entry:
            raise ConfigError(
                f"datasets[{i}]: 'split' was renamed. Use source_split to pick which "
                "HF split to download, or assign_split to force the whole dataset "
                "into an output split (train/val/test)."
            )
    datasets = tuple(
        _build(DatasetConfig, entry, f"datasets[{i}]") for i, entry in enumerate(datasets_raw)
    )
    datasets = tuple(
        dataclasses.replace(
            ds,
            whitelist=dataclasses.replace(
                ds.whitelist,
                path=str((path.resolve().parent / ds.whitelist.path).resolve()),
            ),
        )
        if ds.whitelist is not None and not Path(ds.whitelist.path).is_absolute()
        else ds
        for ds in datasets
    )
    names = [ds.name for ds in datasets]
    if len(names) != len(set(names)):
        raise ConfigError("Dataset names must be unique")

    return Config(
        runtime=_build(RuntimeConfig, runtime_raw, "runtime"),
        datasets=datasets,
        **parsed,
    )
