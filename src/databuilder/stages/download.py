from __future__ import annotations

import bisect
import io
import json
import logging
import os
import tarfile
import time
import zipfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ..archive_selection import download_archive_source, prepare_filtered_source
from ..config import ConfigError, DatasetConfig, ImageColumnConfig
from ..selection_state import (
    prepare_dataset_selection,
    validate_dataset_selection,
    webp_sampling_signature,
)
from ..state import RunContext
from ..utils import IMAGE_SUFFIXES, normalize_relpath, safe_name, sniff_extension
from ..wds import (
    ArchiveMetadataWriter,
    DatasetShardWriter,
    archive_raw_snapshot,
    atomic_json,
    copy_stream,
    is_webdataset,
    load_marker,
    remove_empty_directories,
    remove_tree_contents,
)
from ..webp_sampling import WebPSampler
from ..whitelist import Whitelist, selection_identity
from ..whitelist_pool import WhitelistPool
from .common import (
    MATERIALIZED_MARKER,
    config_layout,
    iter_dataset_images,
    label_from_value,
    load_layout,
    resolve_meta,
)

log = logging.getLogger("databuilder.download")
SOURCE_READY = ".source-ready.json"

LABEL_COLUMN_CANDIDATES = ("label", "label_name", "class", "category", "target", "cls")
GENERATOR_COLUMN_CANDIDATES = (
    "generator",
    "model",
    "model_name",
    "source_model",
    "source",
    "source_dataset",
)
SPLIT_COLUMN_CANDIDATES = ("split", "subset", "partition")


@dataclass(frozen=True)
class ColumnMap:
    """Resolved (explicit or automatched) roles for a single-image table."""

    image: str
    image_kind: str
    label: str | None
    generator: str | None
    split: str | None


@dataclass(frozen=True)
class TableMap:
    images: tuple[ImageColumnConfig, ...]
    label: str | None
    generator: str | None
    split: str | None


def run(ctx: RunContext) -> None:
    """Acquire sources only; headerscan prepares their canonical image storage."""
    if ctx.rank != 0:
        raise RuntimeError("download.run must only be invoked on rank 0")
    for ds in sorted(ctx.cfg.datasets, key=lambda item: item.name):
        target = ctx.data_dir / ds.name
        identity = selection_identity(ds)
        validate_dataset_selection(ds, target, identity)
        marker = load_marker(target)
        if is_webdataset(target) or marker.get("storage") == "raw_tar":
            log.info("dataset %r already prepared, skipping download", ds.name)
            continue
        if marker.get("state") == "compacting":
            raise RuntimeError(f"dataset {ds.name!r} has interrupted shard compaction")
        if ctx.dry_run:
            log.info(
                "dry-run: would acquire %r (%s)", ds.name, ds.repo_id or ds.bucket or ds.path
            )
            continue
        # Completed legacy output can be converted in stage two without fetching
        # its source again. Do not enumerate/filter image members during download.
        if marker and marker.get("storage_version") != 2:
            source = target
        elif ds.whitelist and ds.format in {"tar", "webdataset"} and not ds.is_local:
            source = download_archive_source(ctx, ds).root
        else:
            source, _ = _source_directory(ctx, ds, allow_download=True)
        prepare_dataset_selection(ds, target, identity)
        atomic_json(target / SOURCE_READY, {
            "source": str(source.absolute()), "request": _source_request(ds),
        })
        log.info("dataset %r downloaded; filtering/conversion deferred to headerscan", ds.name)


def materialize_downloads(ctx: RunContext, *, ready_only: bool = False) -> None:
    """Prepare downloaded sources offline on rank zero at the start of headerscan."""
    if ctx.rank != 0:
        raise RuntimeError("dataset materialization must only be invoked on rank 0")
    for ds in sorted(ctx.cfg.datasets, key=lambda item: item.name):
        target = ctx.data_dir / ds.name
        if ready_only and not (target / SOURCE_READY).is_file():
            continue
        receipt = _source_receipt(ds, target)
        identity = selection_identity(ds, verify=True)
        validate_dataset_selection(ds, target, identity)
        marker = load_marker(target)
        if is_webdataset(target) or marker.get("storage") == "raw_tar":
            log.info("dataset %r already prepared, skipping", ds.name)
            continue
        if marker.get("storage") == "webdataset" and marker.get("state") == "compacting":
            raise RuntimeError(
                f"dataset {ds.name!r} has interrupted shard compaction; run "
                "`databuilder storage compact --config <config>` before the pipeline"
            )
        loose_root = target if target.is_dir() else None
        has_loose = loose_root is not None and next(iter_dataset_images(loose_root, ds), None)
        # A v1 marker means the old loose materialization completed. Pack it
        # without consulting Hugging Face, then remove any redundant snapshot.
        if has_loose and marker and marker.get("storage_version") != 2:
            if ctx.dry_run:
                log.info("dry-run: would migrate completed loose dataset %r", ds.name)
                continue
            stats = migrate_loose_dataset(ctx, ds, target)
            _cleanup_remote_state(ctx, ds)
            log.info("dataset %r migrated to WebDataset: %s", ds.name, stats)
            continue
        if ctx.dry_run:
            log.info("dry-run: would prepare downloaded dataset %r", ds.name)
            continue
        if ds.download_only and marker and marker.get("storage_version") != 2:
            stats = archive_raw_snapshot(target, target, ds.name)
            _remove_legacy_raw_files(target)
            atomic_json(target / MATERIALIZED_MARKER, stats)
            _cleanup_remote_state(ctx, ds)
            continue
        if ds.whitelist and ds.format in {"tar", "webdataset"}:
            prepared = prepare_filtered_source(
                ctx, ds, allow_download=False, workers=ctx.workers,
            )
            stats = _materialize(
                ctx, ds, prepared.root, target,
                archive_paths=prepared.archives, selection_stats=prepared.stats,
            )
            _cleanup_remote_state(ctx, ds)
            log.info("dataset %r prepared with whitelist: %s", ds.name, stats)
            continue
        source_dir, cleanup_source = _source_directory(ctx, ds, allow_download=False)
        if receipt and source_dir.resolve() != Path(receipt["source"]).resolve():
            raise ConfigError(f"dataset {ds.name!r}: acquired source differs; rerun download")
        if ds.download_only:
            stats = archive_raw_snapshot(source_dir, target, ds.name)
            atomic_json(target / MATERIALIZED_MARKER, stats)
        else:
            stats = _materialize(ctx, ds, source_dir, target)
        if cleanup_source and not ctx.cfg.download.retain_snapshots:
            remove_tree_contents(source_dir)
        if not ctx.cfg.download.retain_xet_cache:
            remove_tree_contents(_staging_root(ctx) / ".hf_xet")
        log.info("dataset %r prepared: %s", ds.name, stats)


def _source_request(ds: DatasetConfig) -> dict:
    """Pin acquisition inputs even for datasets without a whitelist policy."""
    return {
        "repo_id": ds.repo_id,
        **({"bucket": ds.bucket} if ds.bucket else {}),
        "revision": ds.revision,
        "local_source": str(Path(ds.path).absolute()) if ds.path else "",
        "format": ds.format, "allow_patterns": list(ds.allow_patterns),
        "files": [vars(entry) for entry in ds.files],
        "file_list": vars(ds.file_list) if ds.file_list else None,
    }


def _source_receipt(ds: DatasetConfig, target: Path) -> dict | None:
    path = target / SOURCE_READY
    if not path.exists():
        return None
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"dataset {ds.name!r}: invalid download receipt at {path}") from exc
    if (
        not isinstance(receipt, dict)
        or receipt.get("request") != _source_request(ds)
        or not isinstance(receipt.get("source"), str)
    ):
        raise ConfigError(f"dataset {ds.name!r}: acquired source changed; rerun download")
    return receipt


def _staging_root(ctx: RunContext) -> Path:
    return ctx.cfg.download.staging_dir or (ctx.data_dir / ".databuilder-staging")


def _snapshot_candidates(ctx: RunContext, ds: DatasetConfig) -> tuple[Path, ...]:
    if ds.files or ds.file_list:
        from ..http_source import staging_path

        return (staging_path(ctx, ds),)
    return (
        ctx.data_dir / ".hf_snapshots" / ds.name,
        _staging_root(ctx) / ".hf_snapshots" / ds.name,
    )


def _directory_has_files(path: Path) -> bool:
    return path.is_dir() and any(item.is_file() for item in path.rglob("*"))


def _source_directory(
    ctx: RunContext, ds: DatasetConfig, *, allow_download: bool
) -> tuple[Path, bool]:
    if ds.is_local:
        return Path(ds.path), False
    if ds.files or ds.file_list:
        from ..http_source import prepare_source

        return prepare_source(ctx, ds, allow_download=allow_download), True
    existing = next(
        (candidate for candidate in _snapshot_candidates(ctx, ds)
         if _directory_has_files(candidate)),
        None,
    )
    if not allow_download:
        if existing is not None:
            log.info("dataset %r: using existing snapshot %s", ds.name, existing)
            return existing, True
        raise FileNotFoundError(f"dataset {ds.name!r}: no local snapshot exists")

    staging = _staging_root(ctx)
    # A partial snapshot is not a complete dataset. Let Hugging Face reuse its
    # cache and fetch missing selected files, including CSV label sidecars.
    local_dir = existing or staging / ".hf_snapshots" / ds.name
    xet_cache = staging / ".hf_xet"
    local_dir.mkdir(parents=True, exist_ok=True)
    xet_cache.mkdir(parents=True, exist_ok=True)
    # Only relocate Xet's cache. All transfer tuning, including high-performance
    # mode, remains at huggingface_hub/user environment defaults.
    os.environ["HF_XET_CACHE"] = str(xet_cache)
    if ds.bucket:
        from huggingface_hub import sync_bucket

        sync_bucket(
            source=ds.bucket,
            dest=str(local_dir),
            delete=True,
            include=list(ds.allow_patterns) or None,
        )
        if not _directory_has_files(local_dir):
            raise ConfigError(
                f"dataset {ds.name!r}: no files matched bucket source {ds.bucket!r}"
            )
        return local_dir, True
    from huggingface_hub import snapshot_download

    source_dir = Path(
        snapshot_download(
            repo_id=ds.repo_id,
            repo_type="dataset",
            revision=ds.revision or None,
            local_dir=local_dir,
            allow_patterns=list(ds.allow_patterns) or None,
            max_workers=ctx.cfg.download.max_workers,
        )
    )
    return source_dir, True


def _new_writer(ctx: RunContext, ds: DatasetConfig, target: Path) -> DatasetShardWriter:
    return DatasetShardWriter(
        target,
        ds.name,
        target_shard_bytes=ctx.cfg.storage.target_shard_bytes,
        max_samples_per_shard=ctx.cfg.storage.max_samples_per_shard,
    )


class _SamplingWriter:
    """Filter encoded images before they reach the canonical shard writer."""

    def __init__(self, writer: DatasetShardWriter, sampler: WebPSampler) -> None:
        self.writer = writer
        self.sampler = sampler
        self.root = writer.root

    def add(self, data: bytes, logical_path: str, label: str, generator: str, **kwargs) -> bool:
        if not self.sampler.allows(data, logical_path):
            return False
        return self.writer.add(data, logical_path, label, generator, **kwargs)


_ImageWriter = DatasetShardWriter | _SamplingWriter


def _materialize(
    ctx: RunContext, ds: DatasetConfig, source_dir: Path, target: Path,
    *, archive_paths: tuple[Path, ...] | None = None, selection_stats: dict | None = None,
) -> dict:
    identity = selection_identity(ds)
    prepare_dataset_selection(ds, target, identity)
    writer = _new_writer(ctx, ds, target)
    # Recover any loose files written by an interrupted pre-WDS materializer.
    if not ds.whitelist and not ds.archive_labels and not ds.webp_sampling:
        _pack_loose_into(ctx, ds, target, writer)

    sampler = WebPSampler(
        dataset=ds.name, lossy_keep_fraction=ds.webp_sampling.lossy_keep_fraction,
        seed=ds.webp_sampling.seed,
    ) if ds.webp_sampling is not None else None
    sink = _SamplingWriter(writer, sampler) if sampler is not None else writer

    fmt = ds.format if ds.format != "auto" else _detect_format(source_dir)
    log.info("dataset %r: format=%s source=%s", ds.name, fmt, source_dir)
    target.mkdir(parents=True, exist_ok=True)
    try:
        if fmt == "parquet":
            stats = _materialize_parquet(ctx, ds, source_dir, sink)
        elif fmt == "arrow":
            stats = _materialize_arrow(ctx, ds, source_dir, sink)
        elif fmt == "jsonl":
            stats = _materialize_jsonl(ctx, ds, source_dir, sink)
        elif fmt == "zip":
            stats = _materialize_zip(ds, source_dir, sink)
        elif fmt in {"tar", "webdataset", "multipart_tar"}:
            if ds.whitelist:
                with WhitelistPool(ds, ctx.workers) as whitelist_pool:
                    stats = _materialize_tar(
                        ds, source_dir, sink, fmt,
                        archive_paths=archive_paths, whitelist_pool=whitelist_pool,
                    )
            else:
                stats = _materialize_tar(ds, source_dir, sink, fmt)
        elif fmt == "multipart_zip":
            stats = _materialize_multipart_zip(ds, source_dir, sink)
        elif fmt == "imagefolder":
            stats = _materialize_imagefolder(ds, source_dir, sink, workers=ctx.workers)
        else:
            raise ConfigError(
                f"dataset {ds.name!r}: unsupported materialization format {fmt!r}"
            )
        if identity is not None:
            stats.update(selection_stats or {})
            stats["whitelist"] = identity
        if sampler is not None:
            stats["webp_sampling"] = {
                **webp_sampling_signature(ds), "count_scope": "materialization_pass",
                "counts": dict(sampler.stats),
            }
            log.info("dataset %r WebP sampling: %s", ds.name, sampler.stats)
        result = writer.finalize(stats)
        remove_empty_directories(target)
        return result
    except Exception:
        writer.close()
        raise


def _pack_loose_into(
    ctx: RunContext,
    ds: DatasetConfig,
    root: Path,
    writer: DatasetShardWriter,
) -> int:
    """Pack legacy materialized images, deleting each only after shard commit."""
    if not root.is_dir():
        return 0
    layout = load_layout(ctx.cfg, ds)
    packed = 0
    for path in iter_dataset_images(root, ds):
        relative = normalize_relpath(path.relative_to(root))
        logical = f"{ds.name}/{relative}"
        label, generator = resolve_meta(ds, tuple(Path(relative).parts), layout)
        if writer.add(
            path.read_bytes(),
            logical,
            label,
            generator,
            metadata={"migrated_from": relative},
            delete_source=path,
        ):
            packed += 1
    return packed


def migrate_loose_dataset(ctx: RunContext, ds: DatasetConfig, target: Path) -> dict:
    if ds.whitelist or ds.archive_labels or ds.webp_sampling:
        raise ConfigError(
            f"dataset {ds.name!r}: cannot migrate loose output with a whitelist, "
            "archive labels, or WebP sampling; "
            "rebuild from the configured source into a fresh output"
        )
    writer = _new_writer(ctx, ds, target)
    try:
        packed = _pack_loose_into(ctx, ds, target, writer)
        result = writer.finalize({"format": "legacy_loose", "migrated": packed})
        remove_empty_directories(target)
        return result
    except Exception:
        writer.close()
        raise


def _cleanup_remote_state(ctx: RunContext, ds: DatasetConfig) -> None:
    if ds.is_local:
        return
    if not ctx.cfg.download.retain_snapshots:
        for path in _snapshot_candidates(ctx, ds):
            remove_tree_contents(path)
    if not ctx.cfg.download.retain_xet_cache:
        remove_tree_contents(_staging_root(ctx) / ".hf_xet")
        remove_tree_contents(ctx.data_dir / ".hf_xet")


def inventory(ctx: RunContext) -> list[dict]:
    """Classify local dataset state without making any network calls."""
    rows: list[dict] = []
    for ds in sorted(ctx.cfg.datasets, key=lambda item: item.name):
        target = ctx.data_dir / ds.name
        marker = load_marker(target)
        loose = target.is_dir() and next(iter_dataset_images(target, ds), None) is not None
        snapshots = [str(path) for path in _snapshot_candidates(ctx, ds) if _directory_has_files(path)]
        if is_webdataset(target):
            status = "webdataset_complete"
        elif marker.get("storage") == "webdataset" and marker.get("state") == "compacting":
            status = "webdataset_compacting"
        elif marker.get("storage") == "raw_tar":
            status = "raw_tar_complete"
        elif loose and marker:
            status = "loose_complete"
        elif loose and snapshots:
            status = "loose_partial_with_snapshot"
        elif loose:
            status = "loose_only"
        elif snapshots:
            status = "snapshot_only"
        elif ds.is_local and _directory_has_files(Path(ds.path)):
            status = "local_source"
        elif ds.download_only and target.is_dir() and marker:
            status = "raw_snapshot_legacy"
        else:
            status = "missing"
        rows.append(
            {
                "dataset": ds.name,
                "status": status,
                "target": str(target),
                "snapshots": snapshots,
            }
        )
    return rows


def migrate_existing(ctx: RunContext) -> list[dict]:
    """Convert only local state. This function never calls Hugging Face."""
    results: list[dict] = []
    for ds in sorted(ctx.cfg.datasets, key=lambda item: item.name):
        target = ctx.data_dir / ds.name
        identity = selection_identity(ds, verify=True)
        validate_dataset_selection(ds, target, identity)
        marker = load_marker(target)
        if is_webdataset(target) or marker.get("storage") == "raw_tar":
            results.append({"dataset": ds.name, "status": "already_complete"})
            continue
        if marker.get("storage") == "webdataset" and marker.get("state") == "compacting":
            results.append({"dataset": ds.name, "status": "compaction_in_progress"})
            continue
        if ds.whitelist and ds.format in {"tar", "webdataset"}:
            try:
                prepared = prepare_filtered_source(ctx, ds, allow_download=False)
            except FileNotFoundError:
                results.append({"dataset": ds.name, "status": "needs_download"})
                continue
            stats = _materialize(
                ctx, ds, prepared.root, target,
                archive_paths=prepared.archives, selection_stats=prepared.stats,
            )
            _cleanup_remote_state(ctx, ds)
            results.append({"dataset": ds.name, "status": "migrated", **stats})
            continue
        loose = target.is_dir() and next(iter_dataset_images(target, ds), None) is not None
        if ds.download_only and target.is_dir() and marker and not loose:
            stats = archive_raw_snapshot(target, target, ds.name)
            _remove_legacy_raw_files(target)
            atomic_json(target / MATERIALIZED_MARKER, stats)
            _cleanup_remote_state(ctx, ds)
            results.append({"dataset": ds.name, "status": "migrated", **stats})
            continue
        try:
            source, cleanup_source = _source_directory(ctx, ds, allow_download=False)
        except FileNotFoundError:
            source = None
            cleanup_source = False
        if loose and marker and source is None:
            stats = migrate_loose_dataset(ctx, ds, target)
        elif source is not None:
            if ds.download_only:
                stats = archive_raw_snapshot(source, target, ds.name)
                atomic_json(target / MATERIALIZED_MARKER, stats)
            else:
                stats = _materialize(ctx, ds, source, target)
            if cleanup_source and not ctx.cfg.download.retain_snapshots:
                remove_tree_contents(source)
        elif loose:
            # Preserve every locally available image. The marker records that
            # this was a loose-only recovery so inventory remains explicit.
            stats = migrate_loose_dataset(ctx, ds, target)
            stats["recovered_from"] = "loose_only"
            atomic_json(target / MATERIALIZED_MARKER, stats)
        else:
            results.append({"dataset": ds.name, "status": "needs_download"})
            continue
        _cleanup_remote_state(ctx, ds)
        results.append({"dataset": ds.name, "status": "migrated", **stats})
    return results


def _remove_legacy_raw_files(target: Path) -> None:
    """Remove old raw snapshot files but retain the committed raw tar."""
    target = target.resolve()
    raw = (target / "raw").resolve()
    for path in sorted(target.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        resolved = path.resolve()
        if (
            resolved == raw or resolved.is_relative_to(raw)
            or path.name in {MATERIALIZED_MARKER, SOURCE_READY}
        ):
            continue
        if path.is_file() or path.is_symlink():
            path.unlink(missing_ok=True)
        elif path.is_dir():
            try:
                path.rmdir()
            except OSError:
                pass


def _detect_format(snapshot_dir: Path) -> str:
    if any(snapshot_dir.rglob("*.parquet")):
        return "parquet"
    if any(snapshot_dir.rglob("*.arrow")):
        return "arrow"
    if any(snapshot_dir.rglob("*.jsonl")):
        return "jsonl"
    if any(snapshot_dir.rglob("*.zip")):
        return "zip"
    if _tar_files(snapshot_dir):
        return "tar"
    if any(p.suffix.lower() in IMAGE_SUFFIXES for p in snapshot_dir.rglob("*") if p.is_file()):
        return "imagefolder"
    raise RuntimeError(
        f"Could not auto-detect layout under {snapshot_dir}. "
        "Set format and/or image_dir for this dataset in the config."
    )


def _find_image_column(schema: pa.Schema) -> tuple[str | None, str]:
    preferred = ("image", "img", "picture", "photo")
    struct_cols: list[str] = []
    binary_cols: list[str] = []
    for field in schema:
        if pa.types.is_struct(field.type):
            child_names = {child.name for child in field.type}
            if "bytes" in child_names or "path" in child_names:
                struct_cols.append(field.name)
        elif pa.types.is_binary(field.type) or pa.types.is_large_binary(field.type):
            binary_cols.append(field.name)
    for name in preferred:
        if name in struct_cols:
            return name, "struct"
        if name in binary_cols:
            return name, "binary"
    if struct_cols:
        return struct_cols[0], "struct"
    if binary_cols:
        return binary_cols[0], "binary"
    return None, ""


def _image_kind(schema: pa.Schema, name: str) -> str:
    field_type = schema.field(name).type
    if pa.types.is_string(field_type) or pa.types.is_large_string(field_type):
        return "auto"
    if pa.types.is_struct(field_type):
        return "struct"
    return "binary"


def _automatch(schema_names: set[str], candidates: tuple[str, ...]) -> str | None:
    return next((name for name in candidates if name in schema_names), None)


def _require(ds: DatasetConfig, names: set[str], role: str, column: str | None) -> str:
    if column is None:
        raise ConfigError(
            f"dataset {ds.name!r}: could not automatch the {role} column. "
            f"Available columns: {sorted(names)}. "
            f'Set columns.{role} = "<name>" explicitly in the config.'
        )
    if column not in names:
        raise ConfigError(
            f"dataset {ds.name!r}: columns.{role} = {column!r} not in schema "
            f"{sorted(names)}"
        )
    return column


def resolve_columns(ds: DatasetConfig, schema: pa.Schema) -> ColumnMap:
    """Resolve single-image column roles; explicit config wins over automatch."""
    names = set(schema.names)
    image = _require(ds, names, "image", ds.image_column or _find_image_column(schema)[0])
    if ds.label == "folder":
        raise ConfigError(
            f"dataset {ds.name!r}: label = 'folder' is not valid for tabular datasets; "
            "use a label column or a static 'real'/'fake' label."
        )
    label: str | None = None
    if ds.label_column:
        label = _require(ds, names, "label", ds.label_column)
    elif ds.label == "auto":
        label = _require(ds, names, "label", _automatch(names, LABEL_COLUMN_CANDIDATES))

    generator: str | None = None
    if ds.generator_column:
        generator = _require(ds, names, "generator", ds.generator_column)
    elif not ds.generator:
        generator = _automatch(names, GENERATOR_COLUMN_CANDIDATES)

    split: str | None = None
    if ds.source_split:
        split = ds.split_column or _automatch(names, SPLIT_COLUMN_CANDIDATES)
        if ds.split_column:
            split = _require(ds, names, "split", split)
    return ColumnMap(image, _image_kind(schema, image), label, generator, split)


def _resolve_table(ds: DatasetConfig, schema: pa.Schema) -> TableMap:
    if not ds.images:
        single = resolve_columns(ds, schema)
        return TableMap(
            (
                ImageColumnConfig(
                    column=single.image,
                    kind="auto" if single.image_kind == "auto" else "embedded",
                ),
            ),
            single.label,
            single.generator,
            single.split,
        )
    names = set(schema.names)
    for spec in ds.images:
        _require(ds, names, "image", spec.column)
        if spec.generator_column:
            _require(ds, names, "generator", spec.generator_column)
    if ds.label == "folder":
        raise ConfigError(f"dataset {ds.name!r}: label = 'folder' is invalid for tables")
    label = ds.label_column
    if label:
        _require(ds, names, "label", label)
    elif ds.label == "auto":
        label = _require(ds, names, "label", _automatch(names, LABEL_COLUMN_CANDIDATES))
    generator = ds.generator_column
    if generator:
        _require(ds, names, "generator", generator)
    elif not ds.generator:
        generator = _automatch(names, GENERATOR_COLUMN_CANDIDATES)
    split = None
    if ds.source_split:
        split = ds.split_column or _automatch(names, SPLIT_COLUMN_CANDIDATES)
        if ds.split_column:
            _require(ds, names, "split", split)
    for column in (*ds.row_filter, *ds.row_exclude):
        _require(ds, names, "row filter", column)
    return TableMap(ds.images, label, generator, split)


def _is_excluded(value: object, excluded: tuple[object, ...]) -> bool:
    """Match excluded strings case-insensitively; preserve exact matching otherwise."""
    if isinstance(value, str):
        folded = value.casefold()
        return any(isinstance(item, str) and item.casefold() == folded for item in excluded)
    return value in excluded


class _RowMaterializer:
    def __init__(
        self,
        ctx: RunContext,
        ds: DatasetConfig,
        writer: _ImageWriter,
        source_dir: Path,
        mapping: TableMap,
    ) -> None:
        self.ctx = ctx
        self.ds = ds
        self.writer = writer
        self.source_dir = source_dir
        self.mapping = mapping
        self.written = 0
        self.added = 0
        self.skipped = 0
        self.filtered = 0

    @property
    def layout(self) -> dict[str, bool]:
        generator_dir = bool(
            self.mapping.generator
            or any(spec.generator or spec.generator_column for spec in self.mapping.images)
        )
        return {"label_dir": self.mapping.label is not None, "generator_dir": generator_dir}

    def add(self, row: dict, file_idx: int, source_path: Path) -> None:
        if any(row.get(column) != expected for column, expected in self.ds.row_filter.items()):
            self.filtered += 1
            return
        if any(
            _is_excluded(row.get(column), excluded)
            for column, excluded in self.ds.row_exclude.items()
        ):
            self.filtered += 1
            return
        if (
            self.mapping.split
            and self.ds.source_split
            and str(row.get(self.mapping.split)) != self.ds.source_split
        ):
            self.filtered += 1
            return
        for image_idx, spec in enumerate(self.mapping.images):
            data = _encoded_bytes(
                self.ctx, row.get(spec.column), spec.kind, source_path, self.source_dir
            )
            if data is None:
                self.skipped += 1
                continue
            parts: list[str] = []
            raw_label = None
            if self.mapping.label:
                raw_label = row.get(self.mapping.label)
                parts.append(safe_name(raw_label).lower())
            generator = None
            if spec.generator:
                generator = spec.generator
            elif spec.generator_column:
                generator = row.get(spec.generator_column)
            elif self.mapping.generator:
                generator = row.get(self.mapping.generator)
            if self.layout["generator_dir"]:
                # Dynamic generator columns are legitimately null for real rows.
                # Keep that provenance explicit instead of turning the legacy
                # `column:<name>` config syntax into a literal directory name.
                parts.append(safe_name(generator))
            suffix = f"_i{image_idx}" if len(self.mapping.images) > 1 else ""
            name = (
                f"{self.ds.name}_{file_idx:05d}_{self.written:09d}{suffix}"
                f"{sniff_extension(data)}"
            )
            relative = normalize_relpath(Path(*parts, name))
            logical = f"{self.ds.name}/{relative}"
            if raw_label is not None:
                label = label_from_value(self.ds, str(raw_label)) or str(raw_label).lower()
            else:
                label = self.ds.label if self.ds.label in {"real", "fake"} else "unknown"
            final_generator = (
                safe_name(generator)
                if self.layout["generator_dir"]
                else (self.ds.generator or self.ds.name)
            )
            source_split = str(row.get(self.mapping.split) or "") if self.mapping.split else ""
            source_meta = {
                "source_file": normalize_relpath(source_path.relative_to(self.source_dir)),
                "image_column": spec.column,
            }
            if self.writer.add(
                data,
                logical,
                label,
                final_generator,
                source_split=source_split,
                metadata=source_meta,
            ):
                self.added += 1
            self.written += 1

    def stats(self, fmt: str) -> dict:
        return {
            "format": fmt,
            "written_from_source": self.added,
            "skipped": self.skipped,
            "filtered": self.filtered,
            "layout": self.layout,
        }


def _selected_columns(ds: DatasetConfig, mapping: TableMap) -> list[str]:
    columns = [spec.column for spec in mapping.images]
    columns += [spec.generator_column for spec in mapping.images if spec.generator_column]
    columns += [mapping.label, mapping.generator, mapping.split]
    columns += list(ds.row_filter)
    columns += list(ds.row_exclude)
    return list(dict.fromkeys(column for column in columns if column))


def _materialize_parquet(
    ctx: RunContext, ds: DatasetConfig, source_dir: Path, shard_writer: _ImageWriter
) -> dict:
    files = sorted(source_dir.rglob("*.parquet"))
    if not files:
        raise ConfigError(f"dataset {ds.name!r}: no parquet files under {source_dir}")
    if ds.source_split:
        matched = [path for path in files if ds.source_split in path.name]
        files = matched or files
    mapping = _resolve_table(ds, pq.ParquetFile(files[0]).schema_arrow)
    writer = _RowMaterializer(ctx, ds, shard_writer, source_dir, mapping)
    columns = _selected_columns(ds, mapping)
    log.info("dataset %r: resolved table columns %s", ds.name, mapping)
    for file_idx, parquet_path in enumerate(files):
        reader = pq.ParquetFile(parquet_path)
        missing = sorted(set(columns) - set(reader.schema_arrow.names))
        if missing:
            raise ConfigError(f"dataset {ds.name!r}: {parquet_path.name} misses {missing}")
        for batch in reader.iter_batches(batch_size=256, columns=columns):
            for row in batch.to_pylist():
                writer.add(row, file_idx, parquet_path)
    return writer.stats("parquet")


def _open_arrow(path: Path):
    source = pa.memory_map(str(path), "r")
    try:
        return source, pa.ipc.open_stream(source)
    except pa.ArrowInvalid:
        source.seek(0)
        return source, pa.ipc.open_file(source)


def _materialize_arrow(
    ctx: RunContext, ds: DatasetConfig, source_dir: Path, shard_writer: _ImageWriter
) -> dict:
    files = sorted(source_dir.rglob("*.arrow"))
    if not files:
        raise ConfigError(f"dataset {ds.name!r}: no Arrow files under {source_dir}")
    first_source, first_reader = _open_arrow(files[0])
    try:
        mapping = _resolve_table(ds, first_reader.schema)
    finally:
        first_source.close()
    columns = _selected_columns(ds, mapping)
    writer = _RowMaterializer(ctx, ds, shard_writer, source_dir, mapping)
    for file_idx, arrow_path in enumerate(files):
        source, reader = _open_arrow(arrow_path)
        try:
            missing = sorted(set(columns) - set(reader.schema.names))
            if missing:
                raise ConfigError(f"dataset {ds.name!r}: {arrow_path.name} misses {missing}")
            batches = reader if isinstance(reader, pa.ipc.RecordBatchStreamReader) else (
                reader.get_batch(i) for i in range(reader.num_record_batches)
            )
            for batch in batches:
                for row in batch.select(columns).to_pylist():
                    writer.add(row, file_idx, arrow_path)
        finally:
            source.close()
    return writer.stats("arrow")


def _materialize_jsonl(
    ctx: RunContext, ds: DatasetConfig, source_dir: Path, shard_writer: _ImageWriter
) -> dict:
    files = sorted(source_dir.rglob("*.jsonl"))
    if not files:
        raise ConfigError(f"dataset {ds.name!r}: no JSONL files under {source_dir}")
    if not ds.images:
        raise ConfigError(f"dataset {ds.name!r}: jsonl requires an images mapping")
    # JSON is schemaless, so validate against a synthetic schema made from the config.
    fields = set(_selected_columns(ds, TableMap(ds.images, ds.label_column, ds.generator_column, None)))
    schema = pa.schema((name, pa.string()) for name in sorted(fields))
    mapping = _resolve_table(ds, schema)
    writer = _RowMaterializer(ctx, ds, shard_writer, source_dir, mapping)
    for file_idx, jsonl_path in enumerate(files):
        with jsonl_path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ConfigError(
                        f"dataset {ds.name!r}: invalid JSON at {jsonl_path}:{line_no}"
                    ) from exc
                writer.add(row, file_idx, jsonl_path)
    return writer.stats("jsonl")


def _encoded_bytes(
    ctx: RunContext,
    value: object,
    kind: str,
    source_path: Path,
    source_dir: Path,
) -> bytes | None:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, dict):
        data = value.get("bytes")
        if isinstance(data, (bytes, bytearray, memoryview)):
            return bytes(data)
        value = value.get("path")
    if not isinstance(value, str) or not value:
        return None
    if value.startswith(("http://", "https://")):
        return None
    for candidate in (source_path.parent / value, source_dir / value):
        if candidate.is_file():
            return candidate.read_bytes()
    return None


def _safe_member_name(member_name: str) -> str | None:
    normalized = member_name.replace("\\", "/").lstrip("/")
    parts = Path(normalized).parts
    if not normalized or any(part in {"", ".", ".."} for part in parts):
        return None
    return normalize_relpath(Path(*parts))


def _archive_meta(ds: DatasetConfig, relative: str) -> tuple[str, str]:
    return resolve_meta(ds, tuple(Path(relative).parts), config_layout(ds))


class _DiscardArchiveMetadata:
    """Read-only consumers need image metadata, without copying archive sidecars."""

    relative_path = ""

    def add(self, member, stream=None) -> None:
        pass


def _archive_metadata(writer, source_archive: str, preserve_metadata: bool):
    if preserve_metadata:
        return ArchiveMetadataWriter(writer.root, source_archive)
    return nullcontext(_DiscardArchiveMetadata())


def _materialize_zip(
    ds: DatasetConfig, source_dir: Path, writer: _ImageWriter,
    *, preserve_metadata: bool = True,
) -> dict:
    from ..archive_labels import ArchiveLabelReader

    written = 0
    labels = ArchiveLabelReader(ds, source_dir) if ds.archive_labels else None
    archives = sorted(source_dir.rglob("*.zip"))
    if not archives:
        raise ConfigError(f"dataset {ds.name!r}: no zip files under {source_dir}")
    for zip_path in archives:
        prefix = normalize_relpath(zip_path.relative_to(source_dir))
        with zipfile.ZipFile(zip_path) as archive, _archive_metadata(
            writer, prefix, preserve_metadata
        ) as sidecars:
            seen = set()
            for member in archive.infolist():
                safe_member = _safe_member_name(member.filename)
                if safe_member is None:
                    log.warning("skipping unsafe zip entry %r", member.filename)
                    continue
                if member.is_dir() or Path(member.filename).suffix.lower() not in IMAGE_SUFFIXES:
                    info = tarfile.TarInfo(member.filename)
                    info.mode = (member.external_attr >> 16) & 0o777 or 0o644
                    if member.is_dir():
                        info.type = tarfile.DIRTYPE
                        sidecars.add(info)
                    else:
                        info.size = member.file_size
                        with archive.open(member) as src:
                            sidecars.add(info, src)
                    continue
                if safe_member in seen:
                    raise ConfigError(f"duplicate image member {member.filename!r} in {prefix}")
                seen.add(safe_member)
                relative = normalize_relpath(Path(prefix) / safe_member)
                label, generator = _archive_meta(ds, relative)
                if labels is not None:
                    label = labels.label_for(safe_member)
                with archive.open(member) as src:
                    data = copy_stream(src)
                if writer.add(
                    data,
                    f"{ds.name}/{relative}",
                    label,
                    generator,
                    metadata={
                        "source_archive": prefix, "source_member": member.filename,
                        "archive_metadata": sidecars.relative_path,
                    },
                ):
                    written += 1
    if labels is not None:
        labels.finish()
    return {"format": "zip", "written_from_source": written}


def _tar_files(source_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in source_dir.rglob("*")
        if path.is_file()
        and (path.suffix.lower() == ".tar" or path.name.lower().endswith((".tar.gz", ".tgz")))
    )


def _materialize_tar(
    ds: DatasetConfig, source_dir: Path, writer: _ImageWriter, fmt: str,
    *, archive_paths: tuple[Path, ...] | None = None, whitelist: Whitelist | None = None,
    whitelist_pool: WhitelistPool | None = None,
    preserve_metadata: bool = True,
) -> dict:
    written = 0
    archives = _tar_files(source_dir) if archive_paths is None else list(archive_paths)
    if not archives and archive_paths is None:
        raise ConfigError(f"dataset {ds.name!r}: no tar files under {source_dir}")
    filter_counts = {"images_examined": 0, "images_excluded": 0}

    if fmt == "multipart_tar":
        # Some repositories use `split` to cut one tar byte stream into numbered
        # .tar chunks. Present those chunks as one seekable file without writing
        # a second, enormous combined archive to disk.
        prefix = normalize_relpath(archives[0].relative_to(source_dir))
        joined = _MultipartFile(archives)
        try:
            with tarfile.open(fileobj=joined, mode="r:*") as archive:
                written += _copy_tar_images(
                    ds, archive, writer, prefix, prefix, preserve_metadata=preserve_metadata,
                )
        except tarfile.ReadError as exc:
            raise ConfigError(
                f"dataset {ds.name!r}: concatenated tar stream is unreadable across "
                f"{len(archives)} chunks under {source_dir}"
            ) from exc
        finally:
            joined.close()
        return {"format": fmt, "written_from_source": written, "parts": len(archives)}

    for tar_path in archives:
        relative_archive = normalize_relpath(tar_path.relative_to(source_dir))
        started = time.monotonic()
        before = dict(filter_counts)
        previous_written = written
        try:
            with tarfile.open(tar_path, "r:*") as archive:
                written += _copy_tar_images(
                    ds, archive, writer, relative_archive, relative_archive,
                    whitelist=whitelist, filter_counts=filter_counts,
                    whitelist_pool=whitelist_pool,
                    preserve_metadata=preserve_metadata,
                )
        except tarfile.ReadError as exc:
            raise ConfigError(
                f"dataset {ds.name!r}: tar archive {tar_path} is unreadable. "
                "If these are numbered chunks of one tar stream, set "
                "format = 'multipart_tar'."
            ) from exc
        log.info(
            "dataset %r archive %s: examined=%d excluded=%d written=%d elapsed=%.1fs",
            ds.name, relative_archive,
            filter_counts["images_examined"] - before["images_examined"],
            filter_counts["images_excluded"] - before["images_excluded"],
            written - previous_written, time.monotonic() - started,
        )
    stats = {"format": fmt, "written_from_source": written, **filter_counts}
    if ds.format == "webdataset" and ds.columns:
        # Explicit fields are recorded in the canonical index, not path folders.
        stats["layout"] = {"label_dir": False, "generator_dir": False}
    return stats


def _copy_webdataset_fields(
    ds: DatasetConfig, archive: tarfile.TarFile, writer: _ImageWriter,
    prefix: str, source_archive: str, *, filter_counts: dict | None = None,
    preserve_metadata: bool = True,
) -> int:
    """Read grouped <key>.<field> samples, retaining only one image at a time."""
    if not ds.image_column:
        raise ConfigError(f"dataset {ds.name!r}: explicit WebDataset columns require columns.image")
    if ds.row_filter or ds.row_exclude or ds.images or ds.whitelist:
        raise ConfigError(
            f"dataset {ds.name!r}: explicit WebDataset fields do not support "
            "row filters, images, or whitelists"
        )
    if not ds.label_column and ds.label not in {"real", "fake", "unknown"}:
        raise ConfigError(
            f"dataset {ds.name!r}: explicit WebDataset fields require a static label "
            "or columns.label"
        )
    if ds.source_split and not ds.split_column:
        raise ConfigError(
            f"dataset {ds.name!r}: WebDataset source_split requires columns.split"
        )
    required = set(ds.columns.values())
    if len(required) != len(ds.columns) or any(
        field.startswith(".") or "/" in field or "\\" in field for field in required
    ):
        raise ConfigError(
            f"dataset {ds.name!r}: WebDataset columns must name distinct member suffixes"
        )

    current_key: str | None = None
    fields: dict[str, bytes] = {}
    seen_fields: set[str] = set()
    completed_keys: set[str] = set()
    image_member = ""
    written = 0

    def emit(sidecar_path: str) -> int:
        if current_key is None:
            return 0
        missing = required - fields.keys()
        if missing:
            raise ConfigError(
                f"dataset {ds.name!r}: WebDataset sample {current_key!r} in "
                f"{source_archive} is missing configured fields {sorted(missing)}"
            )
        values = {}
        for role, field in ds.columns.items():
            if role == "image":
                continue
            try:
                values[role] = fields[field].decode("utf-8").strip()
            except UnicodeDecodeError as exc:
                raise ConfigError(
                    f"dataset {ds.name!r}: WebDataset field {current_key}.{field} "
                    "must contain UTF-8 text"
                ) from exc
            if not values[role]:
                raise ConfigError(
                    f"dataset {ds.name!r}: empty WebDataset field {current_key}.{field}"
                )
        data = fields[ds.image_column]
        if not data:
            raise ConfigError(f"dataset {ds.name!r}: empty WebDataset image {image_member!r}")
        label = ds.label
        if ds.label_column:
            label = label_from_value(ds, values["label"])
            if label is None:
                raise ConfigError(
                    f"dataset {ds.name!r}: unrecognized WebDataset label {values['label']!r}"
                )
        source_split = values.get("split", "")
        if ds.source_split and source_split != ds.source_split:
            if filter_counts is not None:
                filter_counts["images_excluded"] += 1
            return 0
        relative = normalize_relpath(Path(prefix) / (current_key + sniff_extension(data)))
        return int(writer.add(
            data, f"{ds.name}/{relative}", label,
            values.get("generator", ds.generator or ds.name), source_split=source_split,
            metadata={
                "source_archive": source_archive, "source_member": image_member,
                "source_key": current_key, "archive_metadata": sidecar_path,
            },
        ))

    with _archive_metadata(writer, source_archive, preserve_metadata) as sidecars:
        for member in archive:
            normalized = member.name.replace("\\", "/")
            if not member.isfile():
                normalized = normalized.rstrip("/")
            if (normalized.startswith("/") or ":" in normalized.split("/", 1)[0]
                    or any(part in {"", ".", ".."} for part in normalized.split("/"))):
                raise ConfigError(f"unsafe WebDataset member {member.name!r} in {source_archive}")
            parent, _, basename = normalized.rpartition("/")
            stem, separator, field = basename.partition(".")
            if not member.isfile():
                if separator and field in required:
                    raise ConfigError(f"configured WebDataset member {member.name!r} is not a file")
                sidecars.add(member)
                continue
            src = archive.extractfile(member)
            if src is None:
                raise ConfigError(f"unreadable WebDataset member {member.name!r} in {source_archive}")
            with src:
                if not separator or not stem or not field:
                    sidecars.add(member, src)
                    continue
                key = f"{parent}/{stem}" if parent else stem
                if key != current_key:
                    written += emit(sidecars.relative_path)
                    if current_key is not None:
                        completed_keys.add(current_key)
                    if key in completed_keys:
                        raise ConfigError(
                            f"WebDataset sample {key!r} is repeated or not grouped in {source_archive}"
                        )
                    current_key = key
                    fields.clear()
                    seen_fields.clear()
                if field in seen_fields:
                    raise ConfigError(f"duplicate WebDataset field {member.name!r} in {source_archive}")
                seen_fields.add(field)
                if field == ds.image_column:
                    fields[field] = copy_stream(src)
                    image_member = member.name
                    if filter_counts is not None:
                        filter_counts["images_examined"] += 1
                elif field in required:
                    # Generator/label/split are small text, never image-sized blobs.
                    if member.size > 1024 * 1024:
                        raise ConfigError(f"WebDataset text field {member.name!r} exceeds 1 MiB")
                    fields[field] = src.read(1024 * 1024 + 1)
                    if len(fields[field]) > 1024 * 1024:
                        raise ConfigError(f"WebDataset text field {member.name!r} exceeds 1 MiB")
                    sidecars.add(member, io.BytesIO(fields[field]))
                else:
                    sidecars.add(member, src)
        written += emit(sidecars.relative_path)
    if current_key is None:
        raise ConfigError(f"dataset {ds.name!r}: no grouped WebDataset samples in {source_archive}")
    return written


def _copy_tar_images(
    ds: DatasetConfig,
    archive: tarfile.TarFile,
    writer: _ImageWriter,
    prefix: str,
    source_archive: str,
    *, whitelist: Whitelist | None = None, filter_counts: dict | None = None,
    whitelist_pool: WhitelistPool | None = None,
    preserve_metadata: bool = True,
) -> int:
    if ds.format == "webdataset" and ds.columns:
        if whitelist is not None or whitelist_pool is not None:
            raise ConfigError("explicit WebDataset fields do not support whitelists")
        return _copy_webdataset_fields(
            ds, archive, writer, prefix, source_archive, filter_counts=filter_counts,
            preserve_metadata=preserve_metadata,
        )
    written = 0
    seen = set()
    if whitelist_pool is not None:
        members = whitelist_pool.filter_members(archive)
    else:
        members = ((member, True) for member in archive)
    with _archive_metadata(writer, source_archive, preserve_metadata) as sidecars:
        for member, allowed in members:
            safe_member = _safe_member_name(member.name)
            if safe_member is None:
                log.warning("skipping unsafe tar entry %r", member.name)
                continue
            if not member.isfile():
                # Preserve directories and link descriptions without following links.
                sidecars.add(member)
                continue
            if Path(member.name).suffix.lower() in IMAGE_SUFFIXES:
                if filter_counts is not None:
                    filter_counts["images_examined"] += 1
                if not allowed or (
                    whitelist is not None and not whitelist.allows_member(safe_member)
                ):
                    if filter_counts is not None:
                        filter_counts["images_excluded"] += 1
                    continue
            src = archive.extractfile(member)
            if src is None:
                raise ConfigError(f"unreadable tar entry {member.name!r} in {source_archive}")
            with src:
                if Path(member.name).suffix.lower() not in IMAGE_SUFFIXES:
                    sidecars.add(member, src)
                    continue
                if safe_member in seen:
                    raise ConfigError(
                        f"duplicate image member {member.name!r} in {source_archive}"
                    )
                seen.add(safe_member)
                relative = normalize_relpath(Path(prefix) / safe_member)
                label, generator = _archive_meta(ds, relative)
                data = copy_stream(src)
            if writer.add(
                data,
                f"{ds.name}/{relative}",
                label,
                generator,
                metadata={
                    "source_archive": source_archive, "source_member": member.name,
                    "archive_metadata": sidecars.relative_path,
                },
            ):
                written += 1
    return written


class _MultipartFile(io.RawIOBase):
    """Seekable view over split zip parts without creating a combined archive."""

    def __init__(self, paths: list[Path]) -> None:
        super().__init__()
        self.paths = paths
        self.offsets = [0]
        for path in paths:
            self.offsets.append(self.offsets[-1] + path.stat().st_size)
        self.position = 0
        self._part_index = -1
        self._part = None

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_CUR:
            offset += self.position
        elif whence == io.SEEK_END:
            offset += self.offsets[-1]
        if offset < 0:
            raise ValueError("negative seek position")
        self.position = min(offset, self.offsets[-1])
        return self.position

    def read(self, size: int = -1) -> bytes:
        remaining = self.offsets[-1] - self.position
        if size < 0 or size > remaining:
            size = remaining
        chunks: list[bytes] = []
        while size:
            index = min(bisect.bisect_right(self.offsets, self.position) - 1, len(self.paths) - 1)
            if index != self._part_index:
                if self._part is not None:
                    self._part.close()
                self._part = self.paths[index].open("rb")
                self._part_index = index
            local = self.position - self.offsets[index]
            self._part.seek(local)
            take = min(size, self.offsets[index + 1] - self.position)
            chunk = self._part.read(take)
            if not chunk:
                break
            chunks.append(chunk)
            self.position += len(chunk)
            size -= len(chunk)
        return b"".join(chunks)

    def close(self) -> None:
        if self._part is not None:
            self._part.close()
        super().close()


def _metadata_members(path: Path, output_column: str) -> set[str]:
    selected: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line).get(output_column)
            except (json.JSONDecodeError, AttributeError) as exc:
                raise ConfigError(f"invalid multipart metadata at {path}:{line_no}") from exc
            values = value if isinstance(value, list) else [value]
            selected.update(str(item).replace("\\", "/").lstrip("./") for item in values if item)
    return selected


def _materialize_multipart_zip(
    ds: DatasetConfig, source_dir: Path, writer: _ImageWriter
) -> dict:
    parts = sorted(source_dir.glob(ds.multipart_glob))
    metadata = source_dir / ds.metadata_file
    if not parts or not metadata.is_file():
        raise ConfigError(
            f"dataset {ds.name!r}: missing multipart files {ds.multipart_glob!r} "
            f"or metadata {ds.metadata_file!r}"
        )
    selected = _metadata_members(metadata, ds.output_column)
    written = missing = 0
    joined = _MultipartFile(parts)
    try:
        with zipfile.ZipFile(joined) as archive:
            members = {
                info.filename.replace("\\", "/").lstrip("./"): info
                for info in archive.infolist()
                if not info.is_dir()
            }
            for name in sorted(selected):
                info = members.get(name)
                if info is None:
                    missing += 1
                    continue
                if Path(name).suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                safe_member = _safe_member_name(name)
                if safe_member is None:
                    log.warning("skipping unsafe multipart entry %r", name)
                    continue
                label, generator = _archive_meta(ds, safe_member)
                with archive.open(info) as src:
                    data = copy_stream(src)
                if writer.add(
                    data,
                    f"{ds.name}/{safe_member}",
                    label,
                    generator,
                    metadata={"source_member": name},
                ):
                    written += 1
    finally:
        joined.close()
    return {"format": "multipart_zip", "written_from_source": written, "missing": missing}


def _materialize_imagefolder(
    ds: DatasetConfig, source_dir: Path, writer: _ImageWriter, *, workers: int = 1,
) -> dict:
    source = source_dir / ds.image_dir if ds.image_dir else source_dir
    if not source.exists():
        raise RuntimeError(f"image_dir {source} does not exist for dataset {ds.name!r}")
    moved = 0
    examined = 0
    for path in iter_dataset_images(source, ds, workers=workers):
        examined += 1
        relative = normalize_relpath(path.relative_to(source))
        label, generator = _archive_meta(ds, relative)
        delete_source = path if (not ds.is_local or ds.allow_delete) else None
        if writer.add(
            path.read_bytes(),
            f"{ds.name}/{relative}",
            label,
            generator,
            metadata={"source_path": relative},
            delete_source=delete_source,
        ):
            moved += 1
    if moved == 0 and not ds.whitelist and not (ds.webp_sampling and examined):
        raise RuntimeError(
            f"No images found for dataset {ds.name!r} under {source}. "
            "Specify image_dir in the config."
        )
    return {"format": "imagefolder", "written_from_source": moved}
