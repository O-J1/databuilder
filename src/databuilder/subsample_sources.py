"""Read acquired dataset sources without downloading or changing their contents."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

from .archive_selection import prepare_filtered_source
from .config import Config, ConfigError, DatasetConfig
from .selection_state import validate_dataset_selection
from .stages import download
from .stages.common import iter_dataset_images, pipeline_datasets
from .state import RunContext
from .wds import MATERIALIZED_MARKER, is_webdataset, load_marker
from .webp_sampling import WebPSampler
from .whitelist import selection_identity
from .whitelist_pool import WhitelistPool


@dataclass(frozen=True)
class Source:
    ds: DatasetConfig
    root: Path
    kind: str
    archives: tuple[Path, ...] | None = None


def _context(cfg: Config) -> RunContext:
    # Sampling is one local process even when a production TOML declares ranks.
    return RunContext(replace(cfg, runtime=replace(cfg.runtime, rank=0, world_size=1)))


def discover_sources(cfg: Config) -> list[Source]:
    """Find canonical datasets, completed legacy images, or acquired raw sources.

    Download-only metadata datasets do not contain selectable images. Missing
    image sources are errors, so absent datasets never silently change the
    requested population. All selection and source-receipt checks are read-only.
    """
    ctx = _context(cfg)
    sources = []
    for ds in pipeline_datasets(cfg):
        target = cfg.runtime.data_dir / ds.name
        identity = selection_identity(ds, verify=True)
        validate_dataset_selection(ds, target, identity)
        receipt = download._source_receipt(ds, target)
        marker = load_marker(target)
        if (target / MATERIALIZED_MARKER).exists() and not marker:
            raise ConfigError(f"dataset {ds.name!r}: invalid materialization marker at {target}")
        if is_webdataset(target):
            sources.append(Source(ds, target, "canonical"))
            continue
        if marker.get("storage") == "webdataset":
            raise ConfigError(
                f"dataset {ds.name!r}: incomplete WebDataset at {target}; "
                "finish conversion or interrupted compaction before sampling"
            )
        if marker.get("storage") == "raw_tar":
            raise ConfigError(f"dataset {ds.name!r}: stored output contains raw metadata only")
        if marker and marker.get("storage_version") != 2:
            if next(iter_dataset_images(target, ds), None) is None:
                raise ConfigError(f"dataset {ds.name!r}: no materialized images under {target}")
            sources.append(Source(ds, target, "loose"))
            continue
        if ds.whitelist and ds.format in {"tar", "webdataset"}:
            try:
                prepared = prepare_filtered_source(
                    ctx, ds, allow_download=False, workers=ctx.workers,
                )
            except (FileNotFoundError, OSError) as exc:
                raise ConfigError(f"dataset {ds.name!r}: downloaded archive source unavailable: {exc}") from exc
            if receipt and Path(receipt["source"]).resolve() != prepared.root.resolve():
                raise ConfigError(f"dataset {ds.name!r}: acquired source differs from download receipt")
            sources.append(Source(ds, prepared.root, "raw", prepared.archives))
            continue
        if receipt:
            root = Path(receipt["source"])
        elif ds.is_local:
            root = Path(ds.path)
        else:
            try:
                root, _ = download._source_directory(ctx, ds, allow_download=False)
            except (FileNotFoundError, OSError) as exc:
                # Pre-receipt releases could leave completed loose images in
                # data_dir without a marker. Use these only when no raw source exists.
                if next(iter_dataset_images(target, ds), None) is not None:
                    sources.append(Source(ds, target, "loose"))
                    continue
                raise ConfigError(
                    f"dataset {ds.name!r}: no downloaded image source found; {exc}"
                ) from exc
        if not root.is_dir():
            raise ConfigError(f"dataset {ds.name!r}: downloaded source is missing: {root}")
        sources.append(Source(ds, root, "raw"))
    return sources


class _ReadOnlySink:
    """Discard source-deletion requests and apply dataset-local image sampling."""

    def __init__(self, sink, ds: DatasetConfig) -> None:
        self.sink = sink
        self.sampler = (
            WebPSampler(
                dataset=ds.name, lossy_keep_fraction=ds.webp_sampling.lossy_keep_fraction,
                seed=ds.webp_sampling.seed,
            )
            if ds.webp_sampling is not None else None
        )

    def add(self, data: bytes, logical_path: str, label: str, generator: str, **kwargs) -> bool:
        kwargs.pop("delete_source", None)
        metadata = dict(kwargs.get("metadata") or {})
        # Archive companions aren't copied during an export scan; don't emit
        # a locator to a metadata tar that the resulting dataset doesn't have.
        metadata.pop("archive_metadata", None)
        kwargs["metadata"] = metadata
        if self.sampler is not None and not self.sampler.allows(data, logical_path):
            return False
        return self.sink.add(data, logical_path, label, generator, **kwargs)


def visit_source(cfg: Config, source: Source, sink) -> None:
    """Send each eligible raw-source image to ``sink.add``, one image at a time.

    Canonical and completed loose sources can instead be scanned as lightweight
    records using ``stages.common.iter_dataset_records``. The sink should return
    True for records it processes even when it doesn't select them for output.
    """
    if source.kind != "raw":
        raise ValueError("visit_source expects a raw source")
    ctx = _context(cfg)
    ds, root = source.ds, source.root
    writer = _ReadOnlySink(sink, ds)
    fmt = ds.format if ds.format != "auto" else download._detect_format(root)
    if fmt == "parquet":
        download._materialize_parquet(ctx, ds, root, writer)
    elif fmt == "arrow":
        download._materialize_arrow(ctx, ds, root, writer)
    elif fmt == "jsonl":
        download._materialize_jsonl(ctx, ds, root, writer)
    elif fmt == "zip":
        download._materialize_zip(ds, root, writer, preserve_metadata=False)
    elif fmt in {"tar", "webdataset", "multipart_tar"}:
        if ds.whitelist is not None:
            with WhitelistPool(ds, ctx.workers) as pool:
                download._materialize_tar(
                    ds, root, writer, fmt, archive_paths=source.archives,
                    whitelist_pool=pool, preserve_metadata=False,
                )
        else:
            download._materialize_tar(ds, root, writer, fmt, preserve_metadata=False)
    elif fmt == "multipart_zip":
        download._materialize_multipart_zip(ds, root, writer)
    elif fmt == "imagefolder":
        download._materialize_imagefolder(ds, root, writer, workers=ctx.workers)
    else:
        raise ConfigError(f"dataset {ds.name!r}: unsupported source format {fmt!r}")
