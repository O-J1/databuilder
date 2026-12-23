"""Export an exact, proportional stratified sample without changing its sources."""
from __future__ import annotations

import logging
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .config import Config, ConfigError
from .stages.common import (
    iter_dataset_images,
    load_layout,
    normalize_label,
    resolve_meta,
    uses_folder_labels,
)
from .subsample_sources import Source, discover_sources, visit_source
from .wds import DatasetShardWriter, ImageRef, atomic_json, iter_index, read_sample_metadata

log = logging.getLogger("databuilder.subsample")
Stratum = tuple[str, str, str]


def _stratum(dataset: str, label: str, generator: str, path: str) -> Stratum:
    label_id = normalize_label(str(label))
    if label_id < 0:
        raise ConfigError(
            f"dataset {dataset!r}: cannot calculate real/fake label for {path!r}: {label!r}"
        )
    return dataset, ("real", "fake")[label_id], str(generator or "unknown")


def _allocate(counts: Counter[Stratum], count: int) -> dict[Stratum, int]:
    """Largest remainder allocation, using integer arithmetic for exact totals."""
    total = sum(counts.values())
    if count < 1:
        raise ConfigError("count must be at least 1")
    if count > total:
        raise ConfigError(f"requested {count} records, but only {total} eligible records are available")
    quotas = {key: count * size // total for key, size in counts.items()}
    order = sorted(counts, key=lambda key: (-(count * counts[key] % total), key))
    for key in order[:count - sum(quotas.values())]:
        quotas[key] += 1
    return quotas


class _Selection:
    def __init__(self, counts: Counter[Stratum], quotas: dict[Stratum, int], seed: int):
        self.remaining = dict(counts)
        self.needed = dict(quotas)
        self.rng = random.Random(seed)

    def take(self, key: Stratum) -> bool:
        remaining = self.remaining.get(key, 0)
        if remaining <= 0:
            raise ConfigError("source records changed between sampling passes; rerun on stable inputs")
        needed = self.needed[key]
        take = needed > 0 and self.rng.randrange(remaining) < needed
        self.remaining[key] -= 1
        self.needed[key] -= int(take)
        return take

    def finish(self) -> None:
        if any(self.remaining.values()) or any(self.needed.values()):
            raise ConfigError("source records changed between sampling passes; rerun on stable inputs")


class _Sink:
    """Adapter for the existing source parsers; never forward source deletion."""

    def __init__(
        self, source: Source, counts: Counter[Stratum],
        selection: _Selection | None = None, writer: DatasetShardWriter | None = None,
    ):
        self.source = source
        self.counts = counts
        self.selection = selection
        self.writer = writer
        self.root = source.root  # Archive sidecar output is disabled by visit_source.

    def consider(self, path: str, label: str, generator: str) -> tuple[Stratum, bool]:
        key = _stratum(self.source.ds.name, label, generator, path)
        if self.selection is None:
            self.counts[key] += 1
            return key, False
        return key, self.selection.take(key)

    def write(
        self, data: bytes, logical_path: str, key: Stratum, *,
        source_split: str = "", metadata: dict | None = None,
    ) -> None:
        assert self.writer is not None
        provenance = dict(metadata or {})
        archive_metadata = provenance.pop("archive_metadata", None)
        if archive_metadata:
            provenance["source_archive_metadata"] = str(self.source.root / archive_metadata)
        provenance["source_root"] = str(self.source.root)
        if self.source.ds.assign_split:
            provenance["assign_split"] = self.source.ds.assign_split
        if not self.writer.add(
            data, logical_path, key[1], key[2], dataset=key[0],
            label_id=normalize_label(key[1]), source_split=source_split,
            metadata=provenance,
        ):
            raise ConfigError(f"duplicate selected record {logical_path!r}")

    def add(
        self, data: bytes, logical_path: str, label: str, generator: str, *,
        source_split: str = "", metadata: dict | None = None,
        delete_source: Path | None = None,
    ) -> bool:
        key, take = self.consider(logical_path, label, generator)
        if take:
            self.write(data, logical_path, key, source_split=source_split, metadata=metadata)
        # Parsers use this return value to detect an empty source. An unselected
        # image is still a successfully visited record.
        return True


def _scan(cfg: Config, source: Source, sink: _Sink) -> None:
    if source.kind == "raw":
        visit_source(cfg, source, sink)
        return
    if source.kind == "loose":
        layout = load_layout(cfg, source.ds)
        for path in iter_dataset_images(source.root, source.ds):
            relative = path.relative_to(source.root)
            logical = f"{source.ds.name}/{relative.as_posix()}"
            label, generator = resolve_meta(source.ds, relative.parts, layout)
            key, take = sink.consider(logical, label, generator)
            if take:
                sink.write(path.read_bytes(), logical, key)
        return
    roots = {source.ds.name: str(source.root)}
    folder_labels = uses_folder_labels(source.ds)
    for row in iter_index(source.root):
        label = row["label"]
        if folder_labels:
            # Logical paths retain the source folders even when an older index
            # recorded an unknown or outdated label. Apply current folder rules
            # without rewriting the source. Column labels are already mapped.
            resolved, _ = resolve_meta(source.ds, Path(row["path"]).parts[1:])
            if normalize_label(resolved) >= 0:
                label = resolved
        key, take = sink.consider(row["path"], label, row["generator"])
        if not take:
            continue
        ref = ImageRef.from_row(row)
        data = ref.read_bytes(roots)
        if len(data) != row["size"]:
            raise ConfigError(f"incomplete image data for {row['path']!r}")
        metadata = read_sample_metadata(row, roots).get("source_metadata", {})
        sink.write(data, row["path"], key, source_split=row.get("source_split") or "",
                   metadata=metadata)


def _check_destination(cfg: Config, sources: list[Source], output: Path) -> None:
    for source in sources:
        resolved = source.root.resolve()
        if output.is_relative_to(resolved) or resolved.is_relative_to(output):
            raise ConfigError(f"output {output} overlaps source directory {resolved}")
    configured = {
        "runtime.data_dir": cfg.runtime.data_dir,
        "runtime.work_dir": cfg.runtime.work_dir,
        "download.staging_dir": cfg.download.staging_dir,
    }
    for setting, root in configured.items():
        if root is not None and output.is_relative_to(Path(root).resolve()):
            raise ConfigError(f"output {output} is inside configured {setting}: {root}")
    # A configured child directory need not exist (subsample never uses
    # work_dir). Existing children are protected by the empty-output rule.
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ConfigError(f"output must be a new or empty directory: {output}")


def subsample(
    cfg: Config, output: Path, count: int, *, seed: int = 42,
    target_shard_bytes: int | None = None, max_samples_per_shard: int | None = None,
) -> dict:
    """Sample locally available images by (dataset, resolved label, generator).

    Scan twice with bounded memory. Canonical shards need only metadata scans
    and selected payload reads; raw sources are parsed twice. Publish a complete
    output directory only after every requested sample has been written.
    """
    if count < 1:
        raise ConfigError("count must be at least 1")
    shard_bytes = cfg.storage.target_shard_bytes if target_shard_bytes is None else target_shard_bytes
    shard_samples = (
        cfg.storage.max_samples_per_shard
        if max_samples_per_shard is None else max_samples_per_shard
    )
    if shard_bytes < 1 or shard_samples < 1:
        raise ConfigError("target_shard_bytes and max_samples_per_shard must be positive")
    output = Path(output).resolve()
    sources = discover_sources(cfg)
    _check_destination(cfg, sources, output)
    counts: Counter[Stratum] = Counter()
    for source in sources:
        before = sum(counts.values())
        log.info("counting eligible records in %s (%s)", source.ds.name, source.kind)
        _scan(cfg, source, _Sink(source, counts))
        log.info("dataset %s: %d eligible records", source.ds.name, sum(counts.values()) - before)
    quotas = _allocate(counts, count)
    summary = {
        "available": sum(counts.values()), "requested": count, "written": count,
        "seed": seed, "stratify_by": ["dataset", "label", "generator"],
        "allocation": "proportional-largest-remainder",
        "label_ids": {"real": 0, "fake": 1},
        "skipped_download_only": [ds.name for ds in cfg.datasets if ds.download_only],
        "strata": [
            {"dataset": key[0], "label": key[1], "generator": key[2],
             "available": counts[key], "selected": quotas[key]}
            for key in sorted(counts)
        ],
    }
    log.info("sampling %d of %d eligible records across %d strata", count,
             summary["available"], len(counts))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        staging = Path(temporary) / "sample"
        selection = _Selection(counts, quotas, seed)
        with DatasetShardWriter(staging, "subsample", shard_bytes, shard_samples) as writer:
            for source in sources:
                log.info("sampling dataset %s", source.ds.name)
                _scan(cfg, source, _Sink(source, counts, selection, writer))
            selection.finish()
            if writer.written != count:
                raise ConfigError(f"expected {count} records, wrote {writer.written}")
            stats = writer.finalize({"subsample": summary})
        summary["shards"] = stats["shards"]
        atomic_json(staging / "sample.json", summary)
        _check_destination(cfg, sources, output)
        if output.exists():
            output.rmdir()  # Only the verified, empty destination is replaced.
        staging.replace(output)
    log.info("wrote %d records to %s", count, output)
    return summary
