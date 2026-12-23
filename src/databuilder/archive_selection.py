"""Select archives from sidecar indexes or ID buckets without opening payloads."""

from __future__ import annotations

import fnmatch
import glob
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .config import ConfigError, DatasetConfig
from .state import RunContext
from .utils import IMAGE_SUFFIXES
from .whitelist import Whitelist
from .whitelist_pool import WhitelistPool


@dataclass(frozen=True)
class PreparedArchiveSource:
    root: Path
    archives: tuple[Path, ...]
    stats: dict


def _relative_name(value: object, *, description: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or ":" in value
        or "\0" in value
        or value.startswith("/")
        or any(part in {"", ".", ".."} for part in value.split("/"))
    ):
        raise ConfigError(f"unsafe {description}: {value!r}; expected a relative POSIX path")
    return value


def _path_under(root: Path, name: str, *, description: str) -> Path:
    name = _relative_name(name, description=description)
    path = root / name
    try:
        path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ConfigError(f"{description} escapes source directory: {name!r}") from exc
    return path


def _file_under(
    root: Path, name: str, *, description: str, missing_is_cache_miss: bool = False
) -> Path:
    path = _path_under(root, name, description=description)
    try:
        status = path.stat()
    except FileNotFoundError as exc:
        if missing_is_cache_miss:
            raise FileNotFoundError(f"missing {description}: {path}") from exc
        raise ConfigError(f"missing {description}: {path}") from exc
    except OSError as exc:
        raise ConfigError(f"cannot access {description}: {path}") from exc
    if not stat.S_ISREG(status.st_mode):
        raise ConfigError(f"{description} is not a regular file: {path}")
    return path


def _is_archive(name: str) -> bool:
    return name.lower().endswith((".tar", ".tar.gz", ".tgz"))


def _allowed(name: str, patterns: tuple[str, ...]) -> bool:
    return not patterns or any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def _mapped_archive(index: str, template: str) -> str:
    try:
        name = template.format(stem=PurePosixPath(index).stem)
    except (KeyError, ValueError, IndexError) as exc:
        raise ConfigError(f"invalid whitelist archive_template: {template!r}") from exc
    name = _relative_name(name, description="mapped archive path")
    if not _is_archive(name):
        raise ConfigError(f"mapped archive must be a TAR file: {name!r}")
    return name


def _bucket_names(ds: DatasetConfig) -> dict[int, str]:
    """Enumerate configured publisher buckets without inspecting whitelist IDs."""
    policy = ds.whitelist
    assert policy is not None
    names = {}
    for bucket in range(policy.id_modulus):
        try:
            name = policy.archive_template.format(bucket=bucket)
        except (KeyError, ValueError, IndexError) as exc:
            raise ConfigError(
                f"invalid whitelist archive_template: {policy.archive_template!r}"
            ) from exc
        name = _relative_name(name, description="mapped bucket archive path")
        if not _is_archive(name):
            raise ConfigError(f"mapped bucket archive must be a TAR file: {name!r}")
        if _allowed(name, ds.allow_patterns):
            names[bucket] = name
    if len(set(names.values())) != len(names):
        raise ConfigError("whitelist archive_template maps multiple buckets to the same archive")
    return names


def _select_buckets(ds: DatasetConfig, whitelist: Whitelist, stats: dict) -> tuple[str, ...]:
    """Map post IDs to publisher-defined archive buckets, using SQLite metadata only."""
    policy = ds.whitelist
    assert policy is not None
    names = _bucket_names(ds)
    allowed_buckets = whitelist.id_buckets(policy.id_modulus)
    selected = tuple(sorted(name for bucket, name in names.items() if bucket in allowed_buckets))
    stats.update({
        "selection_method": "id_modulus",
        "id_modulus": policy.id_modulus,
        "buckets_considered": len(names),
        "buckets_selected": len(selected),
        "buckets_skipped": len(names) - len(selected),
        "archives_considered": len(names),
        "archives_selected": len(selected),
        "archives_skipped": len(names) - len(selected),
    })
    return selected


def _index_matches(
    path: Path, whitelist: Whitelist, *, missing_is_cache_miss: bool = False
) -> int:
    try:
        with path.open("r", encoding="utf-8") as stream:
            index = json.load(stream)
    except FileNotFoundError as exc:
        if missing_is_cache_miss:
            raise FileNotFoundError(f"missing archive index: {path}") from exc
        raise ConfigError(f"cannot read archive index {path}: {exc}") from exc
    except (OSError, UnicodeError, ValueError) as exc:
        raise ConfigError(f"cannot read archive index {path}: {exc}") from exc
    if not isinstance(index, dict) or not isinstance(index.get("files"), dict):
        raise ConfigError(f"archive index {path} must contain a 'files' object")
    matched = 0
    for raw_name in index["files"]:
        name = _relative_name(raw_name, description=f"member path in {path}")
        member = PurePosixPath(name)
        if member.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        stem = member.stem
        if (
            not stem.isascii()
            or not stem.isdecimal()
            or len(stem) > 19
            or not 0 < int(stem) < 2**63
        ):
            raise ConfigError(f"image member in {path} must have a numeric image ID: {name!r}")
        if whitelist.contains(int(stem)):
            matched += 1
    return matched


def _select_indexes(
    root: Path,
    names: tuple[str, ...],
    ds: DatasetConfig,
    whitelist: Whitelist,
    stats: dict,
    *,
    missing_is_cache_miss: bool = False,
    pool: WhitelistPool | None = None,
) -> tuple[str, ...]:
    if not names:
        raise ConfigError(
            f"dataset {ds.name!r}: no archive indexes match {ds.whitelist.index_glob!r}"
        )
    considered: set[str] = set()
    selected: set[str] = set()
    indexes: list[tuple[Path, str]] = []
    for name in names:
        if PurePosixPath(name).suffix.lower() != ".json":
            raise ConfigError(f"archive index must be JSON: {name!r}")
        path = _file_under(
            root, name, description="archive index", missing_is_cache_miss=missing_is_cache_miss
        )
        archive = _mapped_archive(name, ds.whitelist.archive_template)
        indexes.append((path, archive))
    paths = (path for path, _ in indexes)
    matches = (
        pool.index_matches(paths, missing_is_cache_miss=missing_is_cache_miss)
        if pool is not None
        else (
            _index_matches(path, whitelist, missing_is_cache_miss=missing_is_cache_miss)
            for path in paths
        )
    )
    for (_, archive), matched in zip(indexes, matches, strict=True):
        stats["indexes_scanned"] += 1
        if not _allowed(archive, ds.allow_patterns):
            continue
        considered.add(archive)
        stats["indexed_members_matched"] += matched
        if matched:
            selected.add(archive)
    stats["archives_considered"] = len(considered)
    stats["archives_selected"] = len(selected)
    stats["archives_skipped"] = len(considered - selected)
    return tuple(sorted(selected))


def _local_source(
    ds: DatasetConfig, whitelist: Whitelist, stats: dict, *, pool: WhitelistPool | None = None
) -> PreparedArchiveSource:
    root = Path(ds.path)
    if not root.is_dir():
        raise ConfigError(f"dataset {ds.name!r}: source is not a directory: {root}")
    if ds.whitelist.id_modulus:
        selected = _select_buckets(ds, whitelist, stats)
    elif ds.whitelist.index_glob:
        names = tuple(sorted(
            path.relative_to(root).as_posix()
            for path in root.glob(ds.whitelist.index_glob)
            if path.is_file()
        ))
        selected = _select_indexes(root, names, ds, whitelist, stats, pool=pool)
    else:
        # Directory entries only: neither TARs nor image payloads are opened.
        names: list[str] = []
        def fail_listing(error: OSError) -> None:
            raise ConfigError(f"cannot enumerate local archive source {root}: {error}") from error

        for directory, _, files in os.walk(root, followlinks=False, onerror=fail_listing):
            for filename in files:
                if not _is_archive(filename):
                    continue
                name = (Path(directory) / filename).relative_to(root).as_posix()
                if _allowed(name, ds.allow_patterns):
                    names.append(name)
        selected = tuple(sorted(names))
        stats["archives_considered"] = len(selected)
        stats["archives_selected"] = len(selected)
    archives = tuple(_file_under(root, name, description="archive") for name in selected)
    return PreparedArchiveSource(root, archives, stats)


def _read_listing(path: Path, ds: DatasetConfig) -> tuple[str, ...]:
    try:
        listing = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"dataset {ds.name!r}: missing cached archive listing at {path}"
        ) from exc
    except (OSError, UnicodeError, ValueError) as exc:
        raise ConfigError(f"dataset {ds.name!r}: no valid cached archive listing at {path}") from exc
    if (
        not isinstance(listing, dict)
        or listing.get("repo_id") != ds.repo_id
        or listing.get("revision") != ds.revision
        or not isinstance(listing.get("files"), list)
    ):
        raise ConfigError(f"dataset {ds.name!r}: cached archive listing has wrong source/revision")
    return tuple(sorted({
        _relative_name(name, description="repository file path") for name in listing["files"]
    }))


def _remote_indexes(names: tuple[str, ...], pattern: str) -> tuple[str, ...]:
    selected = tuple(name for name in names if fnmatch.fnmatchcase(name, pattern))
    for name in selected:
        if PurePosixPath(name).suffix.lower() != ".json":
            raise ConfigError(f"archive index glob matched a non-JSON file: {name!r}")
    return selected


def _snapshot_root(ctx: RunContext, ds: DatasetConfig) -> tuple[Path, Path]:
    staging = ctx.cfg.download.staging_dir or (ctx.data_dir / ".databuilder-staging")
    # A different pinned revision cannot contribute cached indexes or archives.
    revision = _relative_name(ds.revision, description="pinned dataset revision")
    root = staging / ".hf_snapshots" / ds.name / revision
    try:
        root.resolve().relative_to(staging.resolve())
    except ValueError as exc:
        raise ConfigError(f"dataset {ds.name!r}: snapshot path escapes staging directory") from exc
    return staging, root


def download_archive_source(ctx: RunContext, ds: DatasetConfig) -> PreparedArchiveSource:
    """Acquire configured archives and indexes, deferring all whitelist lookups.

    The revision listing is shared with the offline selector used by headerscan.
    No metadata index contents or whitelist database are read during acquisition.
    """
    if ds.whitelist is None:
        raise ConfigError(f"dataset {ds.name!r}: archive acquisition requires a whitelist policy")
    if ctx.rank != 0:
        raise RuntimeError("archive acquisition must only run on rank 0")
    if ds.is_local:
        root = Path(ds.path)
        if not root.is_dir():
            raise ConfigError(f"dataset {ds.name!r}: source is not a directory: {root}")
        archives = tuple(sorted(
            path for path in root.rglob("*")
            if path.is_file() and _is_archive(path.name)
            and _allowed(path.relative_to(root).as_posix(), ds.allow_patterns)
        ))
        return PreparedArchiveSource(root, archives, {"selection_deferred": True})
    if not ds.whitelist.index_glob and not ds.whitelist.id_modulus:
        raise ConfigError(f"dataset {ds.name!r}: remote whitelist requires indexes or ID buckets")

    from huggingface_hub import HfApi, snapshot_download

    staging, root = _snapshot_root(ctx, ds)
    names = tuple(sorted({
        _relative_name(name, description="repository file path")
        for name in HfApi().list_repo_files(
            repo_id=ds.repo_id, repo_type="dataset", revision=ds.revision
        )
    }))
    available = set(names)
    indexes: tuple[str, ...] = ()
    if ds.whitelist.id_modulus:
        # Sparse publishers need not have a TAR for every theoretical ID bucket.
        selected = tuple(sorted(set(_bucket_names(ds).values()) & available))
    else:
        indexes = _remote_indexes(names, ds.whitelist.index_glob)
        if not indexes:
            raise ConfigError(
                f"dataset {ds.name!r}: no archive indexes match {ds.whitelist.index_glob!r}"
            )
        selected = tuple(sorted({
            archive for name in indexes
            if _allowed(archive := _mapped_archive(name, ds.whitelist.archive_template),
                        ds.allow_patterns)
        }))
        missing = set(selected) - available
        if missing:
            raise ConfigError(
                f"dataset {ds.name!r}: mapped archive absent from revision: {min(missing)}"
            )
    requested = tuple(sorted(set(indexes) | set(selected)))
    for name in requested:
        _path_under(root, name, description="repository file")
    root.mkdir(parents=True, exist_ok=True)
    if requested:
        xet_cache = staging / ".hf_xet"
        xet_cache.mkdir(parents=True, exist_ok=True)
        os.environ["HF_XET_CACHE"] = str(xet_cache)
        snapshot_download(
            repo_id=ds.repo_id,
            repo_type="dataset",
            revision=ds.revision,
            local_dir=root,
            allow_patterns=[glob.escape(name) for name in requested],
            max_workers=ctx.cfg.download.max_workers,
        )
    for name in indexes:
        _file_under(root, name, description="archive index")
    archives = tuple(_file_under(root, name, description="archive") for name in selected)
    listing_path = root / ".archive-listing.json"
    temporary = listing_path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"repo_id": ds.repo_id, "revision": ds.revision, "files": names}),
        encoding="utf-8",
    )
    temporary.replace(listing_path)
    return PreparedArchiveSource(root, archives, {
        "selection_deferred": True,
        "archives_downloaded": len(archives),
        "indexes_downloaded": len(indexes),
    })


def _remote_source(
    ctx: RunContext,
    ds: DatasetConfig,
    whitelist: Whitelist,
    stats: dict,
    *,
    allow_download: bool,
    pool: WhitelistPool | None = None,
) -> PreparedArchiveSource:
    if not ds.whitelist.index_glob and not ds.whitelist.id_modulus:
        raise ConfigError(f"dataset {ds.name!r}: remote whitelist requires indexes or ID buckets")
    staging, root = _snapshot_root(ctx, ds)
    listing_path = root / ".archive-listing.json"
    if allow_download:
        from huggingface_hub import HfApi, snapshot_download

        names = tuple(sorted({
            _relative_name(name, description="repository file path")
            for name in HfApi().list_repo_files(
                repo_id=ds.repo_id, repo_type="dataset", revision=ds.revision
            )
        }))
        root.mkdir(parents=True, exist_ok=True)
        if ds.whitelist.index_glob:
            index_names = _remote_indexes(names, ds.whitelist.index_glob)
            if not index_names:
                raise ConfigError(
                    f"dataset {ds.name!r}: no archive indexes match {ds.whitelist.index_glob!r}"
                )
            for name in index_names:
                _path_under(root, name, description="archive index")
            xet_cache = staging / ".hf_xet"
            xet_cache.mkdir(parents=True, exist_ok=True)
            os.environ["HF_XET_CACHE"] = str(xet_cache)
            snapshot_download(
                repo_id=ds.repo_id,
                repo_type="dataset",
                revision=ds.revision,
                local_dir=root,
                allow_patterns=[glob.escape(name) for name in index_names],
                max_workers=ctx.cfg.download.max_workers,
            )
        listing = {"repo_id": ds.repo_id, "revision": ds.revision, "files": names}
        temporary = listing_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(listing), encoding="utf-8")
        temporary.replace(listing_path)
    else:
        names = _read_listing(listing_path, ds)
        if ds.whitelist.index_glob:
            index_names = _remote_indexes(names, ds.whitelist.index_glob)
    if ds.whitelist.id_modulus:
        selected = _select_buckets(ds, whitelist, stats)
    else:
        selected = _select_indexes(
            root, index_names, ds, whitelist, stats,
            missing_is_cache_miss=not allow_download, pool=pool,
        )
    available = set(names)
    missing = [name for name in selected if name not in available]
    if missing:
        raise ConfigError(f"dataset {ds.name!r}: mapped archive absent from revision: {missing[0]}")
    # An index-only cache must never count as having downloaded the selected TARs.
    # Conversely, an empty selection must never become an unrestricted snapshot.
    if selected and allow_download:
        for name in selected:
            _path_under(root, name, description="selected archive")
        xet_cache = staging / ".hf_xet"
        xet_cache.mkdir(parents=True, exist_ok=True)
        os.environ["HF_XET_CACHE"] = str(xet_cache)
        snapshot_download(
            repo_id=ds.repo_id,
            repo_type="dataset",
            revision=ds.revision,
            local_dir=root,
            allow_patterns=[glob.escape(name) for name in selected],
            max_workers=ctx.cfg.download.max_workers,
        )
    archives = tuple(
        _file_under(
            root, name, description="selected archive", missing_is_cache_miss=not allow_download
        )
        for name in selected
    )
    return PreparedArchiveSource(root, archives, stats)


def prepare_filtered_source(
    ctx: RunContext, ds: DatasetConfig, *, allow_download: bool, workers: int = 1
) -> PreparedArchiveSource:
    """Return only whitelist-selected archive paths; never inspect TAR payloads."""
    if ds.whitelist is None:
        raise ConfigError(f"dataset {ds.name!r}: archive selection requires a whitelist")
    if ctx.rank != 0:
        raise RuntimeError("archive selection must only run on rank 0")
    with Whitelist(ds.whitelist.path, ds.name) as whitelist:
        stats = {
            "whitelist_id": whitelist.identity["content_fingerprint"],
            "whitelist": whitelist.identity,
            "indexes_scanned": 0,
            "archives_considered": 0,
            "archives_selected": 0,
            "archives_skipped": 0,
            "indexed_members_matched": 0,
        }
        with WhitelistPool(ds, workers, whitelist=whitelist) as pool:
            if ds.is_local:
                return _local_source(ds, whitelist, stats, pool=pool)
            return _remote_source(
                ctx, ds, whitelist, stats, allow_download=allow_download, pool=pool
            )
