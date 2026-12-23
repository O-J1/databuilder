"""Portable dataset-bound ID whitelists from metadata or exported SQL IDs."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import logging
import os
import re
import sqlite3
import tempfile
import time
import zipfile
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, BinaryIO, Self

from .config import ConfigError

if TYPE_CHECKING:
    from .config import Config, DatasetConfig

log = logging.getLogger("databuilder.whitelist")

SCHEMA_VERSION = 1
DANBOORU_SCHEMA_VERSION = 2
DEFAULT_CUTOFF = "2022-10-21T00:00:00Z"
_BATCH_SIZE = 5_000
_MAX_ID = (1 << 63) - 1
_IDENTITY_KEYS = (
    "schema_version", "dataset", "source", "date_field", "cutoff", "content_fingerprint",
)
_DANBOORU_IDENTITY_KEYS = (
    "schema_version", "dataset", "source", "key_type", "selection", "content_fingerprint",
)
_MAX_ID_LINE_BYTES = 4096


def _positive_id(value: object) -> bool:
    return type(value) is int and 0 < value <= _MAX_ID


def _timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        return parsed.astimezone(UTC)
    except (ValueError, OverflowError):
        return None


def _cutoff(value: str) -> tuple[datetime, str]:
    parsed = _timestamp(value)
    if parsed is None:
        raise ConfigError("whitelist cutoff must be an ISO timestamp with a timezone")
    return parsed, parsed.isoformat().replace("+00:00", "Z")


def _policy(dataset: str, cutoff: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "source": "artstation",
        "date_field": "published_at",
        "cutoff": cutoff,
    }


def _danbooru_policy(dataset: str) -> dict:
    return {
        "schema_version": DANBOORU_SCHEMA_VERSION,
        "dataset": dataset,
        "source": "danbooru",
        "key_type": "post_id",
        "selection": "imported_ids",
    }


def _fingerprint(policy: dict):
    digest = hashlib.sha256()
    digest.update(f"databuilder-whitelist-v{policy['schema_version']}\n".encode("ascii"))
    digest.update(json.dumps(policy, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    digest.update(b"\n")
    return digest


def _hash_id(digest, image_id: int) -> None:
    digest.update(f"{image_id}\n".encode("ascii"))


@contextmanager
def _project_stream(path: Path) -> Iterator[tuple[BinaryIO, dict]]:
    stat = path.stat()
    provenance = {
        "path": str(path.resolve()),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as archive:
            members = [
                member for member in archive.infolist()
                if not member.is_dir() and member.filename.lower().endswith(".json")
            ]
            if len(members) != 1:
                raise ConfigError(f"{path}: expected exactly one JSON member in project ZIP")
            member = members[0]
            provenance.update({
                "member": member.filename,
                "member_size_bytes": member.file_size,
                "member_crc32": f"{member.CRC:08x}",
            })
            with archive.open(member) as stream:
                yield stream, provenance
    elif path.suffix.lower() == ".json":
        with path.open("rb") as stream:
            yield stream, provenance
    else:
        raise ConfigError(f"{path}: project input must be a JSON or ZIP file")
    current = path.stat()
    if (current.st_size, current.st_mtime_ns) != (stat.st_size, stat.st_mtime_ns):
        raise ConfigError(f"project input changed while being read: {path}")


class _ArrayStream(io.RawIOBase):
    """Replay the small header inspected before streaming a project array."""

    def __init__(self, prefix: bytes, stream: BinaryIO) -> None:
        super().__init__()
        self.prefix = memoryview(prefix)
        self.stream = stream

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        target = memoryview(buffer)
        copied = min(len(target), len(self.prefix))
        target[:copied] = self.prefix[:copied]
        self.prefix = self.prefix[copied:]
        if copied < len(target):
            copied += self.stream.readinto(target[copied:]) or 0
        return copied


def _projects(stream: BinaryIO, source: Path) -> Iterator[dict]:
    # Validate the root with a bounded header read, then let ijson's native
    # backend construct one project at a time. A Python loop over every JSON
    # token adds substantial overhead to these tens-of-gigabytes exports.
    try:
        import ijson
    except ImportError as exc:
        raise ConfigError("building a whitelist requires the ijson dependency") from exc

    try:
        while True:
            header = stream.read(4096)
            prefix = header.lstrip(b" \t\r\n")
            if prefix or not header:
                break
        if not prefix.startswith(b"["):
            raise ConfigError(f"{source}: project JSON must contain a top-level array")
        with _ArrayStream(prefix, stream) as prefixed:
            for project in ijson.items(prefixed, "item", multiple_values=False):
                if not isinstance(project, dict):
                    raise ConfigError(f"{source}: project array must contain objects")
                yield project
    except (ijson.JSONError, UnicodeError) as exc:
        raise ConfigError(f"invalid project JSON in {source}: {exc}") from exc


class _Progress:
    def __init__(self, counts: dict, source: str = "ArtStation") -> None:
        self.counts = counts
        self.source = source
        self.last_log = time.monotonic()

    def report(self, *, force: bool = False) -> None:
        now = time.monotonic()
        if force or now - self.last_log >= 20:
            log.info("%s whitelist progress: %s", self.source, self.counts)
            self.last_log = now

    def sqlite_progress(self) -> int:
        self.report()
        return 0


def _scratch_tables(db: sqlite3.Connection) -> None:
    db.executescript("""
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        PRAGMA temp_store = FILE;
        PRAGMA cache_size = -16384;
        CREATE TABLE projects (id INTEGER PRIMARY KEY, eligible INTEGER NOT NULL);
        CREATE TABLE assets (
            id INTEGER PRIMARY KEY,
            project_id INTEGER,
            unambiguous INTEGER NOT NULL
        );
    """)


def _collect(
    db: sqlite3.Connection, paths: list[Path], cutoff: datetime, counts: dict
) -> list[dict]:
    projects: list[tuple[int, int]] = []
    assets: list[tuple[int, int | None, int]] = []
    progress = _Progress(counts)
    db.set_progress_handler(progress.sqlite_progress, 100_000)
    provenance = []

    def flush() -> None:
        db.executemany(
            "INSERT INTO projects VALUES (?, ?) ON CONFLICT(id) DO UPDATE "
            "SET eligible = MIN(projects.eligible, excluded.eligible)",
            projects,
        )
        db.executemany(
            "INSERT INTO assets VALUES (?, ?, ?) ON CONFLICT(id) DO UPDATE "
            "SET unambiguous = assets.unambiguous AND excluded.unambiguous "
            "AND (assets.project_id IS excluded.project_id)",
            assets,
        )
        db.commit()
        projects.clear()
        assets.clear()
        progress.report()

    for path in paths:
        log.info("Streaming ArtStation project metadata from %s", path)
        with _project_stream(path) as (stream, source):
            provenance.append(source)
            for project in _projects(stream, path):
                counts["project_records"] += 1
                project_id = project.get("id", project.get("_id"))
                valid_id = _positive_id(project_id)
                if not valid_id:
                    counts["invalid_project_ids"] += 1
                    project_id = None
                published = _timestamp(project.get("published_at"))
                if published is None:
                    counts["invalid_or_missing_dates"] += 1
                elif published >= cutoff:
                    counts["dates_at_or_after_cutoff"] += 1
                eligible = valid_id and published is not None and published < cutoff
                if eligible:
                    counts["eligible_project_records"] += 1
                if valid_id:
                    projects.append((project_id, int(eligible)))
                project_assets = project.get("assets")
                if project_assets is None:
                    project_assets = []
                if not isinstance(project_assets, list):
                    raise ConfigError(f"{path}: project {project_id!r} assets must be an array")
                for asset in project_assets:
                    if not isinstance(asset, dict) or asset.get("asset_type") != "image":
                        counts["ignored_non_image_assets"] += 1
                        continue
                    counts["image_asset_records"] += 1
                    asset_id = asset.get("id")
                    if not _positive_id(asset_id):
                        counts["invalid_asset_ids"] += 1
                        continue
                    assets.append((asset_id, project_id, int(valid_id)))
                    if len(assets) >= _BATCH_SIZE:
                        flush()
                if len(projects) >= _BATCH_SIZE:
                    flush()
                progress.report()
        flush()
    progress.report(force=True)
    return provenance


def _publish(temporary: Path, output: Path, *, overwrite: bool) -> None:
    if overwrite:
        os.replace(temporary, output)
    else:
        # Unlike replace/rename on POSIX, link fails atomically if an output
        # appeared while the potentially long metadata scan was in progress.
        os.link(temporary, output)
        temporary.unlink()


def build_artstation_whitelist(
    projects: list[Path],
    output: Path,
    *,
    dataset: str,
    before: str = DEFAULT_CUTOFF,
    export_ids: Path | None = None,
    overwrite: bool = False,
) -> dict:
    """Build a completed whitelist without extracting JSON or opening images.

    Duplicate projects qualify only if every supplied record qualifies. An
    image ID claimed by different projects, or a project without a valid ID,
    is excluded. A project date says nothing about later edits to its images.
    """
    if not isinstance(dataset, str) or not dataset.strip():
        raise ConfigError("whitelist dataset must be a non-empty dataset name")
    if not projects:
        raise ConfigError("at least one project JSON or ZIP input is required")
    cutoff, normalized_cutoff = _cutoff(before)
    inputs = [Path(path).resolve() for path in projects]
    output = Path(output).resolve()
    export_ids = Path(export_ids).resolve() if export_ids is not None else None
    if output in inputs or export_ids in inputs:
        raise ConfigError("whitelist outputs must not overwrite project inputs")
    if export_ids == output:
        raise ConfigError("the ID text export and SQLite whitelist need different paths")
    for destination in (output, export_ids):
        if destination is not None and destination.exists() and not overwrite:
            raise ConfigError(f"output already exists: {destination}; use overwrite to replace it")
    for path in inputs:
        if not path.is_file():
            raise ConfigError(f"project input does not exist: {path}")

    counts = dict.fromkeys((
        "project_records", "eligible_project_records", "invalid_project_ids",
        "invalid_or_missing_dates", "dates_at_or_after_cutoff", "image_asset_records",
        "ignored_non_image_assets", "invalid_asset_ids",
    ), 0)
    policy = _policy(dataset, normalized_cutoff)
    output.parent.mkdir(parents=True, exist_ok=True)
    export_temporary: Path | None = None
    try:
        with tempfile.TemporaryDirectory(prefix=".artstation-whitelist-", dir=output.parent) as tmp:
            temporary_root = Path(tmp)
            scratch = sqlite3.connect(temporary_root / "scratch.sqlite")
            try:
                _scratch_tables(scratch)
                sources = _collect(scratch, inputs, cutoff, counts)
                artifact = temporary_root / "whitelist.sqlite"
                result = sqlite3.connect(artifact)
                export_handle = None
                with ExitStack() as handles:
                    handles.callback(result.close)
                    result.executescript("""
                        CREATE TABLE allowed_ids (id INTEGER PRIMARY KEY);
                        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                    """)
                    if export_ids is not None:
                        export_ids.parent.mkdir(parents=True, exist_ok=True)
                        export_handle = handles.enter_context(tempfile.NamedTemporaryFile(
                            mode="w", encoding="ascii", newline="\n", delete=False,
                            prefix=f".{export_ids.name}.", suffix=".partial", dir=export_ids.parent,
                        ))
                        export_temporary = Path(export_handle.name)
                    progress = _Progress(counts)
                    scratch.set_progress_handler(progress.sqlite_progress, 100_000)
                    rows = scratch.execute(
                        "SELECT a.id FROM assets a JOIN projects p ON p.id = a.project_id "
                        "WHERE a.unambiguous = 1 AND p.eligible = 1 ORDER BY a.id"
                    )
                    digest = _fingerprint(policy)
                    count = 0
                    while batch := rows.fetchmany(_BATCH_SIZE):
                        result.executemany("INSERT INTO allowed_ids VALUES (?)", batch)
                        for (image_id,) in batch:
                            _hash_id(digest, image_id)
                            if export_handle is not None:
                                export_handle.write(f"{image_id}\n")
                        count += len(batch)
                        counts["allowed_ids_written"] = count
                        progress.report()
                    metadata = {
                        **policy,
                        "state": "complete",
                        "count": count,
                        "content_fingerprint": digest.hexdigest(),
                        "sources": sources,
                        "counts": counts,
                    }
                    result.executemany(
                        "INSERT INTO metadata VALUES (?, ?)",
                        ((key, json.dumps(value, sort_keys=True)) for key, value in metadata.items()),
                    )
                    result.commit()
                    if export_handle is not None:
                        export_handle.flush()
                        os.fsync(export_handle.fileno())
            finally:
                scratch.close()
            _publish(artifact, output, overwrite=overwrite)
            if export_temporary is not None:
                _publish(export_temporary, export_ids, overwrite=overwrite)
        log.info("Completed ArtStation whitelist %s: %d image IDs", output, metadata["count"])
        return metadata
    except (OSError, sqlite3.Error, zipfile.BadZipFile, RuntimeError) as exc:
        raise ConfigError(f"could not build ArtStation whitelist: {exc}") from exc
    finally:
        if export_temporary is not None:
            export_temporary.unlink(missing_ok=True)


def _input_signature(stat: os.stat_result) -> tuple[int, ...]:
    # Windows path-stat and handle-fstat can disagree about ctime semantics.
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def _import_post_ids(
    source: Path, db: sqlite3.Connection, counts: dict
) -> tuple[dict, tuple[int, ...]]:
    """Read bounded CSV lines; SQLite holds the deduplicated set on disk."""
    before = source.stat()
    signature = _input_signature(before)
    digest = hashlib.sha256()
    batch: list[tuple[int]] = []
    progress = _Progress(counts, "Danbooru")
    first_record = True
    with source.open("rb") as stream:
        if _input_signature(os.fstat(stream.fileno())) != signature:
            raise ConfigError(f"ID input changed before being read: {source}")
        line_number = 0
        while raw := stream.readline(_MAX_ID_LINE_BYTES + 1):
            line_number += 1
            digest.update(raw)
            if len(raw) > _MAX_ID_LINE_BYTES:
                raise ConfigError(f"{source}: line {line_number} exceeds the ID line limit")
            try:
                line = raw.decode("utf-8-sig" if line_number == 1 else "utf-8").strip()
                if not line:
                    counts["blank_lines"] += 1
                    continue
                row = next(csv.reader([line], strict=True))
            except (UnicodeError, csv.Error) as exc:
                raise ConfigError(f"{source}: invalid CSV on line {line_number}: {exc}") from exc
            if len(row) != 1:
                raise ConfigError(f"{source}: line {line_number} must contain one ID column")
            value = row[0].strip()
            if first_record and value.lower() == "id":
                counts["header_rows"] += 1
                first_record = False
                continue
            first_record = False
            digits = value.lstrip("0")
            if (
                not re.fullmatch("[0-9]+", value)
                or not digits
                or len(digits) > 19
                or int(digits) > _MAX_ID
            ):
                raise ConfigError(
                    f"{source}: line {line_number} must be a positive 64-bit integer post ID"
                )
            batch.append((int(digits),))
            counts["input_id_rows"] += 1
            if len(batch) >= _BATCH_SIZE:
                db.executemany("INSERT OR IGNORE INTO allowed_ids VALUES (?)", batch)
                db.commit()
                batch.clear()
                progress.report()
        if _input_signature(os.fstat(stream.fileno())) != signature:
            raise ConfigError(f"ID input changed while being read: {source}")
    if _input_signature(source.stat()) != signature:
        raise ConfigError(f"ID input changed while being read: {source}")
    if batch:
        db.executemany("INSERT OR IGNORE INTO allowed_ids VALUES (?)", batch)
        db.commit()
    progress.report(force=True)
    return {
        "path": str(source),
        "size_bytes": before.st_size,
        "mtime_ns": before.st_mtime_ns,
        "sha256": digest.hexdigest(),
        "format": "single_column_ids",
    }, signature


def build_danbooru_whitelist(
    ids: Path, output: Path, *, dataset: str, overwrite: bool = False,
) -> dict:
    """Import an SQL-exported post-ID list; filtering remains the SQL's job.

    Accept UTF-8 text or one-column CSV, an optional ``id`` header and BOM,
    and blank lines. IDs must be positive signed-64-bit decimal integers.
    No artist, score, date, or deletion conditions are independently checked.
    """
    if not isinstance(dataset, str) or not dataset.strip():
        raise ConfigError("whitelist dataset must be a non-empty dataset name")
    source = Path(ids).resolve()
    output = Path(output).resolve()
    if not source.is_file():
        raise ConfigError(f"ID input does not exist: {source}")
    if output == source or (output.exists() and source.samefile(output)):
        raise ConfigError("whitelist output must not overwrite the ID input")
    if output.exists() and not overwrite:
        raise ConfigError(f"output already exists: {output}; use overwrite to replace it")

    counts = dict.fromkeys(("input_id_rows", "header_rows", "blank_lines"), 0)
    policy = _danbooru_policy(dataset)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".danbooru-whitelist-", dir=output.parent) as tmp:
            artifact = Path(tmp) / "whitelist.sqlite"
            result = sqlite3.connect(artifact)
            try:
                result.executescript("""
                    PRAGMA journal_mode = OFF;
                    PRAGMA synchronous = OFF;
                    PRAGMA temp_store = FILE;
                    PRAGMA cache_size = -16384;
                    CREATE TABLE allowed_ids (id INTEGER PRIMARY KEY);
                    CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                """)
                provenance, input_signature = _import_post_ids(source, result, counts)
                digest = _fingerprint(policy)
                count = 0
                progress = _Progress(counts, "Danbooru")
                for (post_id,) in result.execute("SELECT id FROM allowed_ids ORDER BY id"):
                    _hash_id(digest, post_id)
                    count += 1
                    if count % _BATCH_SIZE == 0:
                        counts["allowed_ids_written"] = count
                        progress.report()
                counts.update({
                    "allowed_ids_written": count,
                    "duplicate_id_rows": counts["input_id_rows"] - count,
                })
                metadata = {
                    **policy,
                    "state": "complete",
                    "count": count,
                    "content_fingerprint": digest.hexdigest(),
                    "sources": [provenance],
                    "counts": counts,
                }
                result.executemany(
                    "INSERT INTO metadata VALUES (?, ?)",
                    ((key, json.dumps(value, sort_keys=True)) for key, value in metadata.items()),
                )
                result.commit()
            finally:
                result.close()
            if _input_signature(source.stat()) != input_signature:
                raise ConfigError(f"ID input changed while building whitelist: {source}")
            _publish(artifact, output, overwrite=overwrite)
        log.info("Completed Danbooru whitelist %s: %d post IDs", output, metadata["count"])
        return metadata
    except (OSError, sqlite3.Error, RuntimeError) as exc:
        raise ConfigError(f"could not build Danbooru whitelist: {exc}") from exc


class Whitelist:
    """Read-only, dataset-bound membership checks against a portable artifact."""

    def __init__(self, path: Path | str, dataset: str, *, verify: bool = False) -> None:
        self.path = Path(path)
        self._db: sqlite3.Connection | None = None
        try:
            self._db = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
            self.metadata = {
                key: json.loads(value)
                for key, value in self._db.execute("SELECT key, value FROM metadata")
            }
            self._validate(dataset)
            identity_keys = (
                _IDENTITY_KEYS if self.metadata["schema_version"] == SCHEMA_VERSION
                else _DANBOORU_IDENTITY_KEYS
            )
            self.identity = {key: self.metadata[key] for key in identity_keys}
            self._db.execute("SELECT id FROM allowed_ids LIMIT 1").fetchone()
            if verify:
                self._verify()
        except ConfigError:
            self.close()
            raise
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError) as exc:
            self.close()
            raise ConfigError(f"invalid whitelist {self.path}: {exc}") from exc

    def _validate(self, dataset: str) -> None:
        metadata = self.metadata
        if (
            type(metadata.get("schema_version")) is not int
            or metadata["schema_version"] not in {SCHEMA_VERSION, DANBOORU_SCHEMA_VERSION}
        ):
            raise ConfigError(f"whitelist {self.path}: unsupported schema version")
        if metadata.get("state") != "complete":
            raise ConfigError(f"whitelist {self.path}: artifact is not complete")
        if metadata.get("dataset") != dataset:
            raise ConfigError(
                f"whitelist {self.path}: dataset {metadata.get('dataset')!r} "
                f"does not match configured dataset {dataset!r}"
            )
        if metadata["schema_version"] == SCHEMA_VERSION:
            if metadata.get("source") != "artstation" or metadata.get("date_field") != "published_at":
                raise ConfigError(f"whitelist {self.path}: unsupported source/date policy")
            _, cutoff = _cutoff(metadata.get("cutoff"))
            if metadata["cutoff"] != cutoff:
                raise ConfigError(f"whitelist {self.path}: cutoff must use canonical UTC format")
        elif any(metadata.get(key) != value for key, value in _danbooru_policy(dataset).items()):
            raise ConfigError(f"whitelist {self.path}: unsupported imported ID policy")
        fingerprint = metadata.get("content_fingerprint")
        if not isinstance(fingerprint, str) or not re.fullmatch("[0-9a-f]{64}", fingerprint):
            raise ConfigError(f"whitelist {self.path}: invalid content fingerprint")
        count = metadata.get("count")
        if type(count) is not int or count < 0:
            raise ConfigError(f"whitelist {self.path}: invalid ID count")

    def _verify(self) -> None:
        assert self._db is not None
        policy = (
            _policy(self.metadata["dataset"], self.metadata["cutoff"])
            if self.metadata["schema_version"] == SCHEMA_VERSION
            else _danbooru_policy(self.metadata["dataset"])
        )
        digest = _fingerprint(policy)
        count = 0
        progress = _Progress(
            {"verified_ids": 0}, "ArtStation" if policy["source"] == "artstation" else "Danbooru",
        )
        for (image_id,) in self._db.execute("SELECT id FROM allowed_ids ORDER BY id"):
            if not _positive_id(image_id):
                raise ConfigError(f"whitelist {self.path}: contains an invalid image ID")
            _hash_id(digest, image_id)
            count += 1
            if count % _BATCH_SIZE == 0:
                progress.counts["verified_ids"] = count
                progress.report()
        if count != self.metadata["count"]:
            raise ConfigError(f"whitelist {self.path}: ID count does not match metadata")
        if digest.hexdigest() != self.metadata["content_fingerprint"]:
            raise ConfigError(f"whitelist {self.path}: content fingerprint does not match IDs")

    def contains(self, image_id: int) -> bool:
        if not _positive_id(image_id):
            return False
        if self._db is None:
            raise RuntimeError("whitelist is closed")
        row = self._db.execute("SELECT 1 FROM allowed_ids WHERE id = ?", (image_id,)).fetchone()
        return row is not None


    def id_buckets(self, modulus: int) -> set[int]:
        """Return occupied modulo buckets without loading the ID set into Python."""
        if not _positive_id(modulus):
            raise ValueError("whitelist bucket modulus must be a positive 64-bit integer")
        if self._db is None:
            raise RuntimeError("whitelist is closed")
        return {
            row[0] for row in self._db.execute("SELECT DISTINCT id % ? FROM allowed_ids", (modulus,))
        }

    def allows_member(self, name: str) -> bool:
        stem = PurePosixPath(name.replace("\\", "/")).stem
        digits = stem.lstrip("0")
        if not re.fullmatch("[0-9]+", stem) or not digits or len(digits) > 19:
            return False
        return self.contains(int(digits))

    def close(self) -> None:
        if self._db is not None:
            self._db.close()
            self._db = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def selection_identity(ds: DatasetConfig, *, verify: bool = False) -> dict | None:
    configured = getattr(ds, "whitelist", None)
    if configured is None:
        return None
    with Whitelist(configured.path, ds.name, verify=verify) as whitelist:
        return dict(whitelist.identity)


def run_selection_identities(cfg: Config, *, verify: bool = False) -> dict[str, dict]:
    identities = {}
    for ds in cfg.datasets:
        identity = selection_identity(ds, verify=verify)
        if identity is not None:
            identities[ds.name] = identity
    return identities
