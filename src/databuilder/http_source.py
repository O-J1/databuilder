"""Download publisher-hosted dataset files into rank-zero staging."""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import json
import logging
import os
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

from .config import CSV_MAX_ROWS, ConfigError, DatasetConfig, SourceFileConfig
from .state import RunContext
from .wds import atomic_json

log = logging.getLogger("databuilder.http_source")
_CHUNK = 1024 * 1024
_MAX_MANIFEST_BYTES = 16 * 1024 * 1024


def staging_path(ctx: RunContext, ds: DatasetConfig) -> Path:
    identity = json.dumps({
        "files": [dataclasses.asdict(item) for item in ds.files],
        "file_list": dataclasses.asdict(ds.file_list) if ds.file_list else None,
    }, sort_keys=True)
    key = hashlib.sha256(identity.encode()).hexdigest()[:20]
    base = ctx.cfg.download.staging_dir or ctx.data_dir / ".databuilder-staging"
    root = base / ".http_snapshots" / ds.name / key
    if not root.resolve().is_relative_to(base.resolve()):
        raise ConfigError(f"dataset {ds.name!r}: HTTP staging path escapes staging directory")
    return root


def _verify(path: Path, spec: SourceFileConfig) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"missing downloaded source: {path}")
    size = path.stat().st_size
    if size == 0 or (spec.size and size != spec.size):
        raise ConfigError(f"downloaded source has incorrect size: {path} ({size} bytes)")
    if spec.checksum:
        algorithm, expected = spec.checksum.split(":")
        with path.open("rb") as stream:
            actual = hashlib.file_digest(stream, algorithm).hexdigest()
        if actual.lower() != expected.lower():
            raise ConfigError(f"downloaded source checksum mismatch: {path}")


def _transfer(spec: SourceFileConfig, target: Path, *, max_bytes: int = 0) -> None:
    partial = target.with_name(target.name + ".partial")
    state_path = target.with_name(target.name + ".partial.json")
    state = {}
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
    if not isinstance(state, dict):
        state = {}
    offset = partial.stat().st_size if partial.is_file() else 0
    validator = state.get("validator", "")
    if offset and not (validator or spec.checksum):
        offset = 0
    expected_size = spec.size or state.get("total", 0)
    if max_bytes and offset > max_bytes:
        raise ConfigError(f"source file exceeds {max_bytes} bytes: {spec.filename}")
    if offset and expected_size and offset == expected_size:
        _verify(partial, spec)
        partial.replace(target)
        state_path.unlink(missing_ok=True)
        return
    headers = {"User-Agent": "databuilder/0.1", "Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
        if validator:
            headers["If-Range"] = validator
    try:
        response = urlopen(Request(spec.url, headers=headers), timeout=60)
    except HTTPError as exc:
        if exc.code == 416 and offset:
            # The publisher changed the file or the old partial length is invalid.
            partial.unlink(missing_ok=True)
            state_path.unlink(missing_ok=True)
            return _transfer(spec, target, max_bytes=max_bytes)
        raise
    with response:
        if response.status == 206:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                 response.headers.get("Content-Range", ""))
            if not match or int(match[1]) != offset or int(match[2]) != int(match[3]) - 1:
                raise ConfigError(f"invalid HTTP range response for {spec.filename}")
            total = int(match[3])
        elif response.status == 200:
            offset = 0  # Server ignored Range or If-Range detected a changed file.
            total = int(response.headers.get("Content-Length", "0"))
        else:
            raise ConfigError(f"unexpected HTTP status {response.status} for {spec.filename}")
        if spec.size and total and total != spec.size:
            raise ConfigError(f"publisher size changed for {spec.filename}: {total} bytes")
        if max_bytes and total > max_bytes:
            raise ConfigError(f"source file exceeds {max_bytes} bytes: {spec.filename}")
        etag = response.headers.get("ETag", "")
        validator = etag if etag and not etag.startswith("W/") else (
            response.headers.get("Last-Modified", "")
        )
        # Open/truncate before updating state so old bytes never acquire a new validator.
        with partial.open("ab" if offset else "wb") as stream:
            atomic_json(state_path, {"validator": validator, "total": total})
            written = offset
            last_log = time.monotonic()
            while chunk := response.read(_CHUNK):
                stream.write(chunk)
                written += len(chunk)
                if max_bytes and written > max_bytes:
                    raise ConfigError(f"source file exceeds {max_bytes} bytes: {spec.filename}")
                if total and written > total:
                    raise ConfigError(f"HTTP response exceeded its size for {spec.filename}")
                if time.monotonic() - last_log >= 20:
                    log.info("Downloading %s: %d / %s bytes", spec.filename, written, total or "?")
                    last_log = time.monotonic()
            stream.flush()
            os.fsync(stream.fileno())
        if total and written != total:
            raise OSError(f"incomplete download of {spec.filename}: {written}/{total} bytes")
    _verify(partial, spec)
    partial.replace(target)
    state_path.unlink(missing_ok=True)


def _prepare_file(
    spec: SourceFileConfig, target: Path, *, allow_download: bool, max_bytes: int = 0,
) -> None:
    if target.is_file() or not allow_download:
        _verify(target, spec)
        if max_bytes and target.stat().st_size > max_bytes:
            raise ConfigError(f"source file exceeds {max_bytes} bytes: {spec.filename}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading publisher source %s", spec.filename)
    for attempt in range(3):
        try:
            _transfer(spec, target, max_bytes=max_bytes)
            return
        except ConfigError:
            # A corrupt completed partial must not poison every subsequent retry/run.
            target.with_name(target.name + ".partial").unlink(missing_ok=True)
            target.with_name(target.name + ".partial.json").unlink(missing_ok=True)
            raise
        except OSError as exc:
            if attempt == 2:
                raise ConfigError(f"could not download {spec.filename}: {exc}") from exc
            log.warning("Download interrupted for %s; retrying: %s", spec.filename, exc)


def _manifest_files(
    ds: DatasetConfig, root: Path, *, allow_download: bool,
) -> tuple[SourceFileConfig, ...]:
    manifest = ds.file_list
    assert manifest is not None
    path = root / ".http-metadata" / "file-list"
    _prepare_file(
        SourceFileConfig(manifest.url, "file-list", manifest.checksum), path,
        allow_download=allow_download, max_bytes=_MAX_MANIFEST_BYTES,
    )
    data = path.read_bytes()  # Both transferred and cached metadata have a strict size bound.
    try:
        if zipfile.is_zipfile(io.BytesIO(data)):
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                members = [item for item in archive.infolist() if not item.is_dir()]
                if len(members) != 1 or not members[0].filename.lower().endswith(".csv"):
                    raise ConfigError("publisher file list ZIP must contain exactly one CSV")
                if members[0].file_size > _MAX_MANIFEST_BYTES:
                    raise ConfigError("publisher file list CSV exceeds the 16 MiB limit")
                with archive.open(members[0]) as stream:
                    data = stream.read(_MAX_MANIFEST_BYTES + 1)
                if len(data) > _MAX_MANIFEST_BYTES:
                    raise ConfigError("publisher file list CSV exceeds the 16 MiB limit")
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        if not reader.fieldnames or reader.fieldnames.count(manifest.column) != 1:
            raise ConfigError(f"publisher file list needs one {manifest.column!r} column")
        files = []
        names = set()
        for row_number, row in enumerate(reader, start=1):
            if row_number > CSV_MAX_ROWS:
                raise ConfigError("publisher file list exceeds the row limit")
            url = (row.get(manifest.column) or "").strip()
            # URL paths use POSIX separators on every platform. Do not rewrite publisher URLs.
            filename = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
            spec = SourceFileConfig(url, filename)
            if filename.casefold() in names:
                raise ConfigError(f"duplicate filename in publisher file list: {filename}")
            names.add(filename.casefold())
            files.append(spec)
        if not files:
            raise ConfigError("publisher file list contains no source URLs")
        return tuple(files)
    except (UnicodeError, csv.Error, zipfile.BadZipFile, RuntimeError) as exc:
        raise ConfigError(f"invalid publisher file list: {exc}") from exc


def prepare_source(ctx: RunContext, ds: DatasetConfig, *, allow_download: bool) -> Path:
    if ctx.rank != 0:
        raise RuntimeError("HTTP source preparation only runs on rank 0")
    root = staging_path(ctx, ds)
    specs = _manifest_files(ds, root, allow_download=allow_download) if ds.file_list else ds.files

    def prepare(spec: SourceFileConfig) -> None:
        target = root / spec.filename
        if not target.resolve().is_relative_to(root.resolve()):
            raise ConfigError(f"download target escapes staging directory: {target}")
        _prepare_file(spec, target, allow_download=allow_download)

    # Only rank zero downloads; workers on other SLURM nodes consume the completed shared output.
    if len(specs) > 1 and ctx.cfg.download.max_workers > 1 and allow_download:
        with ThreadPoolExecutor(max_workers=ctx.cfg.download.max_workers) as executor:
            for _ in executor.map(prepare, specs):
                pass
    else:
        for spec in specs:
            prepare(spec)
    return root
