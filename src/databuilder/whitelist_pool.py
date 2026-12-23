"""Bounded, ordered whitelist lookups with one SQLite reader per worker."""

from __future__ import annotations

import atexit
import bz2
import gzip
import lzma
import multiprocessing
import tarfile
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path, PurePosixPath
from tarfile import TarInfo
from typing import Self, TypeVar

from .config import DatasetConfig
from .utils import IMAGE_SUFFIXES
from .whitelist import Whitelist

_BATCH_SIZE = 1024
_worker_reader: Whitelist | None = None
_T = TypeVar("_T")
_R = TypeVar("_R")


def _initialize_worker(path: str, dataset: str) -> None:
    global _worker_reader
    _worker_reader = Whitelist(path, dataset)
    atexit.register(_worker_reader.close)


def _allow_names(names: tuple[str | None, ...]) -> tuple[bool, ...]:
    assert _worker_reader is not None
    return tuple(name is None or _worker_reader.allows_member(name) for name in names)


def _match_index(args: tuple[Path, bool]) -> int:
    # Imported here to keep archive selection and the worker pool independent at import time.
    from .archive_selection import _index_matches

    assert _worker_reader is not None
    path, missing_is_cache_miss = args
    return _index_matches(path, _worker_reader, missing_is_cache_miss=missing_is_cache_miss)


class WhitelistPool:
    """Reuse a fixed number of readers across every archive in one dataset.

    Only names and lookup results cross process boundaries; image payloads stay in
    the caller. Ordered, bounded submission also limits TAR-header lookahead.
    """

    def __init__(
        self, ds: DatasetConfig, workers: int = 1, *, whitelist: Whitelist | None = None
    ) -> None:
        if ds.whitelist is None:
            raise ValueError("whitelist pool requires a configured whitelist")
        if workers < 1:
            raise ValueError("whitelist workers must be at least one")
        self.ds = ds
        self.workers = workers
        self.whitelist = whitelist
        self._owns_reader = whitelist is None
        self._executor: ProcessPoolExecutor | None = None

    @property
    def identity(self) -> dict:
        if self.whitelist is None:
            raise RuntimeError("whitelist pool is not open")
        return self.whitelist.identity

    def __enter__(self) -> Self:
        if self._owns_reader:
            self.whitelist = Whitelist(self.ds.whitelist.path, self.ds.name)
        if self.workers > 1:
            try:
                self._executor = ProcessPoolExecutor(
                    max_workers=self.workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_initialize_worker,
                    initargs=(str(self.ds.whitelist.path), self.ds.name),
                )
            except BaseException:
                if self._owns_reader:
                    self.whitelist.close()
                    self.whitelist = None
                raise
        return self

    def __exit__(self, *_exc) -> None:
        try:
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)
                self._executor = None
        finally:
            if self._owns_reader and self.whitelist is not None:
                self.whitelist.close()
                self.whitelist = None

    def _ordered_map(
        self, function: Callable[[_T], _R], values: Iterable[_T]
    ) -> Iterator[tuple[_T, _R]]:
        assert self._executor is not None
        values = iter(values)
        pending = deque()
        try:
            for value in islice(values, 2 * self.workers):
                pending.append((value, self._executor.submit(function, value)))
            while pending:
                value, future = pending.popleft()
                yield value, future.result()
                try:
                    following = next(values)
                except StopIteration:
                    continue
                pending.append((following, self._executor.submit(function, following)))
        finally:
            for _, future in pending:
                future.cancel()

    def filter_members(self, members: Iterable[TarInfo]) -> Iterator[tuple[TarInfo, bool]]:
        """Yield every member and its decision, preserving sidecars and source order.

        Plain seekable TARs use batched header lookahead. Compressed and streaming
        TARs use the parent reader so extraction does not seek backwards or require
        repeatedly decompressing the archive.
        """
        if self.whitelist is None:
            raise RuntimeError("whitelist pool is not open")

        def member_name(member: TarInfo) -> str | None:
            if member.isfile() and PurePosixPath(member.name).suffix.lower() in IMAGE_SUFFIXES:
                return member.name
            return None

        sequential = self._executor is None
        if isinstance(members, tarfile.TarFile):
            fileobj = members.fileobj
            sequential = sequential or isinstance(fileobj, (gzip.GzipFile, bz2.BZ2File, lzma.LZMAFile))
            sequential = sequential or not getattr(fileobj, "seekable", lambda: False)()
        if sequential:
            for member in members:
                name = member_name(member)
                yield member, name is None or self.whitelist.allows_member(name)
            return

        # Keep TarInfo objects in this process, with at most two batches per worker
        # pending. Sending only names avoids serializing arbitrary TAR metadata.
        batches = deque()
        members = iter(members)

        def names() -> Iterator[tuple[str | None, ...]]:
            while batch := tuple(islice(members, _BATCH_SIZE)):
                batches.append(batch)
                yield tuple(member_name(member) for member in batch)

        for _, decisions in self._ordered_map(_allow_names, names()):
            yield from zip(batches.popleft(), decisions, strict=True)

    def index_matches(
        self, paths: Iterable[Path], *, missing_is_cache_miss: bool = False
    ) -> Iterator[int]:
        """Read and validate independent indexes in parallel using the same readers."""
        from .archive_selection import _index_matches

        if self.whitelist is None:
            raise RuntimeError("whitelist pool is not open")
        if self._executor is None:
            for path in paths:
                yield _index_matches(
                    path, self.whitelist, missing_is_cache_miss=missing_is_cache_miss
                )
            return
        tasks = ((path, missing_is_cache_miss) for path in paths)
        for _, matched in self._ordered_map(_match_index, tasks):
            yield matched

    def filter_names(self, names: Iterable[str]) -> Iterator[tuple[str, bool]]:
        """Filter image filenames in bounded batches without accessing their payloads."""
        if self.whitelist is None:
            raise RuntimeError("whitelist pool is not open")
        if self._executor is None:
            for name in names:
                yield name, self.whitelist.allows_member(name)
            return
        names = iter(names)

        def batches() -> Iterator[tuple[str, ...]]:
            while batch := tuple(islice(names, _BATCH_SIZE)):
                yield batch

        for batch, decisions in self._ordered_map(_allow_names, batches()):
            yield from zip(batch, decisions, strict=True)
