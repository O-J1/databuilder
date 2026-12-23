"""Strict CSV-to-archive image label joins without loading image payloads."""

from __future__ import annotations

import csv
import io
from pathlib import Path, PurePosixPath

from .config import ConfigError, DatasetConfig
from .stages.common import label_from_value

MAX_LABEL_CSV_BYTES = 64 * 1024 * 1024


def _relative_name(value: str, description: str) -> str:
    """Normalize separators while refusing ambiguous or escaping paths."""
    name = value.replace("\\", "/")
    if (
        not name
        or len(name) > 4096
        or "\x00" in name
        or ":" in name
        or name.startswith("/")
        or any(part in {"", ".", ".."} for part in name.split("/"))
    ):
        raise ConfigError(f"{description}: unsafe relative filename {value!r}")
    return name


class ArchiveLabelReader:
    """Load one dataset's sidecar and consume exactly one row per archive image.

    Exact normalized paths take priority. Basename matching handles a ZIP root
    directory omitted by a sidecar, but only when that basename is unambiguous.
    A reader spans all archives of a dataset; ``finish`` checks complete coverage.
    """

    def __init__(self, ds: DatasetConfig, source_dir: Path) -> None:
        self._description = f"dataset {ds.name!r} archive labels"
        config = ds.archive_labels
        if config is None:
            raise ConfigError(f"{self._description}: no archive_labels configured")
        relative = _relative_name(config.path, self._description)
        root = source_dir.resolve()
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ConfigError(f"{self._description}: CSV path escapes the source directory")
        try:
            if path.stat().st_size > MAX_LABEL_CSV_BYTES:
                raise ConfigError(f"{self._description}: CSV exceeds {MAX_LABEL_CSV_BYTES} bytes")
            with path.open("rb") as stream:
                raw = stream.read(MAX_LABEL_CSV_BYTES + 1)
        except OSError as exc:
            raise ConfigError(f"{self._description}: cannot read {relative!r}: {exc}") from exc
        if len(raw) > MAX_LABEL_CSV_BYTES:
            raise ConfigError(f"{self._description}: CSV exceeds {MAX_LABEL_CSV_BYTES} bytes")
        self._labels: dict[str, str] = {}
        self._basenames: dict[str, str | None] = {}
        self._used: dict[str, str] = {}
        try:
            reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
            fields = reader.fieldnames or []
            if len(fields) != len(set(fields)):
                raise ConfigError(f"{self._description}: duplicate CSV headers")
            if not {config.filename_column, config.label_column}.issubset(fields):
                raise ConfigError(
                    f"{self._description}: CSV requires columns "
                    f"{config.filename_column!r} and {config.label_column!r}"
                )
            for row in reader:
                if None in row or any(value is None for value in row.values()):
                    raise ConfigError(f"{self._description}: malformed CSV row {reader.line_num}")
                key = _relative_name(row[config.filename_column], self._description)
                if key in self._labels:
                    raise ConfigError(f"{self._description}: duplicate filename {key!r}")
                label = label_from_value(ds, row[config.label_column])
                if label not in {"real", "fake"}:
                    raise ConfigError(
                        f"{self._description}: unrecognized label "
                        f"{row[config.label_column]!r} for {key!r}"
                    )
                self._labels[key] = label
                basename = PurePosixPath(key).name
                self._basenames[basename] = (
                    None if basename in self._basenames else key
                )
        except (UnicodeError, csv.Error) as exc:
            raise ConfigError(f"{self._description}: invalid UTF-8 CSV: {exc}") from exc
        if not self._labels:
            raise ConfigError(f"{self._description}: CSV contains no image labels")

    def label_for(self, member_name: str) -> str:
        name = _relative_name(member_name, self._description)
        key = name
        if key not in self._labels:
            basename = PurePosixPath(name).name
            if basename not in self._basenames:
                raise ConfigError(f"{self._description}: missing label for {name!r}")
            key = self._basenames[basename]
            if key is None:
                raise ConfigError(f"{self._description}: ambiguous basename for {name!r}")
        if key in self._used:
            raise ConfigError(
                f"{self._description}: label {key!r} already matched "
                f"{self._used[key]!r}; cannot match {name!r} again"
            )
        self._used[key] = name
        return self._labels[key]

    def finish(self) -> None:
        missing = len(self._labels) - len(self._used)
        if missing:
            example = next(key for key in self._labels if key not in self._used)
            raise ConfigError(
                f"{self._description}: {missing} unused CSV labels; "
                f"no image matched {example!r}"
            )
