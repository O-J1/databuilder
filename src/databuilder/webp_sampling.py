"""Select lossy WebP files reproducibly without decoding or changing image bytes.

The RIFF parser identifies the image compression from chunk headers, including
animation frame chunks. It validates container/header structure, not the encoded
pixel bitstream (normal image validation remains responsible for that).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import PurePosixPath

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_MAX_CHUNKS = 100_000


class _InvalidWebP(ValueError):
    pass


def _chunks(data: bytes, start: int, end: int, budget: list[int]):
    """Yield payload boundaries, skipping opaque metadata without copying it."""
    while start < end:
        budget[0] -= 1
        if budget[0] < 0 or end - start < 8:
            raise _InvalidWebP
        tag = data[start:start + 4]
        size = int.from_bytes(data[start + 4:start + 8], "little")
        payload = start + 8
        stop = payload + size
        padded_stop = stop + (size & 1)
        if padded_stop > end or (size & 1 and data[stop] != 0):
            raise _InvalidWebP
        yield tag, payload, stop
        start = padded_stop


def _image_kind(data: bytes, tag: bytes, start: int, end: int) -> str:
    if tag == b"VP8L":
        if end - start < 5 or data[start] != 0x2F or data[start + 4] & 0xE0:
            raise _InvalidWebP
        return "lossless"
    # A WebP VP8 bitstream must start with a key frame header and start code.
    if (end - start < 10 or data[start] & 1 or
            data[start + 3:start + 6] != b"\x9d\x01\x2a" or
            int.from_bytes(data[start + 6:start + 8], "little") & 0x3FFF == 0 or
            int.from_bytes(data[start + 8:start + 10], "little") & 0x3FFF == 0):
        raise _InvalidWebP
    return "lossy"


def _frame_kind(data: bytes, start: int, end: int, budget: list[int]) -> str:
    if end - start < 16 or data[start + 15] & 0xFC:
        raise _InvalidWebP
    kind = None
    alpha = False
    for tag, payload, stop in _chunks(data, start + 16, end, budget):
        if tag == b"ALPH":
            if alpha or kind is not None or stop == payload:
                raise _InvalidWebP
            alpha = True
        elif tag in {b"VP8 ", b"VP8L"}:
            if kind is not None or (tag == b"VP8L" and alpha):
                raise _InvalidWebP
            kind = _image_kind(data, tag, payload, stop)
        elif tag in {b"VP8X", b"ANIM", b"ANMF"}:
            raise _InvalidWebP
    if kind is None:
        raise _InvalidWebP
    return kind


def _webp_kind(data: bytes) -> str | None:
    """Return lossless/lossy, or None for an unclassifiable WebP container."""
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        return None
    container_end = int.from_bytes(data[4:8], "little") + 8
    if not 12 <= container_end <= len(data):
        return None
    budget = [_MAX_CHUNKS]
    extended = False
    animated = False
    animation_header = False
    frames = 0
    lossy_frame = False
    alpha = False
    kind = None
    try:
        # RIFF readers may ignore trailing bytes; they are not image chunks.
        for tag, start, end in _chunks(data, 12, container_end, budget):
            if tag == b"VP8X":
                if start != 20 or extended or end - start != 10:
                    raise _InvalidWebP
                if data[start] & 0xC1 or data[start + 1:start + 4] != b"\0\0\0":
                    raise _InvalidWebP
                extended = True
                animated = bool(data[start] & 0x02)
            elif tag == b"ANIM":
                if not animated or animation_header or frames or end - start != 6:
                    raise _InvalidWebP
                animation_header = True
            elif tag == b"ANMF":
                if not animation_header or kind is not None:
                    raise _InvalidWebP
                frame_kind = _frame_kind(data, start, end, budget)
                frames += 1
                lossy_frame |= frame_kind == "lossy"
            elif tag == b"ALPH":
                if not extended or animated or alpha or kind is not None or start == end:
                    raise _InvalidWebP
                alpha = True
            elif tag in {b"VP8 ", b"VP8L"}:
                if animated or kind is not None or (tag == b"VP8L" and alpha):
                    raise _InvalidWebP
                kind = _image_kind(data, tag, start, end)
        if animated:
            if not animation_header or not frames:
                raise _InvalidWebP
            return "lossy" if lossy_frame else "lossless"
        return kind
    except _InvalidWebP:
        return None


class WebPSampler:
    """Keep all other formats/lossless WebP, sample lossy WebP by logical path.

    Sampling v1 hashes compact UTF-8 JSON ``[1, dataset, seed, posix_path]``
    using SHA-256. The unsigned 256-bit digest is compared with the exact
    fraction threshold. Source paths must be relative to the dataset, so host
    roots, rank, traversal order and worker count cannot affect the result.
    """

    def __init__(self, *, dataset: str, lossy_keep_fraction: float, seed: int):
        if not isinstance(dataset, str) or not dataset:
            raise ValueError("dataset must be a nonempty string")
        if (type(lossy_keep_fraction) not in {float, int} or
                not 0 <= lossy_keep_fraction <= 1 or not math.isfinite(lossy_keep_fraction)):
            raise ValueError("lossy_keep_fraction must be a finite number between 0 and 1")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        self.dataset = dataset
        self.seed = seed
        numerator, denominator = float(lossy_keep_fraction).as_integer_ratio()
        self._threshold = (numerator << 256) // denominator
        self.stats = dict.fromkeys((
            "non_webp_kept", "lossless_webp_kept", "lossy_webp_kept",
            "lossy_webp_excluded", "invalid_webp_excluded",
        ), 0)

    def allows(self, data: bytes, logical_path: str) -> bool:
        path = PurePosixPath(logical_path.replace("\\", "/")).as_posix()
        # A PNG must survive even when its filename has the wrong extension.
        if data.startswith(_PNG_SIGNATURE):
            self.stats["non_webp_kept"] += 1
            return True
        is_webp = data[:4] == b"RIFF" and data[8:12] == b"WEBP"
        if not is_webp and PurePosixPath(path).suffix.lower() != ".webp":
            self.stats["non_webp_kept"] += 1
            return True
        kind = _webp_kind(data)
        if kind is None:
            self.stats["invalid_webp_excluded"] += 1
            return False
        if kind == "lossless":
            self.stats["lossless_webp_kept"] += 1
            return True
        key = json.dumps(
            [1, self.dataset, self.seed, path], ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")
        keep = int.from_bytes(hashlib.sha256(key).digest(), "big") < self._threshold
        self.stats["lossy_webp_kept" if keep else "lossy_webp_excluded"] += 1
        return keep
