"""Search verified Git blobs and cache bounded evidence and negative filters."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import sqlite3
import unicodedata
from codecs import BOM_UTF8, BOM_UTF16_BE, BOM_UTF16_LE, BOM_UTF32_BE, BOM_UTF32_LE
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from heapq import merge
from itertools import islice
from pathlib import Path
from threading import Event, Lock
from typing import Any
from zlib import crc32

_ALGORITHM_VERSION = 1
SOURCE_MATCHER_VERSION = f"v{_ALGORITHM_VERSION}-unicode-{unicodedata.unidata_version}"
_MAX_SNIPPETS = 5
_SNIPPET_WIDTH = 240
_CODECS = ("utf-8", "utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be")
_SHA = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_LEGACY_FILTER_VERSION = 1
_NGRAM_SIZE = 4
_LEGACY_FILTER_SIZES = frozenset({256, 512, 1024, 2048})
PUBLISHED_FILTER_VERSION = 2
MAX_PUBLISHED_FILTER_BYTES = 4 * 1024 * 1024
PUBLISHED_SHORT_ALIASES = tuple("abs add avg bmm cos div exp iou log matmul max min mm mul nms pow relu sin sub sum topk".split())
_PUBLISHED_FILTER_SIZES = ((1024, 128), (4096, 256), (16_384, 512), (65_536, 1024), (MAX_PUBLISHED_FILTER_BYTES, 4096))
PUBLISHED_BITMAP_LENGTHS = frozenset({0, *(size for _, size in _PUBLISHED_FILTER_SIZES)})
_TEXT, _BINARY, _LFS = 1, 2, 4
_SHORT_ALIAS_BITS = {alias: 1 << index for index, alias in enumerate(PUBLISHED_SHORT_ALIASES)}
_ALL_SHORT_BITS = (1 << len(PUBLISHED_SHORT_ALIASES)) - 1
_UPSERT_PUBLISHED_FILTER = "INSERT OR REPLACE INTO blob_scan_published_filters VALUES (?, ?, ?, ?, ?, ?)"


def _gram_hashes(value: bytes) -> Iterator[int]:
    for offset in range(len(value) - _NGRAM_SIZE + 1):
        yield crc32(value[offset : offset + _NGRAM_SIZE])


def _encoded_byte_terms(query: str) -> set[bytes]:
    return {query.encode(codec).lower() for codec in _CODECS}


@dataclass(frozen=True)
class _BlobFilter:
    mode: str
    bitmap: bytes
    lfs_pointer: bool

    def digest(self, sha: str, version: str) -> bytes:
        fields = f"{version}:{sha}:{self.mode}:{int(self.lfs_pointer)}"
        return hashlib.sha256(fields.encode("ascii") + b"\0" + self.bitmap).digest()

    def _excludes_pattern(self, pattern: bytes) -> bool:
        mask = len(self.bitmap) * 8 - 1
        for value in _gram_hashes(pattern):
            for index in (value & mask, (value >> 16) & mask):
                if not self.bitmap[index // 8] & (1 << (index % 8)):
                    return True
        return False

    def excludes(self, query: str) -> bool:
        # Each representation accepted by the exact matcher must be ruled out.
        # Empty gram iterators (short patterns) cannot provide negative evidence.
        try:
            terms = (query.casefold().encode("utf-8"),) if self.mode == "text" else _encoded_byte_terms(query)
        except UnicodeError:
            return False
        return all(self._excludes_pattern(term) for term in terms)


_TEXT_SHORT_TERMS = tuple((alias.encode("ascii"),) for alias in PUBLISHED_SHORT_ALIASES)
_BINARY_SHORT_TERMS = tuple(_encoded_byte_terms(alias) for alias in PUBLISHED_SHORT_ALIASES)


@dataclass(frozen=True)
class _PublishedFilter:
    flags: int
    bitmap: bytes
    short_mask: int

    @property
    def lfs_pointer(self) -> bool:
        return bool(self.flags & _LFS)

    def digest(self, sha: str, version: str) -> bytes:
        fields = f"{version}:{sha}:{self.flags}:{self.short_mask}"
        return hashlib.sha256(fields.encode("ascii") + b"\0" + self.bitmap).digest()

    def _excludes_pattern(self, pattern: bytes) -> bool:
        mask = len(self.bitmap) * 8 - 1
        for value in _gram_hashes(pattern):
            index = value & mask
            if not self.bitmap[index // 8] & (1 << (index % 8)):
                return True
        return False

    def excludes(self, query: str) -> bool:
        text = bool(self.flags & _TEXT)
        folded = query.casefold() if text else query.lower()
        short_bit = _SHORT_ALIAS_BITS.get(folded, 0)
        if short_bit and (text or query.isascii()):
            return not self.short_mask & short_bit
        if not self.bitmap:
            return False
        try:
            terms = (folded.encode("utf-8"),) if text else _encoded_byte_terms(query)
        except UnicodeError:
            return False
        return all(self._excludes_pattern(term) for term in terms)


def _published_bitmap(value: bytes) -> bytes:
    size = next((size for limit, size in _PUBLISHED_FILTER_SIZES if len(value) <= limit), None)
    if size is None:
        return b""
    bitmap = bytearray(size)
    mask = size * 8 - 1
    saturation = (size * 8 * 985 + 999) // 1000
    filled = 0
    for gram in _gram_hashes(value):
        slot, offset = divmod(gram & mask, 8)
        bit = 1 << offset
        if not bitmap[slot] & bit:
            bitmap[slot] |= bit
            filled += 1
            if filled >= saturation:
                # A partial bitmap cannot provide negative evidence.
                return b""
    return bytes(bitmap)


def _build_published_filter(raw: bytes, source: str | None, pointer: bool) -> _PublishedFilter:
    # Scan exactly the same byte domain as the authoritative matcher.
    if source is None:
        mode, value, patterns = _BINARY, raw.lower(), _BINARY_SHORT_TERMS
    else:
        mode, value, patterns = _TEXT, source.casefold().encode("utf-8"), _TEXT_SHORT_TERMS
    short_mask = sum(1 << index for index, terms in enumerate(patterns) if any(term in value for term in terms))
    bitmap = _published_bitmap(value) if len(raw) <= MAX_PUBLISHED_FILTER_BYTES else b""
    return _PublishedFilter(mode | (_LFS if pointer else 0), bitmap, short_mask)


def build_published_filter(raw: bytes) -> tuple[int, bytes, int]:
    """Return mode/LFS flags, bitmap and short alias bits for a verified blob."""
    filter_ = _build_published_filter(raw, _text(raw), _is_lfs_pointer(raw))
    return filter_.flags, filter_.bitmap, filter_.short_mask


def _valid_published_filter(flags: object, bitmap: object, short_mask: object) -> bool:
    return type(flags) is int and flags in (_TEXT, _BINARY, _TEXT | _LFS, _BINARY | _LFS) and isinstance(bitmap, bytes) and len(bitmap) in PUBLISHED_BITMAP_LENGTHS and type(short_mask) is int and 0 <= short_mask <= _ALL_SHORT_BITS


def _json_blob_contents(payload: Any, sha: str) -> bytes:
    if not isinstance(payload, dict) or payload.get("encoding") != "base64" or payload.get("truncated"):
        raise ValueError(f"GitCode blob {sha} has missing or truncated Base64 metadata")
    size, content, reported_sha = payload.get("size"), payload.get("content"), payload.get("sha")
    if type(size) is not int or size < 0 or not isinstance(content, str) or not isinstance(reported_sha, str) or reported_sha.lower() != sha:
        raise ValueError(f"GitCode blob {sha} has invalid size, content, or identity metadata")
    try:
        raw = base64.b64decode("".join(content.split()), validate=True)
    except ValueError as exc:
        raise ValueError(f"GitCode blob {sha} has invalid Base64 content") from exc
    if len(raw) != size:
        raise ValueError(f"GitCode blob {sha} content disagrees with its size")
    return raw


def _verified_blob(payload: Any, sha: str) -> bytes:
    raw = payload if isinstance(payload, bytes) else _json_blob_contents(payload, sha)
    digest = hashlib.new("sha1" if len(sha) == 40 else "sha256", usedforsecurity=False)
    digest.update(f"blob {len(raw)}\0".encode("ascii"))
    digest.update(raw)
    if digest.hexdigest() != sha:
        raise ValueError(f"GitCode blob {sha} content disagrees with its Git object hash")
    return raw


def _text(raw: bytes) -> str | None:
    for marks, encoding in (
        ((BOM_UTF32_LE, BOM_UTF32_BE), "utf-32"),
        ((BOM_UTF16_LE, BOM_UTF16_BE), "utf-16"),
        ((BOM_UTF8,), "utf-8-sig"),
    ):
        if raw.startswith(marks):
            try:
                return raw.decode(encoding)
            except UnicodeError:
                return None

    if b"\0" in raw:
        # Common BOM-less source has ASCII syntax with regularly spaced zero bytes.
        sample = raw[:4096]
        for width, high_bytes, encoding in (
            (4, (2, 3), "utf-32-le"),
            (4, (0, 1), "utf-32-be"),
            (2, (1,), "utf-16-le"),
            (2, (0,), "utf-16-be"),
        ):
            if len(sample) < width or len(raw) % width:
                continue
            lanes = [sample[index::width] for index in range(width)]
            zero_ratios = [lane.count(0) / len(lane) for lane in lanes]
            high_ratio = min(zero_ratios[index] for index in high_bytes)
            low_ratio = min(zero_ratios[index] for index in range(width) if index not in high_bytes)
            if high_ratio >= 0.6 and high_ratio - low_ratio >= 0.4:
                try:
                    decoded = raw.decode(encoding)
                except UnicodeError:
                    continue
                if "\0" not in decoded:
                    return decoded
        return None
    try:
        return raw.decode("utf-8")
    except UnicodeError:
        return None


def _positions(content: str | bytes, query: str | bytes) -> Iterator[int]:
    offset = content.find(query)
    while offset != -1:
        yield offset
        offset = content.find(query, offset + len(query))


def _original_offset(source: str, folded_offset: int) -> int:
    end = 0
    for index, character in enumerate(source):
        end += len(character.casefold())
        if folded_offset < end:
            return index
    return len(source)


def _text_evidence(source: str, queries: list[str]) -> dict[str, dict[str, Any]]:
    folded = source.casefold()
    same_length = len(source) == len(folded)
    result = {}
    for query in queries:
        term = query.casefold()
        snippets = []
        for offset in islice(_positions(folded, term), _MAX_SNIPPETS):
            original = offset if same_length else _original_offset(source, offset)
            start = max(source.rfind("\n", 0, original) + 1, original - 40)
            line_end = source.find("\n", original)
            end = min(start + _SNIPPET_WIDTH, line_end) if line_end >= 0 and "\n" not in query else start + _SNIPPET_WIDTH
            snippets.append({"line": folded.count("\n", 0, offset) + 1, "content": source[start:end].rstrip("\r")})
        result[query] = {"count": folded.count(term), "snippets": snippets}
    return result


def _byte_ranges(content: bytes, term: bytes) -> Iterator[tuple[int, int]]:
    for offset in _positions(content, term):
        yield offset, offset + len(term)


def _binary_evidence(raw: bytes, queries: list[str]) -> dict[str, dict[str, Any]]:
    # Find literal representations even when the full object is not decodable.
    folded = raw.lower()
    result = {}
    for query in queries:
        terms = _encoded_byte_terms(query)
        snippets, count, end = [], 0, 0
        for offset, limit in merge(*(_byte_ranges(folded, term) for term in terms)):
            if offset >= end:
                count += 1
                if len(snippets) < _MAX_SNIPPETS:
                    preview = repr(raw[offset : offset + _SNIPPET_WIDTH])[:_SNIPPET_WIDTH]
                    snippets.append({"line": None, "byte_offset": offset, "content": preview})
            end = max(end, limit)
        result[query] = {"count": count, "snippets": snippets}
    return result


def _is_lfs_pointer(raw: bytes) -> bool:
    return len(raw) <= 8192 and raw.splitlines()[:1] == [b"version https://git-lfs.github.com/spec/v1"] and re.search(rb"(?m)^oid sha256:[a-f0-9]{64}\r?$", raw) is not None and re.search(rb"(?m)^size [0-9]+\r?$", raw) is not None


class BlobScanner:
    """Share a scanner across workers, then close it after all workers finish.

    A disk cache stores results per Git object, stripped query and matcher
    version, including the Unicode data version used for case folding. A
    versioned object filter can rule out new aliases without a fetch.
    Raw objects live only during a scan. Matches are Unicode-folded
    literals in supported text encodings, or ASCII-folded byte patterns in
    UTF-8/16/32 in other objects. A Git LFS pointer is scanned as tracked text.
    """

    def __init__(self, path: Path | None, queries: list[str]):
        self._queries = list(dict.fromkeys(query.strip() for query in queries if query.strip()))
        if not self._queries:
            raise ValueError("at least one nonempty blob search query is required")
        self._query_set = set(self._queries)
        self._matcher_version = SOURCE_MATCHER_VERSION
        self._legacy_filter_version = f"v{_LEGACY_FILTER_VERSION}:{self._matcher_version}"
        self._published_filter_version = f"v{PUBLISHED_FILTER_VERSION}:{self._matcher_version}"
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path if path is not None else ":memory:", timeout=30, check_same_thread=False)
        try:
            if path is not None:
                self._db.execute("PRAGMA journal_mode=WAL")
                self._db.execute("PRAGMA synchronous=NORMAL")
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS blob_scan_evidence (
                    sha TEXT NOT NULL,
                    version TEXT NOT NULL,
                    query TEXT NOT NULL,
                    match_count INTEGER NOT NULL,
                    snippets TEXT NOT NULL,
                    lfs_pointer INTEGER NOT NULL,
                    PRIMARY KEY (sha, version, query)
                ) WITHOUT ROWID"""
            )
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS blob_scan_filters (
                    sha TEXT NOT NULL,
                    version TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    bitmap BLOB NOT NULL,
                    lfs_pointer INTEGER NOT NULL,
                    digest BLOB NOT NULL,
                    PRIMARY KEY (sha, version)
                ) WITHOUT ROWID"""
            )
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS blob_scan_published_filters (
                    sha TEXT NOT NULL,
                    version TEXT NOT NULL,
                    flags INTEGER NOT NULL,
                    bitmap BLOB NOT NULL,
                    short_mask INTEGER NOT NULL,
                    digest BLOB NOT NULL,
                    PRIMARY KEY (sha, version)
                ) WITHOUT ROWID"""
            )
        except BaseException:
            self._db.close()
            raise
        self._lock = Lock()
        self._inflight: dict[str, Event] = {}
        self._stats = {"blob_fetches": 0, "blob_cache_hits": 0, "blob_filter_negatives": 0, "lfs_pointer_scans": 0}

    def __enter__(self) -> BlobScanner:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def stats(self) -> dict[str, int]:
        """Return fetch attempts, cached scans, filtered aliases and LFS scan calls."""
        with self._lock:
            return self._stats.copy()

    def _published_row(self, sha: str, filter_: _PublishedFilter) -> tuple[str, str, int, bytes, int, bytes]:
        return (sha, self._published_filter_version, filter_.flags, filter_.bitmap, filter_.short_mask, filter_.digest(sha, self._published_filter_version))

    def install_published_filters(self, records: Iterable[tuple[str, int, bytes, int]], *, connection: sqlite3.Connection | None = None) -> int:
        """Install shape-checked records from an already verified source pack.

        An explicit connection must use the scanner's schema and matcher scope.
        The caller owns that connection and its transaction.
        """

        def rows() -> Iterator[tuple[str, str, int, bytes, int, bytes]]:
            for sha, flags, bitmap, short_mask in records:
                if not isinstance(sha, str) or not _SHA.fullmatch(sha.lower()):
                    raise ValueError("expected a full SHA-1 or SHA-256 blob ID for published filter")
                if not _valid_published_filter(flags, bitmap, short_mask):
                    raise ValueError("invalid published blob filter flags, bitmap or short mask")
                yield self._published_row(sha.lower(), _PublishedFilter(flags, bitmap, short_mask))

        with self._lock:
            if connection is not None:
                return connection.executemany(_UPSERT_PUBLISHED_FILTER, rows()).rowcount
            with self._db:
                return self._db.executemany(_UPSERT_PUBLISHED_FILTER, rows()).rowcount

    def _cached(self, sha: str) -> tuple[dict[str, dict[str, Any]], bool]:
        rows = self._db.execute(
            "SELECT query, match_count, snippets, lfs_pointer FROM blob_scan_evidence WHERE sha=? AND version=?",
            (sha, self._matcher_version),
        )
        evidence = {}
        lfs_pointer = False
        for query, count, snippets, pointer in rows:
            if query in self._query_set:
                evidence[query] = {"count": count, "snippets": json.loads(snippets)}
                lfs_pointer = bool(pointer)
        return evidence, lfs_pointer

    def _cached_legacy_filter(self, sha: str) -> _BlobFilter | None:
        row = self._db.execute(
            "SELECT mode, bitmap, lfs_pointer, digest FROM blob_scan_filters WHERE sha=? AND version=?",
            (sha, self._legacy_filter_version),
        ).fetchone()
        if row is None:
            return None
        mode, bitmap, pointer, digest = row
        if mode not in ("text", "binary") or not isinstance(bitmap, bytes) or len(bitmap) not in _LEGACY_FILTER_SIZES or pointer not in (0, 1):
            return None
        filter_ = _BlobFilter(mode, bitmap, bool(pointer))
        return filter_ if filter_.digest(sha, self._legacy_filter_version) == digest else None

    def _cached_published_filter(self, sha: str) -> _PublishedFilter | None:
        row = self._db.execute(
            "SELECT flags, bitmap, short_mask, digest FROM blob_scan_published_filters WHERE sha=? AND version=?",
            (sha, self._published_filter_version),
        ).fetchone()
        if row is None:
            return None
        flags, bitmap, short_mask, digest = row
        if not _valid_published_filter(flags, bitmap, short_mask):
            return None
        filter_ = _PublishedFilter(flags, bitmap, short_mask)
        return filter_ if filter_.digest(sha, self._published_filter_version) == digest else None

    def scan(self, api: Callable[[str], Any], sha: str) -> dict[str, dict[str, Any]]:
        """Scan a GitBlob JSON response, or exact raw bytes from a pinned read."""
        if not isinstance(sha, str) or not _SHA.fullmatch(sha.lower()):
            raise ValueError("expected a full SHA-1 or SHA-256 blob ID")
        sha = sha.lower()
        while True:
            with self._lock:
                waiting = self._inflight.get(sha)
                if waiting is None:
                    evidence, pointer = self._cached(sha)
                    missing = [query for query in self._queries if query not in evidence]
                    published = self._cached_published_filter(sha) if missing else None
                    legacy = self._cached_legacy_filter(sha) if missing and (published is None or not published.bitmap) else None
                    filters = [filter_ for filter_ in (published, legacy) if filter_ is not None]
                    if filters:
                        pointer = filters[0].lfs_pointer
                        for query in missing:
                            if any(filter_.excludes(query) for filter_ in filters):
                                evidence[query] = {"count": 0, "snippets": []}
                                self._stats["blob_filter_negatives"] += 1
                        missing = [query for query in missing if query not in evidence]
                    if not missing:
                        self._stats["blob_cache_hits"] += 1
                        self._stats["lfs_pointer_scans"] += pointer
                        return evidence
                    self._inflight[sha] = Event()
                    self._stats["blob_fetches"] += 1
                    break
            waiting.wait()

        try:
            raw = _verified_blob(api(f"git/blobs/{sha}"), sha)
            source = _text(raw)
            scanned = _binary_evidence(raw, missing) if source is None else _text_evidence(source, missing)
            pointer = _is_lfs_pointer(raw)
            filter_ = _build_published_filter(raw, source, pointer) if published is None and len(raw) <= MAX_PUBLISHED_FILTER_BYTES else None
            with self._lock, self._db:
                self._db.executemany(
                    "INSERT OR IGNORE INTO blob_scan_evidence VALUES (?, ?, ?, ?, ?, ?)",
                    ((sha, self._matcher_version, query, item["count"], json.dumps(item["snippets"]), pointer) for query, item in scanned.items()),
                )
                if filter_ is not None:
                    self._db.execute(_UPSERT_PUBLISHED_FILTER, self._published_row(sha, filter_))
                self._stats["lfs_pointer_scans"] += pointer
            return evidence | scanned
        finally:
            with self._lock:
                self._inflight.pop(sha).set()
