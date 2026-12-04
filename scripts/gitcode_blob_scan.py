"""Search verified Git blobs and cache only literal matches and bounded excerpts."""

from __future__ import annotations

import base64
import hashlib
import json
import re
import sqlite3
from codecs import BOM_UTF8, BOM_UTF16_BE, BOM_UTF16_LE, BOM_UTF32_BE, BOM_UTF32_LE
from collections.abc import Callable, Iterator
from heapq import merge
from itertools import islice
from pathlib import Path
from threading import Event, Lock
from typing import Any

_ALGORITHM_VERSION = 1
_MAX_SNIPPETS = 5
_SNIPPET_WIDTH = 240
_CODECS = ("utf-8", "utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be")
_SHA = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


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
        terms = {query.encode(codec).lower() for codec in _CODECS}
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

    A disk cache stores results per Git object, stripped query and algorithm
    version. Raw objects live only during a scan. Matches are Unicode-folded
    literals in supported text encodings, or ASCII-folded byte patterns in
    UTF-8/16/32 in other objects. A Git LFS pointer is scanned as tracked text.
    """

    def __init__(self, path: Path | None, queries: list[str]):
        self._queries = list(dict.fromkeys(query.strip() for query in queries if query.strip()))
        if not self._queries:
            raise ValueError("at least one nonempty blob search query is required")
        self._query_set = set(self._queries)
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
                    version INTEGER NOT NULL,
                    query TEXT NOT NULL,
                    match_count INTEGER NOT NULL,
                    snippets TEXT NOT NULL,
                    lfs_pointer INTEGER NOT NULL,
                    PRIMARY KEY (sha, version, query)
                ) WITHOUT ROWID"""
            )
        except BaseException:
            self._db.close()
            raise
        self._lock = Lock()
        self._inflight: dict[str, Event] = {}
        self._stats = {"blob_fetches": 0, "blob_cache_hits": 0, "lfs_pointer_scans": 0}

    def __enter__(self) -> BlobScanner:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def stats(self) -> dict[str, int]:
        """Return fetch attempts, fully cached scans and LFS pointer scan calls."""
        with self._lock:
            return self._stats.copy()

    def _cached(self, sha: str) -> tuple[dict[str, dict[str, Any]], bool]:
        rows = self._db.execute(
            "SELECT query, match_count, snippets, lfs_pointer FROM blob_scan_evidence WHERE sha=? AND version=?",
            (sha, _ALGORITHM_VERSION),
        )
        evidence = {}
        lfs_pointer = False
        for query, count, snippets, pointer in rows:
            if query in self._query_set:
                evidence[query] = {"count": count, "snippets": json.loads(snippets)}
                lfs_pointer = bool(pointer)
        return evidence, lfs_pointer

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
            with self._lock, self._db:
                self._db.executemany(
                    "INSERT OR IGNORE INTO blob_scan_evidence VALUES (?, ?, ?, ?, ?, ?)",
                    ((sha, _ALGORITHM_VERSION, query, item["count"], json.dumps(item["snippets"]), pointer) for query, item in scanned.items()),
                )
                self._stats["lfs_pointer_scans"] += pointer
            return evidence | scanned
        finally:
            with self._lock:
                self._inflight.pop(sha).set()
