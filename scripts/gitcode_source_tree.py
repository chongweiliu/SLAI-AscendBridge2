"""Enumerate the tracked blobs of a pinned GitCode commit through its tree API."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PAGE_SIZE = 100
RepositoryApi = Callable[[str], tuple[Any, Mapping[str, str]]]


@dataclass(frozen=True)
class TreeEntry:
    name: str
    object_id: str
    mode: str


def _is_object_id(value: Any, length: int) -> bool:
    return isinstance(value, str) and len(value) == length and re.fullmatch(r"[0-9a-f]+", value) is not None


def _binding_checksum(head: str, root: str) -> str:
    return hashlib.sha256(f"gitcode-commit-root\0{head}\0{root}".encode("ascii")).hexdigest()


class SourceTreeCache:
    """Reuse immutable, previously verified Git object metadata.

    Select the current repository HEAD before consulting this cache. The root
    checksum detects damaged bindings, and cached tree entries must reproduce
    their Git object hash on each read. No source blob bytes are stored here.
    """

    def __init__(self, path: Path | None):
        self.path = path
        self._lock = threading.Lock()
        self._connection: sqlite3.Connection | None = None
        self._persistent = False
        self._counters = dict.fromkeys(("root_cache_hits", "tree_cache_hits", "root_fetches", "tree_fetches", "verified_tree_map_hits"), 0)

    def stats(self) -> dict[str, int | bool]:
        """Return cache hits and resolution attempts since construction."""
        with self._lock:
            return {**self._counters, "persistent": self._persistent}

    def _count(self, name: str) -> None:
        with self._lock:
            self._counters[name] += 1

    @staticmethod
    def _open(path: Path | None) -> sqlite3.Connection:
        db = sqlite3.connect(path if path is not None else ":memory:", timeout=30, check_same_thread=False)
        try:
            with db:
                db.execute("CREATE TABLE IF NOT EXISTS source_tree_roots (head TEXT PRIMARY KEY, root TEXT NOT NULL, checksum TEXT NOT NULL)")
                db.execute("CREATE TABLE IF NOT EXISTS source_tree_objects (tree_id TEXT PRIMARY KEY, entries TEXT NOT NULL)")
                db.execute("CREATE TABLE IF NOT EXISTS source_index_receipts (digest TEXT PRIMARY KEY)")
                db.execute("SELECT head, root, checksum FROM source_tree_roots LIMIT 0")
                db.execute("SELECT tree_id, entries FROM source_tree_objects LIMIT 0")
        except sqlite3.Error:
            db.close()
            raise
        return db

    def __enter__(self) -> SourceTreeCache:
        with self._lock:
            if self._connection is not None:
                raise RuntimeError("the GitCode tree cache is already open")
            try:
                if self.path is not None:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                self._connection = self._open(self.path)
                self._persistent = self.path is not None
            except (OSError, sqlite3.Error) as exc:
                if self.path is None:
                    raise
                self._use_memory(exc)
        return self

    def __exit__(self, *_exc: Any) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def _use_memory(self, exc: Exception) -> None:
        warnings.warn(f"Could not use GitCode tree cache {self.path!s}. Using a temporary cache: {exc}", RuntimeWarning, stacklevel=3)
        if self._connection is not None:
            self._connection.close()
        self._connection = self._open(None)
        self._persistent = False

    def _execute(self, sql: str, params: tuple) -> tuple | None:
        with self._lock:
            db = self._connection
            if db is None:
                raise RuntimeError("open SourceTreeCache as a context manager before use")
            try:
                with db:
                    return db.execute(sql, params).fetchone()
            except sqlite3.Error as exc:
                if not self._persistent:
                    raise
                self._use_memory(exc)
                db = self._connection
                assert db is not None
                with db:
                    return db.execute(sql, params).fetchone()

    def _get_root(self, head: str) -> str | None:
        row = self._execute("SELECT root, checksum FROM source_tree_roots WHERE head = ?", (head,))
        if row is None:
            return None
        root, checksum = row
        if _is_object_id(root, len(head)) and checksum == _binding_checksum(head, root):
            self._count("root_cache_hits")
            return root
        self._execute("DELETE FROM source_tree_roots WHERE head = ? AND root = ? AND checksum = ?", (head, root, checksum))
        return None

    def _put_root(self, head: str, root: str) -> None:
        self._execute("INSERT OR REPLACE INTO source_tree_roots VALUES (?, ?, ?)", (head, root, _binding_checksum(head, root)))

    def _get_tree(self, tree_id: str) -> list[TreeEntry] | None:
        row = self._execute("SELECT entries FROM source_tree_objects WHERE tree_id = ?", (tree_id,))
        if row is None:
            return None
        serialized = row[0]
        try:
            records = json.loads(serialized)
            if not isinstance(records, list) or any(not isinstance(record, list) or len(record) != 3 for record in records):
                raise ValueError("invalid cached tree entry")
            entries = _verify_tree(tree_id, [TreeEntry(*record) for record in records])
        except (TypeError, ValueError, RuntimeError):
            self._execute("DELETE FROM source_tree_objects WHERE tree_id = ? AND entries = ?", (tree_id, serialized))
            return None
        self._count("tree_cache_hits")
        return entries

    def _put_tree(self, tree_id: str, entries: list[TreeEntry]) -> None:
        self._execute("INSERT OR REPLACE INTO source_tree_objects VALUES (?, ?)", (tree_id, _serialize_tree(entries)))

    @contextmanager
    def published_index_transaction(self) -> Iterator[sqlite3.Connection]:
        """Install a verified package across all cache tables atomically."""
        with self._lock:
            if self._connection is None or not self._persistent:
                raise ValueError("source index import requires a writable persistent checkpoint")
            with self._connection as db:
                db.execute("BEGIN IMMEDIATE")
                yield db


def write_published_trees(db: sqlite3.Connection, records: Iterable[tuple[str, bytes]]) -> None:
    rows = ((tree_id, _serialize_tree(decode_git_tree(tree_id, body))) for tree_id, body in records)
    db.executemany("INSERT OR REPLACE INTO source_tree_objects VALUES (?, ?)", rows)


def write_published_roots(db: sqlite3.Connection, records: Iterable[tuple[str, str]]) -> None:
    for head, root in records:
        if db.execute("SELECT 1 FROM source_tree_objects WHERE tree_id = ?", (root,)).fetchone() is None:
            raise ValueError(f"source index does not contain root tree {root}")
        prior = db.execute("SELECT root, checksum FROM source_tree_roots WHERE head = ?", (head,)).fetchone()
        if prior is not None and prior[0] != root and _is_object_id(prior[0], len(head)) and prior[1] == _binding_checksum(head, prior[0]):
            raise ValueError(f"source index conflicts with the verified root for {head}")
        db.execute("INSERT OR REPLACE INTO source_tree_roots VALUES (?, ?, ?)", (head, root, _binding_checksum(head, root)))


def _serialize_tree(entries: list[TreeEntry]) -> str:
    return json.dumps([(entry.name, entry.object_id, entry.mode) for entry in entries], ensure_ascii=False, separators=(",", ":"))


def decode_git_tree(tree_id: str, body: bytes) -> list[TreeEntry]:
    """Decode a canonical Git tree body and verify its content address."""
    if not (_is_object_id(tree_id, 40) or _is_object_id(tree_id, 64)):
        raise ValueError("invalid Git tree object ID")
    width = len(tree_id) // 2
    entries = []
    cursor = 0
    while cursor < len(body):
        separator = body.find(b" ", cursor)
        end = body.find(b"\0", cursor)
        if separator < cursor or separator >= end or end + 1 + width > len(body):
            raise ValueError(f"malformed Git tree {tree_id}")
        try:
            mode = body[cursor:separator].decode("ascii")
            name = body[separator + 1 : end].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"unsupported path bytes in Git tree {tree_id}") from exc
        cursor = end + 1 + width
        entries.append(TreeEntry(name, body[end + 1 : cursor].hex(), mode))
    verified = _verify_tree(tree_id, entries)
    if verified != entries:
        raise ValueError(f"Git tree {tree_id} has noncanonical entry order")
    return verified


def _root_tree(api: RepositoryApi, head: str) -> str:
    # The same-revision Compare API includes the commit's root tree SHA.
    # GitCode's individual commit endpoint omits this field.
    payload, _ = api(f"compare/{head}...{head}?straight=true")
    if not isinstance(payload, dict) or payload.get("truncated") is not False or payload.get("files") != [] or payload.get("commits", []) != []:
        raise RuntimeError("GitCode did not return a complete same-commit comparison")

    tree_ids = []
    for key in ("base_commit", "merge_base_commit"):
        commit = payload.get(key)
        if not isinstance(commit, dict) or commit.get("sha") != head:
            raise RuntimeError("GitCode comparison was not bound to the pinned commit")
        content = commit.get("commit")
        tree = content.get("tree") if isinstance(content, dict) else None
        tree_id = tree.get("sha") if isinstance(tree, dict) else None
        if not _is_object_id(tree_id, len(head)):
            raise RuntimeError("GitCode comparison did not identify the pinned commit's root tree")
        tree_ids.append(tree_id)
    if tree_ids[0] != tree_ids[1]:
        raise RuntimeError("GitCode returned conflicting root trees for the pinned commit")
    return tree_ids[0]


def _safe_name(name: Any) -> bool:
    return isinstance(name, str) and name not in {"", ".", ".."} and "/" not in name and "\\" not in name and all(ord(char) >= 32 and char != "\x7f" for char in name)


def _tree_entry(row: Any, oid_length: int) -> TreeEntry:
    if not isinstance(row, dict):
        raise RuntimeError("GitCode tree returned an invalid entry")
    name = row.get("name")
    if not _safe_name(name) or row.get("path") != name:
        raise RuntimeError("GitCode tree returned an unsafe or non-child path")

    kind = row.get("type")
    mode = row.get("mode")
    if not isinstance(kind, str) or not isinstance(mode, str):
        raise RuntimeError(f"GitCode tree returned an invalid entry type/mode for {name}")
    if kind == "tree" and mode in {"040000", "40000"}:
        mode = "40000"
    elif kind == "blob" and mode in {"100644", "100755", "120000"}:
        pass
    elif kind in {"commit", "submodule"} and mode == "160000":
        pass
    else:
        raise RuntimeError(f"GitCode tree returned an unsupported entry type/mode for {name}")

    object_id = row.get("sha")
    if not _is_object_id(object_id, oid_length):
        raise RuntimeError(f"GitCode tree did not identify the object for {name}")
    return TreeEntry(name, object_id, mode)


def _load_tree(api: RepositoryApi, tree_id: str) -> list[TreeEntry]:
    entries: list[TreeEntry] = []
    names: set[str] = set()
    page = 1
    expected_total = None
    expected_pages = None
    while True:
        payload, response_headers = api(f"git/trees/{tree_id}?page={page}&per_page={PAGE_SIZE}")
        if not isinstance(payload, dict) or payload.get("sha", tree_id) != tree_id or payload.get("truncated", False) is not False or not isinstance(payload.get("tree"), list):
            raise RuntimeError(f"GitCode returned an invalid or truncated tree page for {tree_id}")
        headers = {key.lower(): value for key, value in response_headers.items()}
        raw_total = headers.get("total_count", "")
        raw_pages = headers.get("total_page", "")
        if not re.fullmatch(r"[0-9]+", raw_total) or not re.fullmatch(r"[0-9]+", raw_pages):
            raise RuntimeError(f"GitCode did not report page totals for tree {tree_id}")
        total = int(raw_total)
        reported_pages = int(raw_pages)
        pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
        if reported_pages != pages and not (total == 0 and reported_pages == 0):
            raise RuntimeError(f"GitCode reported incomplete pagination for tree {tree_id}")
        if expected_total is None:
            expected_total, expected_pages = total, reported_pages
        elif (total, reported_pages) != (expected_total, expected_pages):
            raise RuntimeError(f"GitCode page totals changed for tree {tree_id}")

        rows = payload["tree"]
        if len(rows) != min(PAGE_SIZE, total - (page - 1) * PAGE_SIZE):
            raise RuntimeError(f"GitCode returned an incomplete page {page} for tree {tree_id}")
        for row in rows:
            entry = _tree_entry(row, len(tree_id))
            if entry.name in names:
                raise RuntimeError(f"GitCode returned duplicate tree entry {entry.name}")
            names.add(entry.name)
            entries.append(entry)
        if page == pages:
            break
        page += 1

    return _verify_tree(tree_id, entries)


def _verify_tree(tree_id: str, entries: list[TreeEntry]) -> list[TreeEntry]:
    if not isinstance(entries, list) or any(
        not isinstance(entry, TreeEntry) or not _safe_name(entry.name) or not _is_object_id(entry.object_id, len(tree_id)) or not isinstance(entry.mode, str) or entry.mode not in {"40000", "100644", "100755", "120000", "160000"} for entry in entries
    ):
        raise RuntimeError(f"GitCode tree {tree_id} contains invalid object metadata")
    if len({entry.name for entry in entries}) != len(entries):
        raise RuntimeError(f"GitCode tree {tree_id} contains duplicate names")
    # Git sorts directory names as though they had a trailing slash.
    try:
        ordered = sorted(entries, key=lambda entry: entry.name.encode("utf-8") + (b"/" if entry.mode == "40000" else b""))
        body = b"".join(f"{entry.mode} {entry.name}\0".encode("utf-8") + bytes.fromhex(entry.object_id) for entry in ordered)
    except UnicodeEncodeError as exc:
        raise RuntimeError(f"GitCode could not represent paths losslessly for tree {tree_id}") from exc
    algorithm = "sha1" if len(tree_id) == 40 else "sha256"
    if hashlib.new(algorithm, f"tree {len(body)}\0".encode("ascii") + body).hexdigest() != tree_id:
        raise RuntimeError(f"GitCode tree entries did not reproduce tree hash {tree_id}")
    return ordered


def list_source_blobs(
    api: RepositoryApi,
    head: str,
    *,
    submodules: list[tuple[str, str]] | None = None,
    verified_trees: dict[str, list[TreeEntry]] | None = None,
    cache: SourceTreeCache | None = None,
) -> list[tuple[str, str]]:
    """List (path, blob SHA) for a pinned commit's tracked files.

    The repository-scoped API callback returns (JSON body, response headers).
    Symlinks remain blobs. Gitlinks are verified in the tree and can be reported
    separately in submodules without traversing their external repositories.
    """
    if not (_is_object_id(head, 40) or _is_object_id(head, 64)):
        raise ValueError("the GitCode commit must be pinned to a full object ID")
    cached_root = cache._get_root(head) if cache is not None else None
    root = cached_root
    if root is None:
        if cache is not None:
            cache._count("root_fetches")
        root = _root_tree(api, head)
    pending = [("", root)]
    trees: dict[str, list[TreeEntry]] = {}
    blobs = []
    gitlinks = []
    while pending:
        prefix, tree_id = pending.pop()
        if tree_id not in trees:
            entries = verified_trees.get(tree_id) if verified_trees is not None else None
            if entries is not None:
                try:
                    entries = _verify_tree(tree_id, entries)
                except RuntimeError:
                    entries = None
                else:
                    if cache is not None:
                        cache._count("verified_tree_map_hits")
            if entries is None and cache is not None:
                entries = cache._get_tree(tree_id)
            if entries is None:
                if cache is not None:
                    cache._count("tree_fetches")
                entries = _load_tree(api, tree_id)
                if cache is not None:
                    cache._put_tree(tree_id, entries)
            trees[tree_id] = entries
            if verified_trees is not None:
                verified_trees[tree_id] = list(entries)
        for entry in trees[tree_id]:
            path = f"{prefix}{entry.name}"
            if entry.mode == "40000":
                pending.append((f"{path}/", entry.object_id))
            elif entry.mode == "160000":
                gitlinks.append((path, entry.object_id))
            else:
                blobs.append((path, entry.object_id))
    if cache is not None and cached_root is None:
        cache._put_root(head, root)
    if submodules is not None:
        submodules.extend(sorted(gitlinks))
    return sorted(blobs)
