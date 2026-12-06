#!/usr/bin/env python3
"""Publish compact source evidence from pinned, already-local Git snapshots."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sqlite3
import subprocess
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

try:
    from scripts.gitcode_blob_scan import MAX_PUBLISHED_FILTER_BYTES, SOURCE_MATCHER_VERSION, build_published_filter
    from scripts.gitcode_index_pack import BlobRecord, TreeRecord, write_index_package
except ModuleNotFoundError:
    from gitcode_blob_scan import MAX_PUBLISHED_FILTER_BYTES, SOURCE_MATCHER_VERSION, build_published_filter
    from gitcode_index_pack import BlobRecord, TreeRecord, write_index_package

_OBJECT_ID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_REPOSITORY = re.compile(r"https://gitcode\.com/(Ascend|cann)/([\w.-]+?)(?:\.git)?", re.IGNORECASE)
_NAMESPACES = {"ascend": "Ascend", "cann": "cann"}
_TREE_KINDS = {b"40000": "tree", b"100644": "blob", b"100755": "blob", b"120000": "blob", b"160000": "gitlink"}
_CHUNK_BYTES = 256 * 1024
_MAX_METADATA_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class Snapshot:
    url: str
    head: str
    directory: Path


def _canonical_repository(url: str) -> str:
    match = _REPOSITORY.fullmatch(url.rstrip("/"))
    if match is None or match[2] in {".", ".."}:
        raise ValueError("expected a public Ascend or cann GitCode repository URL")
    return f"https://gitcode.com/{_NAMESPACES[match[1].casefold()]}/{match[2]}"


def _git_environment() -> dict[str, str]:
    env = os.environ.copy()
    for name in ("GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE", "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_INDEX_FILE"):
        env.pop(name, None)
    # The transport whitelist also keeps a partial clone offline on versions
    # of Git that do not recognize GIT_NO_LAZY_FETCH.
    env.update(GIT_ALLOW_PROTOCOL="", GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0")
    return env


class _GitObjects:
    def __init__(self, snapshot: Snapshot):
        self.snapshot = snapshot
        self.command = ["git", "--no-replace-objects", "-C", str(snapshot.directory)]
        self.env = _git_environment()
        self.process: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> _GitObjects:
        result = subprocess.run(
            [*self.command, "config", "--local", "--get-all", "remote.origin.url"],
            env=self.env,
            capture_output=True,
            check=False,
        )
        if result.returncode not in (0, 1):
            raise ValueError(f"could not read local Git configuration for {self.snapshot.url}: {self.snapshot.directory}")
        if result.returncode == 0 and not self._matching_origin(result.stdout):
            raise ValueError(f"local snapshot origin does not match {self.snapshot.url}: {self.snapshot.directory}")
        self.process = subprocess.Popen([*self.command, "cat-file", "--batch"], env=self.env, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        return self

    def _matching_origin(self, output: bytes) -> bool:
        try:
            urls = output.decode().splitlines()
            return len(urls) == 1 and _canonical_repository(urls[0]).casefold() == self.snapshot.url.casefold()
        except ValueError:
            return False

    def __exit__(self, exc_type, *_exc) -> None:
        assert self.process is not None
        assert self.process.stdin is not None and self.process.stdout is not None
        if exc_type is not None and self.process.poll() is None:
            self.process.terminate()
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        self.process.stdout.close()
        if self.process.wait() != 0 and exc_type is None:
            raise RuntimeError(f"git cat-file failed for {self.snapshot.url}")

    def read(self, sha: str, kind: str, *, keep_limit: int = _MAX_METADATA_BYTES) -> bytes | None:
        """Verify an object's raw Git hash, retaining bytes only up to the limit."""
        assert self.process is not None
        stdin, stdout = self.process.stdin, self.process.stdout
        assert stdin is not None and stdout is not None
        stdin.write(sha.encode("ascii") + b"\n")
        stdin.flush()
        header = stdout.readline(256).rstrip(b"\n").split()
        base = f"{kind} {sha} in {self.snapshot.url}"
        if len(header) != 3 or header[0] != sha.encode("ascii") or header[1] != kind.encode("ascii") or not header[2].isdigit():
            raise RuntimeError(f"missing or unexpected Git object for {base}")
        size = int(header[2])
        digest = hashlib.new("sha1" if len(sha) == 40 else "sha256", usedforsecurity=False)
        digest.update(f"{kind} {size}\0".encode("ascii"))
        if size <= keep_limit:
            body = stdout.read(size)
            if len(body) != size:
                raise RuntimeError(f"truncated Git object for {base}")
            digest.update(body)
        else:
            body = None
            remaining = size
            while remaining:
                chunk = stdout.read(min(remaining, _CHUNK_BYTES))
                if not chunk:
                    raise RuntimeError(f"truncated Git object for {base}")
                digest.update(chunk)
                remaining -= len(chunk)
        if stdout.read(1) != b"\n" or digest.hexdigest() != sha:
            raise RuntimeError(f"Git object hash or framing mismatch for {base}")
        return body


def _root_tree(objects: _GitObjects, head: str) -> str:
    body = objects.read(head, "commit")
    if body is None:
        raise ValueError(f"commit {head} exceeds the supported metadata size")
    line, _, _ = body.partition(b"\n")
    if not line.startswith(b"tree "):
        raise ValueError(f"commit {head} does not identify its root tree")
    root = line[5:].decode("ascii")
    if len(root) != len(head) or _OBJECT_ID.fullmatch(root) is None:
        raise ValueError(f"commit {head} has an invalid root tree")
    return root


def _tree_links(body: bytes, tree: str) -> Iterator[tuple[str, str]]:
    cursor = 0
    object_bytes = len(tree) // 2
    previous = b""
    names = set()
    while cursor < len(body):
        separator = body.find(b" ", cursor)
        terminator = body.find(b"\0", separator + 1)
        end = terminator + 1 + object_bytes
        if separator <= cursor or terminator <= separator or end > len(body):
            raise ValueError(f"invalid Git tree framing for {tree}")
        kind = _TREE_KINDS.get(body[cursor:separator])
        name = body[separator + 1 : terminator]
        order_key = name + (b"/" if kind == "tree" else b"")
        if kind is None or name in {b"", b".", b".."} or b"/" in name or name in names or order_key <= previous:
            raise ValueError(f"invalid or repeated Git tree entry in {tree}")
        names.add(name)
        previous = order_key
        yield kind, body[terminator + 1 : end].hex()
        cursor = end


def _index_snapshot(db: sqlite3.Connection, snapshot: Snapshot) -> str:
    db.execute("DELETE FROM visited_trees")
    with _GitObjects(snapshot) as objects:
        root = _root_tree(objects, snapshot.head)
        pending = [root]
        while pending:
            tree = pending.pop()
            if db.execute("INSERT OR IGNORE INTO visited_trees VALUES (?)", (tree,)).rowcount == 0:
                continue
            prior = db.execute("SELECT body FROM trees WHERE sha = ?", (tree,)).fetchone()
            if prior is None:
                body = objects.read(tree, "tree")
                if body is None:
                    raise ValueError(f"tree {tree} exceeds the supported metadata size")
                db.execute("INSERT INTO trees VALUES (?, ?)", (tree, body))
            else:
                body = prior[0]
            for kind, sha in _tree_links(body, tree):
                if kind == "tree":
                    pending.append(sha)
                if kind != "blob":
                    continue
                if db.execute("SELECT 1 FROM blobs WHERE sha = ?", (sha,)).fetchone() is not None:
                    continue
                raw = objects.read(sha, "blob", keep_limit=MAX_PUBLISHED_FILTER_BYTES)
                if raw is None:
                    db.execute("INSERT INTO blobs (sha) VALUES (?)", (sha,))
                    continue
                flags, bitmap, short_mask = build_published_filter(raw)
                # SQLite integers are signed 64-bit. Keep the short alias mask
                # as little-endian bytes until the package writer needs it.
                mask = short_mask.to_bytes((short_mask.bit_length() + 7) // 8, "little")
                db.execute("INSERT INTO blobs VALUES (?, ?, ?, ?)", (sha, flags, bitmap, mask))
    return root


def _blob_records(db: sqlite3.Connection) -> Iterator[BlobRecord]:
    for sha, flags, bitmap, mask in db.execute("SELECT sha, flags, bitmap, short_mask FROM blobs WHERE flags IS NOT NULL ORDER BY sha"):
        yield BlobRecord(sha, flags, bitmap, int.from_bytes(mask, "little"))


def _tree_records(db: sqlite3.Connection) -> Iterator[TreeRecord]:
    for sha, body in db.execute("SELECT sha, body FROM trees ORDER BY sha"):
        yield TreeRecord(sha, body)


def build_source_index(snapshots: Iterable[Snapshot], directory: Path, *, prefix_chars: int = 1) -> str:
    """Build a package without fetching Git objects or storing tracked files."""
    repositories: dict[str, tuple[str, str]] = {}
    names = set()
    if directory.exists() or directory.is_symlink():
        raise ValueError(f"output directory already exists: {directory}")

    with tempfile.TemporaryDirectory(prefix="slai-gitcode-index-") as workspace, closing(sqlite3.connect(Path(workspace) / "objects.sqlite3")) as db:
        db.executescript("""
            CREATE TABLE trees (sha TEXT PRIMARY KEY, body BLOB NOT NULL) WITHOUT ROWID;
            CREATE TABLE blobs (sha TEXT PRIMARY KEY, flags INTEGER, bitmap BLOB, short_mask BLOB) WITHOUT ROWID;
            CREATE TEMP TABLE visited_trees (sha TEXT PRIMARY KEY) WITHOUT ROWID;
        """)
        for supplied in snapshots:
            url = _canonical_repository(supplied.url)
            if url.casefold() in names:
                raise ValueError(f"duplicate repository snapshot: {url}")
            names.add(url.casefold())
            if _OBJECT_ID.fullmatch(supplied.head) is None:
                raise ValueError(f"expected a full lowercase commit ID for {url}")
            snapshot = Snapshot(url, supplied.head, supplied.directory.resolve(strict=True))
            with db:
                root = _index_snapshot(db, snapshot)
            repositories[snapshot.url] = (snapshot.head, root)
        if not repositories:
            raise ValueError("at least one pinned snapshot is required")
        return write_index_package(
            directory,
            matcher_version=SOURCE_MATCHER_VERSION,
            repositories=repositories,
            blobs=_blob_records(db),
            trees=_tree_records(db),
            prefix_chars=prefix_chars,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", metavar=("URL", "COMMIT", "LOCAL_GIT_PATH"), nargs=3, action="append", required=True, help="Repeat for each local snapshot")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the package")
    parser.add_argument("--prefix-chars", type=int, choices=(1, 2, 3), default=1, help="Git object ID characters used for grouping shards")
    args = parser.parse_args()
    snapshots = [Snapshot(url, head, Path(path)) for url, head, path in args.snapshot]
    try:
        digest = build_source_index(snapshots, args.output, prefix_chars=args.prefix_chars)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(1, f"[gitcode-source-index] {exc}\n")
    print(f"[gitcode-source-index] manifest_sha256={digest} output={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
