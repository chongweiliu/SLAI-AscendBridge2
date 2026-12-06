"""Portable GitCode index packages with pinned manifests and binary shards.

The format stores Git object IDs, matcher metadata and raw Git tree objects.
It has no source blob or snippet field.
"""

from __future__ import annotations

import gzip
import hashlib
import itertools
import json
import os
import re
import shutil
import stat
import struct
import tempfile
import zlib
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO, NamedTuple

FORMAT_VERSION = 2
MANIFEST_NAME = "manifest.json"
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_BITMAP_BYTES = 1024 * 1024
MAX_SHORT_MASK_BYTES = 256
MAX_TREE_BYTES = 64 * 1024 * 1024
CHUNK_BYTES = 1024 * 1024

_MAGIC = b"SLAI-I2\x00"
_BLOB_FIELDS = struct.Struct(">IIH")
_TREE_SIZE = struct.Struct(">I")
_SHARD_NAMES = {"B": "blob", "T": "tree"}
_TREE_MODES = {b"40000", b"100644", b"100755", b"120000", b"160000"}


class IndexPackError(ValueError):
    pass


class BlobRecord(NamedTuple):
    sha: str
    flags: int
    bitmap: bytes
    short_mask: int


class TreeRecord(NamedTuple):
    sha: str
    body: bytes


IndexRecord = BlobRecord | TreeRecord


def _is_hex(value: object, lengths: tuple[int, ...]) -> bool:
    return isinstance(value, str) and len(value) in lengths and re.fullmatch("[0-9a-f]+", value) is not None


def _shard_name(kind: str, prefix: str) -> str:
    return f"{_SHARD_NAMES[kind]}-{prefix}.bin.gz"


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise IndexPackError(f"duplicate manifest key: {key}")
        result[key] = value
    return result


def _roots(repositories: object) -> set[str]:
    if not isinstance(repositories, dict) or not repositories:
        raise IndexPackError("the manifest must pin at least one GitCode repository")
    roots = set()
    seen = set()
    for url, binding in repositories.items():
        if not isinstance(url, str) or not re.fullmatch(r"https://gitcode\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", url) or any(part in {".", ".."} for part in url.split("/")[-2:]) or url.casefold() in seen:
            raise IndexPackError(f"invalid or duplicate GitCode repository URL: {url!r}")
        seen.add(url.casefold())
        if not isinstance(binding, dict) or binding.keys() != {"head", "root"}:
            raise IndexPackError(f"invalid commit/tree binding for {url}")
        head, root = binding["head"], binding["root"]
        if not _is_hex(head, (40, 64)) or not _is_hex(root, (len(head),)):
            raise IndexPackError(f"invalid commit/tree ID for {url}")
        roots.add(root)
    return roots


def _validate_manifest(manifest: object, matcher_version: str) -> set[str]:
    if not isinstance(manifest, dict) or manifest.keys() != {"format_version", "matcher_version", "repositories", "prefix_chars", "shards"}:
        raise IndexPackError("invalid manifest fields")
    if type(manifest["format_version"]) is not int or manifest["format_version"] != FORMAT_VERSION:
        raise IndexPackError("unsupported index format version")
    if not isinstance(matcher_version, str) or not matcher_version or manifest["matcher_version"] != matcher_version:
        raise IndexPackError("index matcher version differs from the expected version")
    prefix_chars = manifest["prefix_chars"]
    if type(prefix_chars) is not int or not 1 <= prefix_chars <= 3:
        raise IndexPackError("prefix_chars must be an integer from 1 through 3")
    roots = _roots(manifest["repositories"])
    shards = manifest["shards"]
    if not isinstance(shards, list):
        raise IndexPackError("invalid shard inventory")
    previous = ("", "")
    for shard in shards:
        if not isinstance(shard, dict) or shard.keys() != {"kind", "prefix", "name", "sha256", "size", "uncompressed_size", "records"}:
            raise IndexPackError("invalid shard descriptor fields")
        kind, prefix = shard["kind"], shard["prefix"]
        if not isinstance(kind, str) or kind not in _SHARD_NAMES or not _is_hex(prefix, (prefix_chars,)):
            raise IndexPackError("invalid shard kind or SHA prefix")
        key = (kind, prefix)
        if key <= previous or shard["name"] != _shard_name(kind, prefix):
            raise IndexPackError("invalid, repeated or unordered shard name")
        previous = key
        if not _is_hex(shard["sha256"], (64,)):
            raise IndexPackError("invalid shard SHA-256")
        if any(type(shard[field]) is not int or shard[field] <= 0 for field in ("size", "uncompressed_size", "records")):
            raise IndexPackError("invalid shard byte count or record count")
        min_record = 21 + (_BLOB_FIELDS.size if kind == "B" else _TREE_SIZE.size)
        if shard["uncompressed_size"] < len(_MAGIC) + 1 + shard["records"] * min_record:
            raise IndexPackError("declared record count does not fit the shard size")
    return roots


def _check_tree(sha: str, body: bytes) -> None:
    if not isinstance(body, bytes) or len(body) > MAX_TREE_BYTES:
        raise IndexPackError("invalid tree body size")
    width = len(sha) // 2
    digest = hashlib.new("sha1" if width == 20 else "sha256")
    digest.update(f"tree {len(body)}\0".encode("ascii"))
    digest.update(body)
    if digest.hexdigest() != sha:
        raise IndexPackError(f"raw tree does not reproduce its object ID: {sha}")

    names = set()
    previous = b""
    offset = 0
    while offset < len(body):
        end_mode = body.find(b" ", offset, offset + 7)
        end_name = body.find(b"\x00", end_mode + 1) if end_mode >= 0 else -1
        if end_name < 0 or end_name + 1 + width > len(body):
            raise IndexPackError(f"invalid canonical tree entry: {sha}")
        mode = body[offset:end_mode]
        name = body[end_mode + 1 : end_name]
        key = name + (b"/" if mode == b"40000" else b"")
        if mode not in _TREE_MODES or name in {b"", b".", b".."} or b"/" in name or name in names or key <= previous:
            raise IndexPackError(f"invalid or duplicate canonical tree path: {sha}")
        names.add(name)
        previous = key
        offset = end_name + 1 + width


def _ordered(kind: str, records: Iterable[IndexRecord]) -> Iterator[IndexRecord]:
    previous = ""
    record_type = BlobRecord if kind == "B" else TreeRecord
    for record in records:
        if not isinstance(record, record_type) or not _is_hex(record.sha, (40, 64)):
            raise IndexPackError(f"invalid {kind} record or Git object ID")
        if record.sha <= previous:
            raise IndexPackError(f"{kind} records must be unique and ordered by Git object ID")
        previous = record.sha
        yield record


def _encode_record(record: IndexRecord) -> tuple[bytes, ...]:
    sha_bytes = bytes.fromhex(record.sha)
    prefix = bytes((len(sha_bytes),)) + sha_bytes
    if isinstance(record, BlobRecord):
        if type(record.flags) is not int or not 0 <= record.flags < 2**32:
            raise IndexPackError("blob flags must be an unsigned 32-bit integer")
        if not isinstance(record.bitmap, bytes) or len(record.bitmap) > MAX_BITMAP_BYTES:
            raise IndexPackError("invalid blob bitmap size")
        if type(record.short_mask) is not int or record.short_mask < 0 or record.short_mask.bit_length() > 8 * MAX_SHORT_MASK_BYTES:
            raise IndexPackError("invalid blob short mask")
        mask = record.short_mask.to_bytes((record.short_mask.bit_length() + 7) // 8, "big")
        return prefix, _BLOB_FIELDS.pack(record.flags, len(record.bitmap), len(mask)), record.bitmap, mask
    _check_tree(record.sha, record.body)
    return prefix, _TREE_SIZE.pack(len(record.body)), record.body


def _write_shard(path: Path, kind: str, prefix: str, records: Iterable[IndexRecord], missing_roots: set[str]) -> dict:
    header = _MAGIC + kind.encode("ascii")
    uncompressed_size = len(header)
    count = 0
    with path.open("xb") as output:
        with gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0, compresslevel=6) as compressed:
            compressed.write(header)
            for record in records:
                for chunk in _encode_record(record):
                    compressed.write(chunk)
                    uncompressed_size += len(chunk)
                count += 1
                if kind == "T":
                    missing_roots.discard(record.sha)
        output.flush()
        os.fsync(output.fileno())
    digest = hashlib.sha256()
    with path.open("rb") as output:
        while chunk := output.read(CHUNK_BYTES):
            digest.update(chunk)
    return {
        "kind": kind,
        "prefix": prefix,
        "name": path.name,
        "sha256": digest.hexdigest(),
        "size": path.stat().st_size,
        "uncompressed_size": uncompressed_size,
        "records": count,
    }


def write_index_package(
    directory: Path,
    *,
    matcher_version: str,
    repositories: Mapping[str, tuple[str, str]],
    blobs: Iterable[BlobRecord],
    trees: Iterable[TreeRecord],
    prefix_chars: int = 1,
) -> str:
    """Publish a new directory atomically and return its manifest SHA-256.

    Each input stream must be sorted lexicographically by SHA. Writing uses at
    most one gzip shard at a time regardless of the number of records.
    """
    directory = Path(directory)
    manifest = {
        "format_version": FORMAT_VERSION,
        "matcher_version": matcher_version,
        "repositories": {url: {"head": head, "root": root} for url, (head, root) in repositories.items()},
        "prefix_chars": prefix_chars,
        "shards": [],
    }
    missing_roots = _validate_manifest(manifest, matcher_version)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{directory.name}.", dir=directory.parent))
    try:
        for kind, records in (("B", blobs), ("T", trees)):
            groups = itertools.groupby(_ordered(kind, records), key=lambda record: record.sha[:prefix_chars])
            for prefix, group in groups:
                path = staging / _shard_name(kind, prefix)
                manifest["shards"].append(_write_shard(path, kind, prefix, group, missing_roots))
        if missing_roots:
            raise IndexPackError("at least one pinned repository root is missing from the tree records")

        data = (json.dumps(manifest, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8")
        if len(data) > MAX_MANIFEST_BYTES:
            raise IndexPackError("manifest exceeds its size limit")
        with (staging / MANIFEST_NAME).open("xb") as output:
            output.write(data)
            output.flush()
            os.fsync(output.fileno())
        if directory.exists() or directory.is_symlink():
            raise FileExistsError(directory)
        staging.rename(directory)
        return hashlib.sha256(data).hexdigest()
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _open_regular(path: Path) -> BinaryIO:
    if path.is_symlink():
        raise IndexPackError(f"package file is a symbolic link: {path.name}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    file_id = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(file_id).st_mode):
            raise IndexPackError(f"package entry is not a regular file: {path.name}")
        return os.fdopen(file_id, "rb")
    except BaseException:
        os.close(file_id)
        raise


@contextmanager
def _verified_shard(path: Path, descriptor: dict) -> Iterator[BinaryIO]:
    """Authenticate an entire compressed shard before exposing any records."""
    digest = hashlib.sha256()
    inflater = zlib.decompressobj(wbits=31)
    remaining = descriptor["uncompressed_size"]
    compressed_size = 0
    with _open_regular(path) as source, tempfile.SpooledTemporaryFile(max_size=8 * CHUNK_BYTES) as private:
        while chunk := source.read(CHUNK_BYTES):
            compressed_size += len(chunk)
            if compressed_size > descriptor["size"]:
                raise IndexPackError(f"shard exceeds its declared size: {path.name}")
            digest.update(chunk)
            pending = chunk
            while pending:
                if inflater.eof:
                    raise IndexPackError(f"shard contains trailing data or multiple gzip members: {path.name}")
                try:
                    inflated = inflater.decompress(pending, min(remaining + 1, CHUNK_BYTES))
                except zlib.error as exc:
                    raise IndexPackError(f"invalid gzip shard: {path.name}") from exc
                remaining -= len(inflated)
                if remaining < 0:
                    raise IndexPackError(f"shard exceeds its declared uncompressed size: {path.name}")
                private.write(inflated)
                if inflater.unused_data:
                    raise IndexPackError(f"shard contains trailing data or multiple gzip members: {path.name}")
                pending = inflater.unconsumed_tail
        if compressed_size != descriptor["size"] or digest.hexdigest() != descriptor["sha256"]:
            raise IndexPackError(f"shard size or SHA-256 differs from the pinned manifest: {path.name}")
        if remaining or not inflater.eof:
            raise IndexPackError(f"incomplete gzip shard or uncompressed byte count: {path.name}")
        private.seek(0)
        yield private


def _read_shard(path: Path, descriptor: dict, missing_roots: set[str]) -> Iterator[IndexRecord]:
    with _verified_shard(path, descriptor) as source:
        remaining = descriptor["uncompressed_size"]

        def read_exact(size: int) -> bytes:
            nonlocal remaining
            if size > remaining:
                raise IndexPackError(f"record exceeds the shard's remaining bytes: {path.name}")
            value = source.read(size)
            if len(value) != size:
                raise IndexPackError(f"truncated record: {path.name}")
            remaining -= size
            return value

        kind = descriptor["kind"]
        if read_exact(len(_MAGIC) + 1) != _MAGIC + kind.encode("ascii"):
            raise IndexPackError(f"invalid shard header or record kind: {path.name}")
        previous = ""
        for _ in range(descriptor["records"]):
            width = read_exact(1)[0]
            if width not in {20, 32}:
                raise IndexPackError(f"invalid Git object ID width: {path.name}")
            sha = read_exact(width).hex()
            if not sha.startswith(descriptor["prefix"]) or sha <= previous:
                raise IndexPackError(f"duplicate, unordered or wrong-prefix record: {path.name}")
            previous = sha
            if kind == "B":
                flags, bitmap_size, mask_size = _BLOB_FIELDS.unpack(read_exact(_BLOB_FIELDS.size))
                if bitmap_size > MAX_BITMAP_BYTES or mask_size > MAX_SHORT_MASK_BYTES:
                    raise IndexPackError(f"oversized blob matcher record: {path.name}")
                bitmap = read_exact(bitmap_size)
                mask = read_exact(mask_size)
                if mask.startswith(b"\x00"):
                    raise IndexPackError(f"non-canonical short mask: {path.name}")
                yield BlobRecord(sha, flags, bitmap, int.from_bytes(mask, "big"))
            else:
                (size,) = _TREE_SIZE.unpack(read_exact(_TREE_SIZE.size))
                if size > MAX_TREE_BYTES:
                    raise IndexPackError(f"oversized tree record: {path.name}")
                body = read_exact(size)
                _check_tree(sha, body)
                missing_roots.discard(sha)
                yield TreeRecord(sha, body)
        if remaining:
            raise IndexPackError(f"record count disagrees with shard bytes: {path.name}")


def read_index_package(directory: Path, *, manifest_sha256: str, matcher_version: str) -> tuple[dict, Iterator[IndexRecord]]:
    """Read a package pinned by an independently obtained manifest SHA-256.

    Exhaust the record iterator before committing an import. Each shard is
    authenticated before its first record, and missing roots or a later shard
    error can still invalidate the import.
    """
    if not _is_hex(manifest_sha256, (64,)):
        raise IndexPackError("an independently pinned manifest SHA-256 is required")
    directory = Path(directory)
    with _open_regular(directory / MANIFEST_NAME) as source:
        data = source.read(MAX_MANIFEST_BYTES + 1)
    if len(data) > MAX_MANIFEST_BYTES or hashlib.sha256(data).hexdigest() != manifest_sha256:
        raise IndexPackError("index manifest size or SHA-256 differs from the requested pin")
    try:
        manifest = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IndexPackError("invalid UTF-8 JSON manifest") from exc
    missing_roots = _validate_manifest(manifest, matcher_version)
    # The public metadata return value is useful to callers. Keep the record
    # generator bound to the original authenticated descriptors even if callers
    # modify the metadata copy.
    shards = tuple(shard.copy() for shard in manifest["shards"])

    def records() -> Iterator[IndexRecord]:
        for shard in shards:
            yield from _read_shard(directory / shard["name"], shard, missing_roots)
        if missing_roots:
            raise IndexPackError("at least one pinned repository root is missing from the tree records")

    return manifest, records()
