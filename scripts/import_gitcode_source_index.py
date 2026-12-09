#!/usr/bin/env python3
"""Install a trusted compact GitCode index into a local search checkpoint."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

try:
    from scripts.gitcode_blob_scan import SOURCE_MATCHER_VERSION, BlobScanner
    from scripts.gitcode_index_pack import BlobRecord, TreeRecord, read_index_package
    from scripts.gitcode_source_tree import SourceTreeCache, write_published_roots, write_published_trees
except ModuleNotFoundError:
    from gitcode_blob_scan import SOURCE_MATCHER_VERSION, BlobScanner
    from gitcode_index_pack import BlobRecord, TreeRecord, read_index_package
    from gitcode_source_tree import SourceTreeCache, write_published_roots, write_published_trees


def _batches(records: Iterable[BlobRecord | TreeRecord]) -> Iterator[list[BlobRecord | TreeRecord]]:
    batch = []
    payload_size = 0
    for item in records:
        batch.append(item)
        payload_size += len(item.body) if isinstance(item, TreeRecord) else len(item.bitmap)
        if len(batch) >= 256 or payload_size >= 4 * 1024 * 1024:
            yield batch
            batch = []
            payload_size = 0
    if batch:
        yield batch


def install_index(directory: Path, digest: str, tree_cache: SourceTreeCache, scanner: BlobScanner) -> dict:
    if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("the independently trusted manifest SHA-256 must be 64 lowercase hexadecimal characters")
    manifest, records = read_index_package(directory, manifest_sha256=digest, matcher_version=SOURCE_MATCHER_VERSION)
    repositories = manifest["repositories"]
    counts = {"manifest_sha256": digest, "repositories": len(repositories), "trees": 0, "blobs": 0, "already_installed": False}
    with tree_cache.published_index_transaction() as db:
        if db.execute("SELECT 1 FROM source_index_receipts WHERE digest = ?", (digest,)).fetchone() is not None:
            return counts | {"already_installed": True}
        for chunk in _batches(records):
            trees = [item for item in chunk if isinstance(item, TreeRecord)]
            blobs = [item for item in chunk if isinstance(item, BlobRecord)]
            write_published_trees(db, trees)
            counts["trees"] += len(trees)
            counts["blobs"] += scanner.install_published_filters(blobs, connection=db)
        write_published_roots(db, ((version["head"], version["root"]) for version in repositories.values()))
        db.execute("INSERT INTO source_index_receipts VALUES (?)", (digest,))
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True, help="Extracted release directory containing manifest.json")
    parser.add_argument("--manifest-sha256", required=True, help="Manifest digest from the trusted publisher")
    parser.add_argument("--source-checkpoint", type=Path, required=True, help="SQLite source search checkpoint")
    args = parser.parse_args()
    try:
        with SourceTreeCache(args.source_checkpoint) as tree_cache, BlobScanner(args.source_checkpoint, ["source_index_import"]) as scanner:
            counts = install_index(args.package, args.manifest_sha256, tree_cache, scanner)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
