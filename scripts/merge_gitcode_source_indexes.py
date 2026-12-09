#!/usr/bin/env python3
"""Merge the verified compact packages for a pinned GitCode inventory."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

try:
    from scripts.build_gitcode_source_index import _blob_records, _canonical_repository, _tree_records
    from scripts.gitcode_blob_scan import SOURCE_MATCHER_VERSION, _valid_published_filter
    from scripts.gitcode_index_pack import MANIFEST_NAME, BlobRecord, _open_regular, _unique_object, read_index_package, write_index_package
    from scripts.gitcode_source_tree import decode_git_tree
except ModuleNotFoundError:
    from build_gitcode_source_index import _blob_records, _canonical_repository, _tree_records
    from gitcode_blob_scan import SOURCE_MATCHER_VERSION, _valid_published_filter
    from gitcode_index_pack import MANIFEST_NAME, BlobRecord, _open_regular, _unique_object, read_index_package, write_index_package
    from gitcode_source_tree import decode_git_tree


_PIN_NAME = "manifest.sha256"
_HEAD_ID = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")


def _read_inventory(path: Path) -> dict[str, str]:
    with _open_regular(path) as source:
        inventory = json.load(source, object_pairs_hook=_unique_object)
    if not isinstance(inventory, dict) or not isinstance(inventory.get("repositories"), list) or not inventory["repositories"]:
        raise ValueError("a pinned inventory with at least one repository is required")
    if inventory.get("errors", []) or any(inventory.get(key, len(inventory["repositories"])) != len(inventory["repositories"]) for key in ("repositories_expected", "repositories_pinned")):
        raise ValueError("repository inventory is incomplete")
    pinned = {}
    seen = set()
    for row in inventory["repositories"]:
        if not isinstance(row, dict) or not isinstance(row.get("repository"), str):
            raise ValueError("invalid repository inventory entry")
        url = _canonical_repository(row["repository"])
        branch, head = row.get("default_branch"), row.get("head_revision")
        if not isinstance(branch, str) or not branch or branch != branch.strip() or not isinstance(head, str) or _HEAD_ID.fullmatch(head) is None:
            raise ValueError(f"missing pinned default branch or full commit ID for {url}")
        if url.casefold() in seen:
            raise ValueError(f"duplicate repository in pinned inventory: {url}")
        seen.add(url.casefold())
        pinned[url] = head
    return pinned


def _read_pin(package: Path) -> str:
    with _open_regular(package / _PIN_NAME) as source:
        line = source.read(128).decode("ascii")
    match = re.fullmatch(r"([0-9a-f]{64})(?: [ *]manifest\.json)?(?:\r?\n)?", line)
    if match is None:
        raise ValueError(f"invalid trusted digest sidecar for {package.name}")
    return match[1]


def _track_snapshot(db: sqlite3.Connection, root: str) -> dict[str, int]:
    """Verify the scope against its own tree records and count every tracked path."""
    counts = {
        "tracked_blob_references": 0,
        "gitlink_references": 0,
    }
    pending = [root]
    while pending:
        tree_id = pending.pop()
        row = db.execute(
            "SELECT body, visited FROM trees JOIN snapshot_trees USING (sha) WHERE sha = ?",
            (tree_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"package is missing reachable tree {tree_id}")
        body, visited = row
        if not visited:
            db.execute("UPDATE snapshot_trees SET visited = 1 WHERE sha = ?", (tree_id,))
        for entry in decode_git_tree(tree_id, body):
            if entry.mode == "40000":
                pending.append(entry.object_id)
            elif entry.mode == "160000":
                counts["gitlink_references"] += 1
            else:
                counts["tracked_blob_references"] += 1
                db.execute("INSERT INTO tracked_blob_ids VALUES (?, 1) ON CONFLICT(sha) DO UPDATE SET path_refs = path_refs + 1", (entry.object_id,))
                if not visited:
                    db.execute("UPDATE snapshot_blobs SET visited = 1 WHERE sha = ? AND visited = 0", (entry.object_id,))
    for table in ("snapshot_trees", "snapshot_blobs"):
        if db.execute(f"SELECT 1 FROM {table} WHERE visited = 0 LIMIT 1").fetchone():
            raise ValueError("package contains an object outside the pinned repository root")
    return counts


def _merge_snapshot(db: sqlite3.Connection, url: str, head: str, package: Path) -> tuple[str, dict[str, int]]:
    if package.is_symlink() or package.parent.is_symlink():
        raise ValueError("input package directories must not be symbolic links")
    manifest, records = read_index_package(package, manifest_sha256=_read_pin(package), matcher_version=SOURCE_MATCHER_VERSION)
    scope = manifest["repositories"]
    if scope.keys() != {url} or scope[url]["head"] != head:
        raise ValueError("package scope or commit differs from the pinned inventory")
    root = scope[url]["root"]
    counts = {"input_blob_records": 0, "input_tree_records": 0, "input_compressed_bytes": sum(shard["size"] for shard in manifest["shards"])}
    with db, closing(records):
        db.execute("DELETE FROM snapshot_trees")
        db.execute("DELETE FROM snapshot_blobs")
        for record in records:
            if isinstance(record, BlobRecord):
                if not _valid_published_filter(record.flags, record.bitmap, record.short_mask):
                    raise ValueError(f"invalid matcher filter for blob {record.sha}")
                mask = record.short_mask.to_bytes((record.short_mask.bit_length() + 7) // 8, "little")
                fields = (record.flags, record.bitmap, mask)
                inserted = db.execute("INSERT OR IGNORE INTO blobs VALUES (?, ?, ?, ?)", (record.sha, *fields))
                if not inserted.rowcount and db.execute("SELECT flags, bitmap, short_mask FROM blobs WHERE sha = ?", (record.sha,)).fetchone() != fields:
                    raise ValueError(f"conflicting records for blob {record.sha}")
                db.execute("INSERT INTO snapshot_blobs (sha) VALUES (?)", (record.sha,))
                counts["input_blob_records"] += 1
            else:
                inserted = db.execute("INSERT OR IGNORE INTO trees VALUES (?, ?)", (record.sha, record.body))
                if not inserted.rowcount and db.execute("SELECT body FROM trees WHERE sha = ?", (record.sha,)).fetchone() != (record.body,):
                    raise ValueError(f"conflicting records for tree {record.sha}")
                db.execute("INSERT INTO snapshot_trees (sha) VALUES (?)", (record.sha,))
                counts["input_tree_records"] += 1
        counts.update(_track_snapshot(db, root))
    return root, counts


def merge_source_indexes(inventory: Path, packages: Path, output: Path, *, prefix_chars: int = 2, scratch_dir: Path | None = None) -> dict:
    """Publish only after every requested snapshot has been verified."""
    pinned = _read_inventory(inventory)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if scratch_dir is not None:
        scratch_dir.mkdir(parents=True, exist_ok=True)
    repositories = {}
    head_roots = {}
    totals: dict[str, int] = {}
    with tempfile.TemporaryDirectory(prefix="slai-gitcode-index-merge-", dir=scratch_dir) as workspace, closing(sqlite3.connect(Path(workspace) / "objects.sqlite3")) as db:
        db.executescript("""
            PRAGMA temp_store = FILE;
            CREATE TABLE trees (sha TEXT PRIMARY KEY, body BLOB NOT NULL) WITHOUT ROWID;
            CREATE TABLE blobs (sha TEXT PRIMARY KEY, flags INTEGER NOT NULL, bitmap BLOB NOT NULL, short_mask BLOB NOT NULL) WITHOUT ROWID;
            CREATE TABLE tracked_blob_ids (sha TEXT PRIMARY KEY, path_refs INTEGER NOT NULL) WITHOUT ROWID;
            CREATE TEMP TABLE snapshot_trees (sha TEXT PRIMARY KEY, visited INTEGER NOT NULL DEFAULT 0) WITHOUT ROWID;
            CREATE TEMP TABLE snapshot_blobs (sha TEXT PRIMARY KEY, visited INTEGER NOT NULL DEFAULT 0) WITHOUT ROWID;
        """)
        for url, head in sorted(pinned.items()):
            owner, name = url.split("/")[-2:]
            try:
                root, counts = _merge_snapshot(db, url, head, packages / owner / name)
            except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
                raise ValueError(f"could not verify {url}: {exc}") from exc
            if head_roots.setdefault(head, root) != root:
                raise ValueError(f"conflicting root trees for pinned commit {head}")
            repositories[url] = (head, root)
            for key, value in counts.items():
                totals[key] = totals.get(key, 0) + value
        with_filter, with_bitmap = db.execute("""
            SELECT COALESCE(SUM(CASE WHEN blobs.sha IS NOT NULL THEN path_refs ELSE 0 END), 0),
                   COALESCE(SUM(CASE WHEN length(bitmap) > 0 THEN path_refs ELSE 0 END), 0)
            FROM tracked_blob_ids LEFT JOIN blobs USING (sha)
        """).fetchone()
        totals.update(
            unique_tree_records=db.execute("SELECT COUNT(*) FROM trees").fetchone()[0],
            unique_blob_records=db.execute("SELECT COUNT(*) FROM blobs").fetchone()[0],
            unique_tracked_blob_objects=db.execute("SELECT COUNT(*) FROM tracked_blob_ids").fetchone()[0],
            blob_references_with_filter=with_filter,
            blob_references_without_filter=totals["tracked_blob_references"] - with_filter,
            blob_references_with_bitmap=with_bitmap,
            blob_references_without_bitmap=totals["tracked_blob_references"] - with_bitmap,
        )
        digest = write_index_package(
            output,
            matcher_version=SOURCE_MATCHER_VERSION,
            repositories=repositories,
            blobs=_blob_records(db),
            trees=_tree_records(db),
            prefix_chars=prefix_chars,
        )
    with (output / MANIFEST_NAME).open(encoding="utf-8") as source:
        manifest = json.load(source)
    return {
        "manifest_sha256": digest,
        "repositories_expected": len(pinned),
        "repositories_verified": len(repositories),
        "shards": len(manifest["shards"]),
        "compressed_bytes": sum(shard["size"] for shard in manifest["shards"]),
        **totals,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True, help="Pinned JSON inventory with repository, default_branch and head_revision for each entry")
    parser.add_argument("--packages", type=Path, required=True, help="Root of trusted per-repository packages at OWNER/REPO")
    parser.add_argument("--output", type=Path, required=True, help="New directory for the merged release package")
    parser.add_argument("--prefix-chars", type=int, choices=(1, 2, 3), default=2, help="Git object ID characters used for grouping shards")
    parser.add_argument("--scratch-dir", type=Path, help="Parent directory for the temporary SQLite database")
    args = parser.parse_args()
    try:
        result = merge_source_indexes(args.inventory, args.packages, args.output, prefix_chars=args.prefix_chars, scratch_dir=args.scratch_dir)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.exit(1, f"[gitcode-index-merge] {exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
