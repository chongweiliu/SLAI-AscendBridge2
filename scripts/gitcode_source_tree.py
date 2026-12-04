"""Enumerate the tracked blobs of a pinned GitCode commit through its tree API."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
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


def _tree_entry(row: Any, oid_length: int) -> TreeEntry:
    if not isinstance(row, dict):
        raise RuntimeError("GitCode tree returned an invalid entry")
    name = row.get("name")
    if not isinstance(name, str) or name in {"", ".", ".."} or "/" in name or "\\" in name or any(ord(char) < 32 or ord(char) == 127 for char in name) or row.get("path") != name:
        raise RuntimeError("GitCode tree returned an unsafe or non-child path")

    kind = row.get("type")
    mode = row.get("mode")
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
) -> list[tuple[str, str]]:
    """List (path, blob SHA) for a pinned commit's tracked files.

    The repository-scoped API callback returns (JSON body, response headers).
    Symlinks remain blobs. Gitlinks are verified in the tree and can be reported
    separately in submodules without traversing their external repositories.
    """
    if not (_is_object_id(head, 40) or _is_object_id(head, 64)):
        raise ValueError("the GitCode commit must be pinned to a full object ID")
    root = _root_tree(api, head)
    pending = [("", root)]
    trees = verified_trees if verified_trees is not None else {}
    blobs = []
    gitlinks = []
    while pending:
        prefix, tree_id = pending.pop()
        if tree_id not in trees:
            trees[tree_id] = _load_tree(api, tree_id)
        for entry in trees[tree_id]:
            path = f"{prefix}{entry.name}"
            if entry.mode == "40000":
                pending.append((f"{path}/", entry.object_id))
            elif entry.mode == "160000":
                gitlinks.append((path, entry.object_id))
            else:
                blobs.append((path, entry.object_id))
    if submodules is not None:
        submodules.extend(sorted(gitlinks))
    return sorted(blobs)
