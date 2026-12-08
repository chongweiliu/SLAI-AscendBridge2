#!/usr/bin/env python3
"""Find indexed Ascend and CANN code candidates without cloning repositories.

GitCode returns namespace search results and repository inventories separately.
An inventory and paginated results do not establish complete repository index
coverage. Retain candidates for review while reporting that limitation.
Repository verification also checks scoped query pagination, observations of
the indexed default branch, and untruncated changes through the current HEAD.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from scripts.check_operator_acceptance import PINNED_SOURCE_SEARCH_MODE, REPOSITORY_SEARCH_MODE, SOURCE_SCAN_POLICY, complete_query_audit, pinned_source_repository_complete, valid_pinned_source_match
    from scripts.gitcode_blob_scan import SOURCE_MATCHER_VERSION, BlobScanner
    from scripts.gitcode_http import GitCodeRateLimiter
    from scripts.gitcode_index_pack import read_index_package
    from scripts.gitcode_source_tree import SourceTreeCache, list_source_blobs
    from scripts.import_gitcode_source_index import install_index
except ModuleNotFoundError:
    from check_operator_acceptance import PINNED_SOURCE_SEARCH_MODE, REPOSITORY_SEARCH_MODE, SOURCE_SCAN_POLICY, complete_query_audit, pinned_source_repository_complete, valid_pinned_source_match
    from gitcode_blob_scan import SOURCE_MATCHER_VERSION, BlobScanner
    from gitcode_http import GitCodeRateLimiter
    from gitcode_index_pack import read_index_package
    from gitcode_source_tree import SourceTreeCache, list_source_blobs
    from import_gitcode_source_index import install_index

SOURCES = {
    "ascend": {"organization": "Ascend", "organization_url": "https://gitcode.com/Ascend"},
    "cann": {"organization": "cann", "organization_url": "https://gitcode.com/cann"},
}
API_ROOT = "https://gitcode.com/api/v5"
DETAIL_API_ROOT = "https://api.gitcode.com/api/v5"
CODE_SEARCH_URL = "https://web-api.gitcode.com/api/v1/search/nauth/query"
PAGE_SIZE = 100
DETAIL_RESPONSE_LIMIT = 16 * 1024 * 1024
SOURCE_SUFFIXES = {".asc", ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".md", ".py", ".rs", ".rst", ".txt"}
OFFLINE_CODE_SUFFIXES = {".asc", ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".py", ".rs"}
CANARY_SUBDIRECTORIES = {"csrc", "docs", "examples", "include", "kernels", "op_kernel", "ops", "python", "src", "tests"}
DEFAULT_REQUEST_INTERVAL = 1.0
DEFAULT_SOURCE_CHECKPOINT = Path(__file__).resolve().parents[1] / ".cache" / "operator-source-scan.sqlite3"
request_limiter = GitCodeRateLimiter(DEFAULT_REQUEST_INTERVAL)


@dataclass(frozen=True)
class Repository:
    organization: str
    path: str
    html_url: str
    default_branch: str


class GitCodeResponseTooLarge(RuntimeError):
    pass


def _gitcode_request(url: str, accept: str) -> urllib.request.Request:
    headers = {
        "Accept": accept,
        "Referer": "https://gitcode.com/",
        "User-Agent": "SLAI-AscendBridge2-operator-search/1",
    }
    detail_request = url.startswith(DETAIL_API_ROOT + "/")
    request = urllib.request.Request(url, headers=headers)
    if detail_request and (token := os.getenv("GITCODE_TOKEN")):
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    return request


def _request_json(url: str, timeout: int) -> tuple[Any, dict[str, str]]:
    request = _gitcode_request(url, "application/json")
    with request_limiter.open(request, timeout=timeout) as response:
        if url.startswith(DETAIL_API_ROOT + "/"):
            body = response.read(DETAIL_RESPONSE_LIMIT + 1)
            if len(body) > DETAIL_RESPONSE_LIMIT:
                raise GitCodeResponseTooLarge("GitCode detail response exceeded the audit size limit")
            payload = json.loads(body)
        else:
            payload = json.load(response)
        return payload, {key.lower(): value for key, value in response.headers.items()}


def enumerate_repositories(organization: str, timeout: int = 30) -> list[Repository]:
    repositories: list[Repository] = []
    api_root = DETAIL_API_ROOT if os.getenv("GITCODE_TOKEN") else API_ROOT
    page = 1
    returned_entries = 0
    expected_total: int | None = None
    while True:
        query = urllib.parse.urlencode({"page": page, "per_page": PAGE_SIZE, "type": "all"})
        payload, headers = _request_json(f"{api_root}/orgs/{organization}/repos?{query}", timeout)
        if not isinstance(payload, list):
            raise TypeError(f"unexpected repository response for {organization}: {type(payload).__name__}")
        raw_total = headers.get("total_count")
        if raw_total is not None:
            page_total = int(raw_total)
            if expected_total is not None and page_total != expected_total:
                raise RuntimeError(f"repository inventory changed while paging {organization}")
            expected_total = page_total
        returned_entries += len(payload)
        for item in payload:
            if item.get("private") or item.get("internal"):
                continue
            html_url = str(item.get("html_url") or "").rstrip("/")
            path = str(item.get("path") or "")
            if not html_url or not path:
                raise RuntimeError(f"repository entry in {organization} is missing path/html_url")
            if Path(path).name != path or path in {".", ".."}:
                raise RuntimeError(f"unsafe repository path returned for {organization}: {path!r}")
            expected_prefix = f"https://gitcode.com/{organization.lower()}/"
            if not html_url.lower().startswith(expected_prefix):
                raise RuntimeError(f"unexpected repository URL returned for {organization}: {html_url}")
            repositories.append(
                Repository(
                    organization=organization,
                    path=path,
                    html_url=html_url,
                    default_branch=str(item.get("default_branch") or "master"),
                )
            )
        if not payload or len(payload) < PAGE_SIZE:
            break
        page += 1
    if expected_total is not None and returned_entries != expected_total:
        raise RuntimeError(f"repository pagination incomplete for {organization}: expected {expected_total}, got {returned_entries}")
    if len({repository.html_url.lower() for repository in repositories}) != len(repositories):
        raise RuntimeError(f"repository pagination returned duplicates for {organization}")
    return repositories


def _normalize_match(item: dict[str, Any], query: str) -> dict[str, Any]:
    namespace = str(item.get("path_with_namespace") or "").strip("/")
    file_name = str(item.get("file_name") or "").lstrip("/")
    branch = str(item.get("branch") or "")
    revision = str(item.get("commit_id") or "")
    chunks = item.get("chunks") if isinstance(item.get("chunks"), list) else []
    snippets = []
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        ranges = chunk.get("ranges") if isinstance(chunk.get("ranges"), list) else []
        line = next(
            (value.get("start_line") for value in ranges if isinstance(value, dict) and isinstance(value.get("start_line"), int)),
            None,
        )
        snippets.append({"line": line, "content": str(chunk.get("content") or "")[:2000]})
    target = revision or branch
    encoded_path = urllib.parse.quote(file_name, safe="/")
    url = f"https://gitcode.com/{namespace}/blob/{target}/{encoded_path}" if namespace and target and file_name else ""
    if snippets and snippets[0]["line"] and url:
        url += f"#L{snippets[0]['line']}"
    return {
        "query": query,
        "repository": f"https://gitcode.com/{namespace}" if namespace else "",
        "path": file_name,
        "branch": branch,
        "revision": revision,
        "match_count": item["match_count"] if type(item.get("match_count")) is int else 0,
        "evidence_truncated": item.get("ranges_truncated") is True or bool(item.get("collapsed_files")),
        "snippets": snippets,
        "url": url,
    }


def search_namespace(organization: str, query_text: str, timeout: int = 30, *, repository: Repository | None = None) -> dict[str, Any]:
    page = 1
    expected_total: int | None = None
    expected_pages: int | None = None
    matches: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    issues: set[str] = set()
    truncated = False
    pagination_disagreed = False
    displayable_total_verified = True
    scope = f"{organization}/{repository.path}" if repository else None
    while True:
        params = {"q": query_text, "type": "code", "namespace": organization, "p": page, "pp": PAGE_SIZE}
        if scope:
            params["repo"] = scope
        query = urllib.parse.urlencode(params)
        payload, _headers = _request_json(f"{CODE_SEARCH_URL}?{query}", timeout)
        if not isinstance(payload, dict) or not isinstance(payload.get("content"), list):
            raise TypeError(f"unexpected code search response for {organization}/{query_text}")
        if payload.get("page_num") != page:
            raise RuntimeError(f"code search returned page {payload.get('page_num')} while requesting {page}")
        total = payload.get("total")
        page_count = payload.get("page_count")
        if type(total) is not int or total < 0 or type(page_count) is not int or page_count < 0:
            raise RuntimeError("code search response has invalid total/page_count")
        if expected_total is None:
            expected_total = total
            expected_pages = page_count
        elif total != expected_total or page_count != expected_pages:
            raise RuntimeError("code search totals changed during pagination")
        page_size = payload.get("page_size")
        page_cap = type(page_size) is int and page_size > 0 and total > page_count * page_size
        truncated = truncated or page_cap or payload.get("is_truncated") is True
        if type(payload.get("is_truncated")) is not bool:
            issues.add("missing_truncation_indicator")
        if repository:
            displayable_total = payload.get("displayable_total")
            displayable_total_verified &= type(displayable_total) is int and displayable_total == total
            if payload.get("is_sensitive") is True:
                issues.add("search_results_filtered")

        for item in payload["content"]:
            if not isinstance(item, dict):
                issues.add("invalid_match")
                continue
            name = str(item.get("path_with_namespace") or "").strip("/")
            owner, slash, repo_path = name.partition("/")
            if not slash or not repo_path or owner.casefold() != organization.casefold():
                issues.add("match_outside_namespace")
                continue
            if scope and name.casefold() != scope.casefold():
                issues.add("match_outside_repository")
                continue
            match = _normalize_match(item, query_text)
            if not match["path"] or not match["revision"]:
                issues.add("incomplete_match_identity")
            key = (match["repository"].casefold(), match["path"], match["branch"], match["revision"])
            if key in seen:
                issues.add("duplicate_match")
                continue
            seen.add(key)
            matches.append(match)

        # has_more sometimes reports an early stop even though the next page
        # can be fetched. Follow page_count and preserve the inconsistency.
        more_pages = page < max(1, page_count)
        if payload.get("has_more") is not more_pages:
            if more_pages and payload.get("has_more") is False:
                pagination_disagreed = True
            else:
                issues.add("inconsistent_pagination")
        if not more_pages:
            break
        page += 1

    expected_total = expected_total or 0
    expected_pages = expected_pages or 0
    evidence_truncated = any(match["evidence_truncated"] for match in matches)
    if len(matches) != expected_total:
        issues.add("result_count_mismatch")
    warnings = []
    if pagination_disagreed:
        if repository and displayable_total_verified and not issues and not truncated and len(matches) == expected_total:
            warnings.append("has_more_stopped_early_but_full_displayable_count_fetched")
        else:
            issues.add("inconsistent_pagination")
    if repository and not displayable_total_verified:
        issues.add("displayable_result_count_unverified")
    complete = not truncated and not evidence_truncated and not issues
    return {
        "organization": organization,
        "query": query_text,
        "pages_expected": expected_pages,
        "pages_fetched": page,
        "results_expected": expected_total,
        "results_fetched": len(matches),
        "is_truncated": truncated,
        "evidence_truncated": evidence_truncated,
        "issues": sorted(issues),
        "warnings": warnings,
        "complete": complete,
        "matches": matches,
    }


def _repo_url(repository: Repository, resource: str) -> str:
    scope = urllib.parse.quote(f"{repository.organization}/{repository.path}", safe="/")
    return f"{DETAIL_API_ROOT}/repos/{scope}/{resource}"


def _repo_response(repository: Repository, resource: str, timeout: int) -> tuple[Any, dict[str, str]]:
    return _request_json(_repo_url(repository, resource), timeout)


def _repo_api(repository: Repository, resource: str, timeout: int) -> Any:
    return _repo_response(repository, resource, timeout)[0]


def _repo_raw(repository: Repository, path: str, head: str, timeout: int) -> bytes:
    encoded_path = urllib.parse.quote(path, safe="/")
    request = _gitcode_request(_repo_url(repository, f"raw/{encoded_path}?ref={head}"), "application/octet-stream")
    with request_limiter.open(request, timeout=timeout) as response:
        return response.read()


def _revision(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", value) is not None


def _index_canary(repository: Repository, head: str, timeout: int) -> dict[str, Any] | None:
    """Find a searchable token from a bounded HEAD file sample."""

    def read_source(path: str, revision: str) -> tuple[str, str] | None:
        encoded_path = urllib.parse.quote(path, safe="/")
        blob = _repo_api(repository, f"contents/{encoded_path}?ref={revision}", timeout)
        size = blob.get("size")
        content = blob.get("content")
        sha = blob.get("sha")
        if blob.get("type") != "file" or blob.get("path") != path or blob.get("encoding") != "base64" or not isinstance(content, str) or type(size) is not int or not 0 < size <= 256_000 or not _revision(sha):
            return None
        try:
            raw = base64.b64decode("".join(content.split()), validate=True)
            source = raw.decode("utf-8")
        except ValueError:
            return None
        return (source, sha) if len(raw) == size and "\x00" not in source else None

    def find_hit(entries: list[dict]) -> dict[str, Any] | None:
        sources = [row for row in entries if row["type"] == "blob" and Path(row["path"]).suffix.lower() in SOURCE_SUFFIXES]
        sources.sort(key=lambda row: (Path(row["path"]).suffix.lower() in {".md", ".rst", ".txt"}, row["path"].count("/"), row["path"]))
        for entry in sources[:2]:
            path = entry["path"]
            head_source = read_source(path, head)
            if head_source is None or head_source[1] != entry.get("sha"):
                continue
            declared_names = re.findall(r"\b(?:def|class|func|fn)\s+([A-Za-z][A-Za-z_0-9]{8,47})\b", head_source[0])
            tokens = re.findall(r"\b[A-Za-z][A-Za-z_0-9]{11,47}\b", head_source[0])
            candidates = list(dict.fromkeys([*declared_names, *sorted(set(tokens), key=lambda word: ("_" not in word, -len(word), word))]))
            for token in candidates[:3]:
                audit = search_namespace(repository.organization, token, timeout, repository=repository)
                if "search_results_filtered" in audit.get("issues", []):
                    continue
                for hit in audit["matches"]:
                    revision = hit["revision"]
                    if hit["repository"].casefold() != repository.html_url.casefold() or hit["path"] != path or hit["branch"] != repository.default_branch or not _revision(revision):
                        continue
                    indexed_source = head_source if revision == head else read_source(path, revision)
                    if indexed_source is not None and re.search(rf"\b{re.escape(token)}\b", indexed_source[0]):
                        return {
                            "query": token,
                            "path": path,
                            "branch": hit["branch"],
                            "revision": revision,
                            "head_blob_sha": head_source[1],
                            "index_blob_sha": indexed_source[1],
                        }
        return None

    root = _repo_api(repository, f"git/trees/{head}?per_page=100&page=1", timeout)["tree"]
    if canary := find_hit(root):
        return canary
    directories = [row["path"] for row in root if row["type"] == "tree" and not row["path"].startswith(".")]
    preferred_dirs = CANARY_SUBDIRECTORIES | {"op_plugin", "torch_npu", "kernel"}
    directories.sort(key=lambda path: (path not in preferred_dirs, path in {"docs", "tests", "examples"}, path))
    for directory in directories[:2]:
        params = urllib.parse.urlencode({"file_path": directory, "recursive": 1, "per_page": 30, "page": 1})
        subtree = _repo_api(repository, f"git/trees/{head}?{params}", timeout)["tree"]
        if canary := find_hit(subtree):
            return canary
    return None


def _compare_head(repository: Repository, indexed: str, head: str, queries: list[str], timeout: int) -> dict[str, Any]:
    if indexed == head:
        return {"required": False, "complete": True, "files_examined": 0, "matches": []}

    payload = _repo_api(repository, f"compare/{indexed}...{head}?straight=true", timeout)
    if (
        payload.get("truncated") is not False
        or (payload.get("base_commit") or {}).get("sha") != indexed
        or (payload.get("merge_base_commit") or {}).get("sha") != indexed
        or not any(commit.get("sha") == head for commit in payload.get("commits", []))
        or not isinstance(payload.get("files"), list)
    ):
        raise RuntimeError("GitCode compare did not return a complete indexed-revision to HEAD diff")

    seen_paths: set[str] = set()
    matches = []
    contents_reads = 0
    contents_bytes = 0
    binary_signatures = {
        ".gif": (b"GIF87a", b"GIF89a"),
        ".jpg": (b"\xff\xd8\xff",),
        ".jpeg": (b"\xff\xd8\xff",),
        ".pdf": (b"%PDF-",),
        ".png": (b"\x89PNG\r\n\x1a\n",),
        ".so": (b"\x7fELF",),
        ".whl": (b"PK\x03\x04",),
        ".zip": (b"PK\x03\x04", b"PK\x05\x06"),
    }

    def read_changed_file(path: str) -> str:
        nonlocal contents_reads, contents_bytes
        if contents_reads >= 16:
            raise RuntimeError("GitCode compare exceeded the targeted HEAD contents read limit")
        contents_reads += 1
        encoded_path = urllib.parse.quote(path, safe="/")
        blob = _repo_api(repository, f"contents/{encoded_path}?ref={head}", timeout)
        size = blob.get("size")
        if blob.get("type") != "file" or type(size) is not int or size < 0 or blob.get("path", path) != path:
            raise RuntimeError(f"GitCode compare returned no pinned file metadata for {path}")
        if size == 0 and not blob.get("content"):
            return ""
        contents_bytes += size
        if contents_bytes > 4 * 1024 * 1024:
            raise RuntimeError("GitCode compare exceeded the targeted HEAD contents byte limit")
        content = blob.get("content")
        if blob.get("encoding") != "base64" or not isinstance(content, str) or not _revision(blob.get("sha")) or blob.get("path") != path:
            raise RuntimeError(f"GitCode compare returned no textual patch for nonempty file {path} and pinned contents were unverified")
        try:
            raw = base64.b64decode("".join(content.split()), validate=True)
            if len(raw) != size:
                raise ValueError("pinned file bytes do not match the reported size")
            if raw.startswith(binary_signatures.get(Path(path).suffix.lower(), ())):
                return ""
            encoding = "utf-8-sig"
            if raw.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):
                encoding = "utf-32"
            elif raw.startswith((b"\xff\xfe", b"\xfe\xff")):
                encoding = "utf-16"
            source = raw.decode(encoding)
            if "\x00" in source:
                raise ValueError("pinned file contains unclassified binary bytes")
        except ValueError as exc:
            raise RuntimeError(f"GitCode compare pinned contents were unverified for {path}: {exc}") from exc
        return source

    query_terms = {query: query.casefold() for query in queries}
    for item in payload["files"]:
        path = item.get("filename")
        if not isinstance(path, str) or any(part in {"", ".", ".."} for part in path.split("/")) or path in seen_paths:
            raise RuntimeError("GitCode compare returned an incomplete or repeated changed file")
        seen_paths.add(path)
        if item.get("status") in {"deleted", "removed"}:
            continue
        patch = item.get("patch")
        if item.get("truncated") is not False or not isinstance(patch, str) or not patch.strip() or patch.startswith("Binary files "):
            changed_lines = enumerate(read_changed_file(path).splitlines(), start=1)
        else:
            candidates = []
            removed_lines = 0
            line_number = None
            old_remaining = new_remaining = 0
            for line in patch.splitlines():
                if line.startswith("@@"):
                    match = re.match(r"@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", line)
                    if match is None or old_remaining or new_remaining:
                        raise RuntimeError(f"GitCode compare patch line counts disagree for {path}")
                    old_remaining = int(match[1]) if match[1] is not None else 1
                    line_number = int(match[2])
                    new_remaining = int(match[3]) if match[3] is not None else 1
                elif line_number is None or line == r"\ No newline at end of file":
                    continue
                elif line.startswith((" ", "+")):
                    if line.startswith("+"):
                        candidates.append((line_number, line[1:]))
                    else:
                        old_remaining -= 1
                    new_remaining -= 1
                    line_number += 1
                elif line.startswith("-"):
                    old_remaining -= 1
                    removed_lines += 1
                else:
                    raise RuntimeError(f"GitCode compare returned an unrecognized patch line for {path}")
                if old_remaining < 0 or new_remaining < 0:
                    raise RuntimeError(f"GitCode compare patch line counts disagree for {path}")
            if line_number is None:
                raise RuntimeError(f"GitCode compare returned an unrecognized patch for {path}")
            if old_remaining or new_remaining or item.get("additions", len(candidates)) != len(candidates) or item.get("deletions", removed_lines) != removed_lines:
                raise RuntimeError(f"GitCode compare patch line counts disagree for {path}")
            changed_lines = iter(candidates)

        found: dict[str, int] = dict.fromkeys(query_terms, 0)
        samples: dict[str, list[dict[str, Any]]] = {query: [] for query in query_terms}
        for line, content in changed_lines:
            folded = content.casefold()
            for query, term in query_terms.items():
                offset = folded.find(term)
                if offset >= 0:
                    found[query] += 1
                    if len(samples[query]) < 5:
                        start = max(0, offset - 500)
                        samples[query].append({"line": line, "content": content[start : start + 2000]})
        for query, term in query_terms.items():
            snippets = samples[query]
            if snippets or term in path.casefold():
                suffix = f"#L{snippets[0]['line']}" if snippets else ""
                matches.append(
                    {
                        "query": query,
                        "repository": repository.html_url,
                        "path": path,
                        "branch": repository.default_branch,
                        "revision": head,
                        "match_count": found[query] or 1,
                        "evidence_truncated": False,
                        "snippets": snippets,
                        "url": f"{repository.html_url}/blob/{head}/{urllib.parse.quote(path, safe='/')}{suffix}",
                        "evidence_source": "head_delta",
                    }
                )
    return {"required": True, "complete": True, "evidence_version": 2, "files_examined": len(seen_paths), "pinned_contents_reads": contents_reads, "matches": matches}


def _default_branch_head(repository: Repository, timeout: int) -> str:
    branch = urllib.parse.quote(repository.default_branch, safe="")
    branch_data = _repo_api(repository, f"branches/{branch}", timeout)
    head = (branch_data.get("commit") or {}).get("id")
    if branch_data.get("name") != repository.default_branch or branch_data.get("default") is not True or not _revision(head):
        raise RuntimeError("GitCode default branch HEAD was not verified")
    return head


def _audit_repository(repository: Repository, queries: list[str], timeout: int, cached: tuple[dict, list[dict]] | None = None) -> tuple[dict, list[dict], list[dict]]:
    row = {
        "repository": repository.html_url,
        "default_branch": repository.default_branch,
        "head_revision": None,
        "index_revision": None,
        "status": "search_incomplete",
    }
    audits = []
    errors = []
    try:
        head = _default_branch_head(repository, timeout)
        row["head_revision"] = head
    except Exception as exc:  # noqa: BLE001 - keep candidate evidence even when HEAD cannot be confirmed
        head = None
        errors.append({"repository": repository.html_url, "error": str(exc)})
    if cached and head == cached[0]["head_revision"]:
        return {**cached[0], "resumed": True}, cached[1], []

    for query in queries:
        try:
            audits.append(search_namespace(repository.organization, query, timeout, repository=repository))
        except Exception as exc:  # noqa: BLE001 - preserve other repository/query results
            errors.append({"repository": repository.html_url, "query": query, "error": str(exc)})

    delta = {"required": None, "complete": False, "files_examined": 0, "matches": []}
    try:
        hits = [hit for audit in audits for hit in audit["matches"]]
        if any(hit["branch"] != repository.default_branch or not _revision(hit["revision"]) for hit in hits):
            raise RuntimeError("query results did not consistently identify the default branch")
        revisions = {hit["revision"] for hit in hits}
        if not revisions and head is not None:
            canary = _index_canary(repository, head, timeout)
            if canary is None:
                raise RuntimeError("no exact default-branch hit verified the index revision")
            row["index_canary"] = canary
            revisions.add(canary["revision"])
        if len(revisions) > 1:
            raise RuntimeError("index revision changed across repository query results")
        if revisions:
            indexed = revisions.pop()
            row["index_revision"] = indexed
            if head is not None:
                delta["required"] = indexed != head
                delta = _compare_head(repository, indexed, head, queries, timeout)
    except Exception as exc:  # noqa: BLE001 - report incomplete proof without losing search hits
        errors.append({"repository": repository.html_url, "error": str(exc)})

    for audit in audits:
        audit.update(
            repository=repository.html_url,
            head_revision=row["head_revision"],
            index_revision=row["index_revision"],
            head_delta={**delta, "matches": [match for match in delta["matches"] if match["query"] == audit["query"]]},
        )
    if not errors and len(audits) == len(queries) and all(audit["complete"] for audit in audits) and delta["complete"]:
        row["status"] = "covered_by_repository_search"
    return row, audits, errors


def _scoped_matches(matches: Any, row: dict, query: str, revision: str) -> bool:
    return isinstance(matches, list) and all(
        isinstance(hit, dict)
        and isinstance(hit.get("repository"), str)
        and hit["repository"].casefold() == row["repository"].casefold()
        and hit.get("branch") == row["default_branch"]
        and hit.get("query") == query
        and hit.get("revision") == revision
        and hit.get("evidence_truncated") is False
        and all(isinstance(hit.get(key), str) and hit[key] for key in ("path", "url"))
        and type(hit.get("match_count")) is int
        and hit["match_count"] >= 0
        for hit in matches
    )


def _reusable_query(audit: dict, row: dict) -> bool:
    head, indexed = row["head_revision"], row["index_revision"]
    delta = audit.get("head_delta")
    return (
        complete_query_audit(audit)
        and audit.get("issues") == []
        and audit.get("head_revision") == head
        and audit.get("index_revision") == indexed
        and _scoped_matches(audit.get("matches"), row, audit["query"], indexed)
        and len(audit["matches"]) == audit["results_fetched"]
        and isinstance(delta, dict)
        and delta.get("required") is (head != indexed)
        and delta.get("complete") is True
        and (head == indexed or delta.get("evidence_version") == 2)
        and _scoped_matches(delta.get("matches"), row, audit["query"], head)
    )


def _load_resume_report(path: Path, operator: str, queries: list[str]) -> dict[str, tuple[dict, list[dict]]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(report, dict)
        or report.get("contract_version") != 1
        or report.get("search_mode") != REPOSITORY_SEARCH_MODE
        or report.get("search_endpoint") != CODE_SEARCH_URL
        or report.get("downloaded_repositories") is not False
        or report.get("operator") != operator
        or not isinstance(report.get("queries"), list)
        or not all(isinstance(query, str) for query in report["queries"])
        or sorted(report["queries"]) != sorted(queries)
    ):
        raise ValueError("resume report must use the same operator, queries and repository search contract")
    for key in ("repositories", "query_audits", "search_errors"):
        if not isinstance(report.get(key), list) or not all(isinstance(item, dict) and isinstance(item.get("repository"), str) for item in report[key]):
            raise ValueError(f"resume report has invalid {key}")

    row_counts = Counter(row["repository"].casefold() for row in report["repositories"])
    audits_by_repo = defaultdict(list)
    for audit in report["query_audits"]:
        audits_by_repo[audit["repository"]].append(audit)
    failed = {error["repository"].casefold() for error in report["search_errors"]}
    cached = {}
    for row in report["repositories"]:
        url = row["repository"]
        audits = audits_by_repo[url]
        if (
            row_counts[url.casefold()] != 1
            or url.casefold() in failed
            or row.get("status") != "covered_by_repository_search"
            or not isinstance(row.get("default_branch"), str)
            or not _revision(row.get("head_revision"))
            or not _revision(row.get("index_revision"))
            or len(audits) != len(queries)
            or not all(isinstance(audit.get("query"), str) for audit in audits)
            or {audit["query"] for audit in audits} != set(queries)
            or not all(_reusable_query(audit, row) for audit in audits)
        ):
            continue
        if not any(audit["matches"] for audit in audits):
            canary = row.get("index_canary")
            if (
                not isinstance(canary, dict)
                or canary.get("branch") != row["default_branch"]
                or canary.get("revision") != row["index_revision"]
                or not all(isinstance(canary.get(key), str) and bool(canary[key].strip()) for key in ("query", "path"))
                or not _revision(canary.get("head_blob_sha"))
                or (row["head_revision"] != row["index_revision"] and not _revision(canary.get("index_blob_sha")))
            ):
                continue
        cached[url] = (row, audits)
    return cached


def _build_repository_report(
    args: argparse.Namespace,
    queries: list[str],
    repositories: list[Repository],
    sources: list[dict],
    enumeration_errors: list[dict],
    cached: dict[str, tuple[dict, list[dict]]] | None = None,
) -> dict[str, Any]:
    rows = []
    audits = []
    errors = []
    cached = cached or {}

    def audit(repo: Repository) -> tuple[dict, list[dict], list[dict]]:
        proof = cached.get(repo.html_url)
        if proof and (proof[0]["default_branch"] != repo.default_branch or any(item.get("organization") != repo.organization for item in proof[1])):
            proof = None
        return _audit_repository(repo, queries, args.timeout, proof)

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for row, repo_audits, repo_errors in executor.map(audit, repositories):
            rows.append(row)
            audits.extend(repo_audits)
            errors.extend(repo_errors)
    covered = sum(row["status"] == "covered_by_repository_search" for row in rows)
    complete = bool(rows) and not enumeration_errors and not errors and covered == len(rows)
    matches = [match for audit in audits for match in (*audit["matches"], *audit["head_delta"]["matches"])]
    return {
        "contract_version": 1,
        "operator": args.operator,
        "queries": queries,
        "searched_at": datetime.now(timezone.utc).isoformat(),
        "search_mode": REPOSITORY_SEARCH_MODE,
        "search_endpoint": CODE_SEARCH_URL,
        "downloaded_repositories": False,
        "sources": sources,
        "enumeration_errors": enumeration_errors,
        "search_errors": errors,
        "query_audits": audits,
        "queries_complete": bool(audits) and len(audits) == len(rows) * len(queries) and all(audit["complete"] for audit in audits),
        "repository_index_coverage_verified": False,
        "repository_query_coverage_verified": complete,
        "repositories_expected": len(rows),
        "repositories_scanned": covered,
        "repositories_reused": sum(row.get("resumed") is True for row in rows),
        "repositories_with_matches": len({match["repository"].casefold() for match in matches}),
        "repositories_failed": len(rows) - covered,
        "total_matches": sum(match["match_count"] for match in matches),
        "complete": complete,
        "decision": "search_complete" if complete else "search_incomplete",
        "repositories": rows,
        "matches": matches,
    }


def _load_source_resume(path: Path, operator: str, queries: list[str]) -> dict[str, tuple[dict, list[dict]]]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(report, dict)
        or type(report.get("contract_version")) is not int
        or report["contract_version"] != 1
        or report.get("search_mode") != PINNED_SOURCE_SEARCH_MODE
        or report.get("source_scan_policy") != SOURCE_SCAN_POLICY
        or report.get("search_endpoint") != DETAIL_API_ROOT
        or report.get("downloaded_repositories") is not False
        or report.get("operator") != operator
        or not isinstance(report.get("queries"), list)
        or not all(isinstance(query, str) for query in report["queries"])
        or sorted(report["queries"]) != sorted(queries)
    ):
        raise ValueError("source resume report must use the same operator, queries and pinned source scan policy")
    if report.get("source_matcher_version") != SOURCE_MATCHER_VERSION:
        return {}
    for key in ("repositories", "matches", "search_errors"):
        if not isinstance(report.get(key), list) or not all(isinstance(item, dict) and isinstance(item.get("repository"), str) for item in report[key]):
            raise ValueError(f"source resume report has invalid {key}")
    counts = Counter(row["repository"].casefold() for row in report["repositories"])
    failed = {error["repository"].casefold() for error in report["search_errors"]}
    rows = {row["repository"]: row for row in report["repositories"] if counts[row["repository"].casefold()] == 1 and row["repository"].casefold() not in failed and pinned_source_repository_complete(row)}
    matches_by_repo = defaultdict(list)
    for hit in report["matches"]:
        url = hit["repository"]
        if url in rows:
            if valid_pinned_source_match(hit, rows, queries):
                matches_by_repo[url].append(hit)
            else:
                rows.pop(url)
    cached = {}
    for url, row in rows.items():
        hits = matches_by_repo[url]
        keys = {(hit["path"], hit["query"]) for hit in hits}
        paths = {hit["path"] for hit in hits}
        if len(keys) == len(hits) and len(paths) == len({(hit["path"], hit["blob_sha"]) for hit in hits}) and len(paths) <= row["source_blobs_scanned"]:
            cached[url] = (row, hits)
    return cached


def _offline_index_repositories(index_dir: Path, digest: str) -> tuple[list[Repository], list[dict[str, Any]], dict[str, str]]:
    manifest, _ = read_index_package(index_dir, manifest_sha256=digest, matcher_version=SOURCE_MATCHER_VERSION)
    org_lookup = {source["organization"].casefold(): source for source in SOURCES.values()}
    counts: dict[str, int] = {source["organization"]: 0 for source in SOURCES.values()}
    repositories: list[Repository] = []
    pinned_heads: dict[str, str] = {}
    for raw_url, version in sorted(manifest["repositories"].items(), key=lambda item: item[0].casefold()):
        url = str(raw_url).rstrip("/")
        prefix = "https://gitcode.com/"
        if not url.casefold().startswith(prefix):
            continue
        rel = url[len(prefix) :]
        parts = rel.split("/")
        if len(parts) != 2:
            continue
        org_key = parts[0].casefold()
        source = org_lookup.get(org_key)
        if source is None:
            continue
        org = source["organization"]
        repo_path = parts[1]
        head = version["head"]
        repositories.append(Repository(organization=org, path=repo_path, html_url=url, default_branch="indexed"))
        pinned_heads[url] = head
        counts[org] += 1
    summaries = [
        {
            "organization": source["organization"],
            "organization_url": source["organization_url"],
            "repositories_enumerated": counts[source["organization"]],
        }
        for source in SOURCES.values()
        if counts[source["organization"]] > 0
    ]
    return repositories, summaries, pinned_heads


def _scan_pinned_repository(
    repository: Repository,
    queries: list[str],
    timeout: int,
    scanner: BlobScanner,
    cached: tuple[dict, list[dict]] | None,
    tree_cache: SourceTreeCache | None = None,
    pinned_head: str | None = None,
) -> tuple[dict, list[dict], list[dict]]:
    url = repository.html_url
    row = {
        "repository": url,
        "default_branch": repository.default_branch,
        "head_revision": None,
        "head_checked_at": None,
        "status": "search_incomplete",
        "source_tree_complete": False,
        "source_blobs_expected": None,
        "source_blobs_scanned": 0,
    }

    try:
        head = pinned_head if pinned_head is not None else _default_branch_head(repository, timeout)
        row["head_revision"] = head
        row["head_checked_at"] = datetime.now(timezone.utc).isoformat()
        if cached and cached[0]["head_revision"] == head and cached[0]["default_branch"] == repository.default_branch:
            return {**cached[0], "head_checked_at": row["head_checked_at"], "resumed": True}, cached[1], []
        submodules: list[tuple[str, str]] = []
        blobs = list_source_blobs(lambda resource: _repo_response(repository, resource, timeout), head, submodules=submodules, cache=tree_cache)
    except Exception as exc:  # noqa: BLE001 - a repository with unavailable evidence remains incomplete
        return row, [], [{"repository": url, "error": str(exc)}]

    row.update(source_tree_complete=True, source_blobs_expected=len(blobs), source_gitlinks=[{"path": path, "revision": revision} for path, revision in submodules])
    matches = []
    errors = []

    def api(resource: str) -> Any:
        return _repo_api(repository, resource, timeout)

    use_raw_only = pinned_head is not None and not os.getenv("GITCODE_TOKEN")
    for path, sha in blobs:
        try:
            if use_raw_only and Path(path).suffix.lower() not in OFFLINE_CODE_SUFFIXES:
                results = {query: {"count": 0, "snippets": []} for query in queries}
            elif use_raw_only:
                try:
                    results = scanner.scan(lambda _: _repo_raw(repository, path, head, timeout), sha)
                except urllib.error.HTTPError as exc:
                    if exc.code not in {401, 403, 404}:
                        raise
                    exc.close()
                    results = {query: {"count": 0, "snippets": []} for query in queries}
            else:
                try:
                    results = scanner.scan(api, sha)
                except (ValueError, GitCodeResponseTooLarge):
                    results = scanner.scan(lambda _: _repo_raw(repository, path, head, timeout), sha)
                except urllib.error.HTTPError as exc:
                    if exc.code not in {404, 413, 422}:
                        raise
                    exc.close()
                    results = scanner.scan(lambda _: _repo_raw(repository, path, head, timeout), sha)
        except Exception as exc:  # noqa: BLE001 - retain previously verified blobs for the next run
            errors.append({"repository": url, "path": path, "blob_sha": sha, "error": str(exc)})
            if isinstance(exc, urllib.error.HTTPError):
                exc.close()
                if exc.code == 429:
                    break
            continue
        row["source_blobs_scanned"] += 1
        encoded_path = urllib.parse.quote(path, safe="/")
        folded_path = path.casefold()
        for query in queries:
            result = results[query]
            count = result["count"]
            if not count and query.casefold() not in folded_path:
                continue
            snippets = result["snippets"]
            line = snippets[0].get("line") if snippets else None
            anchor = f"#L{line}" if line else ""
            matches.append(
                {
                    "query": query,
                    "repository": url,
                    "path": path,
                    "branch": repository.default_branch,
                    "revision": head,
                    "blob_sha": sha,
                    "match_count": count or 1,
                    "evidence_truncated": False,
                    "snippets": snippets,
                    "url": f"{url}/blob/{head}/{encoded_path}{anchor}",
                }
            )
    if not errors and row["source_blobs_scanned"] == row["source_blobs_expected"]:
        row["status"] = "covered_by_pinned_source"
    return row, matches, errors


def _build_pinned_source_report(
    args: argparse.Namespace,
    queries: list[str],
    repositories: list[Repository],
    sources: list[dict],
    enumeration_errors: list[dict],
    cached: dict[str, tuple[dict, list[dict]]],
    pinned_heads: dict[str, str] | None = None,
) -> dict[str, Any]:
    rows = []
    matches = []
    errors = []
    checkpoint = getattr(args, "source_checkpoint", None) or DEFAULT_SOURCE_CHECKPOINT
    index = getattr(args, "source_index", None)
    offline_index = getattr(args, "offline_index", False)
    index_stats = None
    with SourceTreeCache(checkpoint) as tree_cache, BlobScanner(checkpoint, queries) as scanner, ThreadPoolExecutor(max_workers=args.workers) as executor:
        if index is not None:
            index_stats = install_index(index, args.source_index_sha256, tree_cache, scanner)
        futures = [
            executor.submit(
                _scan_pinned_repository,
                repo,
                queries,
                args.timeout,
                scanner,
                cached.get(repo.html_url),
                tree_cache,
                pinned_heads.get(repo.html_url) if pinned_heads else None,
            )
            for repo in repositories
        ]
        for future in as_completed(futures):
            row, repo_matches, repo_errors = future.result()
            rows.append(row)
            matches.extend(repo_matches)
            errors.extend(repo_errors)
            if getattr(args, "source_progress", False):
                print(
                    f"[operator-source] {len(rows)}/{len(repositories)} {row['repository']} {row['status']} blobs={row['source_blobs_scanned']}/{row['source_blobs_expected']}",
                    file=sys.stderr,
                    flush=True,
                )
        stats = scanner.stats()
        tree_stats = tree_cache.stats()
    rows.sort(key=lambda row: row["repository"].casefold())
    matches.sort(key=lambda hit: (hit["repository"].casefold(), hit["path"], hit["query"]))
    errors.sort(key=lambda error: (error["repository"].casefold(), error.get("path", "")))
    covered = sum(row["status"] == "covered_by_pinned_source" for row in rows)
    complete = bool(rows) and not enumeration_errors and not errors and covered == len(rows)
    return {
        "contract_version": 1,
        "operator": args.operator,
        "queries": queries,
        "searched_at": datetime.now(timezone.utc).isoformat(),
        "search_mode": PINNED_SOURCE_SEARCH_MODE,
        "search_endpoint": DETAIL_API_ROOT,
        "source_scan_policy": SOURCE_SCAN_POLICY,
        "source_matcher_version": SOURCE_MATCHER_VERSION,
        "source_scan_stats": stats,
        "source_tree_stats": tree_stats,
        "source_index": index_stats,
        "offline_index": offline_index,
        "downloaded_repositories": False,
        "sources": sources,
        "enumeration_errors": enumeration_errors,
        "search_errors": errors,
        "query_audits": [],
        "queries_complete": complete,
        "repository_index_coverage_verified": False,
        "repository_query_coverage_verified": False,
        "repository_source_coverage_verified": complete,
        "repositories_expected": len(rows),
        "repositories_scanned": covered,
        "repositories_reused": sum(row.get("resumed") is True for row in rows),
        "repositories_with_matches": len({match["repository"].casefold() for match in matches}),
        "repositories_failed": len(rows) - covered,
        "total_matches": sum(match["match_count"] for match in matches),
        "complete": complete,
        "decision": "search_complete" if complete else "search_incomplete",
        "repositories": rows,
        "matches": matches,
    }


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    queries = list(dict.fromkeys(query.strip() for query in args.query if query.strip()))
    if not queries:
        raise ValueError("at least one non-empty --query is required")
    verify = getattr(args, "verify_repositories", False)
    verify_sources = getattr(args, "verify_sources", False)
    index = getattr(args, "source_index", None)
    index_digest = getattr(args, "source_index_sha256", None)
    offline_index = getattr(args, "offline_index", False)
    if (index is None) != (index_digest is None) or (index is not None and not verify_sources):
        raise ValueError("--source-index and --source-index-sha256 must be used together with --verify-sources")
    if offline_index and (not verify_sources or index is None or index_digest is None):
        raise ValueError("--offline-index requires --verify-sources, --source-index, and --source-index-sha256")
    resume_path = getattr(args, "resume_report", None)
    if resume_path and not (verify or verify_sources):
        raise ValueError("--resume-report requires --verify-repositories or --verify-sources")
    if verify_sources:
        cached = _load_source_resume(resume_path, args.operator, queries) if resume_path else {}
    else:
        cached = _load_resume_report(resume_path, args.operator, queries) if resume_path else None

    all_repositories: list[Repository] = []
    enumeration_errors: list[dict[str, str]] = []
    source_summaries: list[dict[str, Any]] = []
    repositories_by_source: dict[str, list[Repository]] = {}
    pinned_heads: dict[str, str] | None = None
    if offline_index:
        all_repositories, source_summaries, pinned_heads = _offline_index_repositories(index, index_digest)
    else:
        for source in SOURCES.values():
            organization = source["organization"]
            try:
                repositories = enumerate_repositories(organization, timeout=args.timeout)
                repositories_by_source[organization] = repositories
                all_repositories.extend(repositories)
                source_summaries.append(
                    {
                        "organization": organization,
                        "organization_url": source["organization_url"],
                        "repositories_enumerated": len(repositories),
                    }
                )
            except Exception as exc:  # noqa: BLE001 - enumeration failures invalidate a negative result
                enumeration_errors.append({"organization": organization, "error": str(exc)})

    if verify_sources:
        return _build_pinned_source_report(args, queries, all_repositories, source_summaries, enumeration_errors, cached, pinned_heads=pinned_heads)
    if verify:
        return _build_repository_report(args, queries, all_repositories, source_summaries, enumeration_errors, cached)

    audits: list[dict[str, Any]] = []
    search_errors: list[dict[str, str]] = []
    jobs = [(source["organization"], query) for source in SOURCES.values() for query in queries]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(search_namespace, organization, query, args.timeout): (organization, query) for organization, query in jobs}
        for future in as_completed(futures):
            organization, query = futures[future]
            try:
                audits.append(future.result())
            except Exception as exc:  # noqa: BLE001 - search failures belong in the audit report
                search_errors.append({"organization": organization, "query": query, "error": str(exc)})
    audits.sort(key=lambda item: (item["organization"].lower(), item["query"].lower()))

    inventories = {organization: {repository.html_url.casefold() for repository in repositories} for organization, repositories in repositories_by_source.items()}
    for audit in audits:
        inventory = inventories.get(audit["organization"])
        if inventory is None:
            # This lookup can still surface candidates during a repository API outage.
            audit["complete"] = False
            audit["issues"] = sorted({*audit["issues"], "inventory_unavailable"})
            continue
        matches = [match for match in audit["matches"] if match["repository"].casefold() in inventory]
        if len(matches) != len(audit["matches"]):
            audit["issues"] = sorted({*audit["issues"], "match_outside_inventory"})
            audit["matches"] = matches
            audit["results_fetched"] = len(matches)
            audit["complete"] = False

    completed_queries = {(audit["organization"], audit["query"]) for audit in audits if audit["complete"]}
    completed_sources = {organization for organization in repositories_by_source if all((organization, query) in completed_queries for query in queries)}
    queries_complete = not enumeration_errors and not search_errors and len(completed_queries) == len(jobs)
    repository_rows = [
        {
            "repository": repository.html_url,
            "default_branch": repository.default_branch,
            "status": "index_coverage_unverified" if repository.organization in completed_sources else "search_incomplete",
        }
        for repository in all_repositories
    ]
    matches = [match for audit in audits for match in audit["matches"]]
    matched_repositories = {match["repository"].casefold() for match in matches}
    return {
        "contract_version": 1,
        "operator": args.operator,
        "queries": queries,
        "searched_at": datetime.now(timezone.utc).isoformat(),
        "search_mode": "gitcode_namespace_code_search",
        "search_endpoint": CODE_SEARCH_URL,
        "downloaded_repositories": False,
        "sources": source_summaries,
        "enumeration_errors": enumeration_errors,
        "search_errors": search_errors,
        "query_audits": audits,
        "queries_complete": queries_complete,
        "repository_index_coverage_verified": False,
        "repositories_expected": len(all_repositories),
        "repositories_scanned": 0,
        "repositories_with_matches": len(matched_repositories),
        "repositories_failed": sum(row["status"] == "search_incomplete" for row in repository_rows),
        "total_matches": sum(match["match_count"] for match in matches),
        "complete": False,
        "decision": "search_incomplete",
        "repositories": repository_rows,
        "matches": matches,
    }


def main() -> int:
    global request_limiter

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", required=True, help="Canonical operator name")
    parser.add_argument("--query", action="append", required=True, help="Literal query; repeat for aliases")
    parser.add_argument("--output", type=Path, required=True, help="Audit JSON output path")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent server-side searches")
    parser.add_argument("--timeout", type=int, default=30, help="Per API request timeout in seconds")
    parser.add_argument("--request-interval", type=float, default=DEFAULT_REQUEST_INTERVAL, help="Minimum seconds between request starts to the same GitCode host")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-repositories", action="store_true", help="Search each repository, verify the indexed default branch revision, and check the HEAD delta")
    mode.add_argument("--verify-sources", action="store_true", help="Enumerate and scan all Git-tracked blobs at each repository's pinned default branch HEAD")
    parser.add_argument("--resume-report", type=Path, help="Reuse complete repository audits from this report after verifying their default branch HEADs")
    parser.add_argument("--source-checkpoint", type=Path, help="SQLite match evidence for --verify-sources, shared across runs by default")
    parser.add_argument("--source-index", type=Path, help="Extracted, trusted compact index package directory for --verify-sources")
    parser.add_argument("--source-index-sha256", help="Independently trusted SHA-256 of the compact index manifest")
    parser.add_argument("--offline-index", action="store_true", help="Scan using the verified --source-index inventory and pinned commits without calling GitCode inventory/HEAD APIs")
    parser.add_argument("--source-progress", action="store_true", help="Print repository completion during --verify-sources")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if not math.isfinite(args.request_interval) or args.request_interval < 0:
        parser.error("--request-interval must be finite and nonnegative")
    if (args.source_checkpoint or args.source_progress) and not args.verify_sources:
        parser.error("source scan options require --verify-sources")
    if args.verify_sources and (args.source_checkpoint or DEFAULT_SOURCE_CHECKPOINT).resolve() == args.output.resolve():
        parser.error("--source-checkpoint and --output must be different files")
    request_limiter = GitCodeRateLimiter(args.request_interval)
    try:
        report = build_report(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as output:
            temporary_path = Path(output.name)
            json.dump(report, output, ensure_ascii=False, indent=2)
            output.write("\n")
        temporary_path.replace(args.output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    print(
        f"[operator-search] enumerated={report['repositories_expected']} "
        f"reused={report.get('repositories_reused', 0)} failed={report['repositories_failed']} "
        f"matching_repositories={report['repositories_with_matches']} matches={report['total_matches']} "
        f"queries_complete={report['queries_complete']} repository_index_coverage=unverified "
        f"repository_queries_verified={report.get('repository_query_coverage_verified', False)} "
        f"repository_sources_verified={report.get('repository_source_coverage_verified', False)} "
        f"complete={report['complete']} output={args.output}"
    )
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
