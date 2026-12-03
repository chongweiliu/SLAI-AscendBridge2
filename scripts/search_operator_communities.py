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
import os
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
CANARY_SUBDIRECTORIES = {"csrc", "docs", "examples", "include", "kernels", "op_kernel", "ops", "python", "src", "tests"}


@dataclass(frozen=True)
class Repository:
    organization: str
    path: str
    html_url: str
    default_branch: str


def _request_json(url: str, timeout: int) -> tuple[Any, dict[str, str]]:
    headers = {
        "Accept": "application/json",
        "Referer": "https://gitcode.com/",
        "User-Agent": "SLAI-AscendBridge2-operator-search/1",
    }
    detail_request = url.startswith(DETAIL_API_ROOT + "/")
    request = urllib.request.Request(url, headers=headers)
    if detail_request and (token := os.getenv("GITCODE_TOKEN")):
        request.add_unredirected_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if detail_request:
            body = response.read(DETAIL_RESPONSE_LIMIT + 1)
            if len(body) > DETAIL_RESPONSE_LIMIT:
                raise RuntimeError("GitCode detail response exceeded the audit size limit")
            payload = json.loads(body)
        else:
            payload = json.load(response)
        return payload, {key.lower(): value for key, value in response.headers.items()}


def enumerate_repositories(organization: str, timeout: int = 30) -> list[Repository]:
    repositories: list[Repository] = []
    page = 1
    expected_total: int | None = None
    while True:
        query = urllib.parse.urlencode({"page": page, "per_page": PAGE_SIZE, "type": "all"})
        payload, headers = _request_json(f"{API_ROOT}/orgs/{organization}/repos?{query}", timeout)
        if not isinstance(payload, list):
            raise TypeError(f"unexpected repository response for {organization}: {type(payload).__name__}")
        if expected_total is None and headers.get("total_count"):
            expected_total = int(headers["total_count"])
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
    if expected_total is not None and len(repositories) != expected_total:
        raise RuntimeError(f"repository pagination incomplete for {organization}: expected {expected_total}, got {len(repositories)}")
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


def _repo_api(repository: Repository, resource: str, timeout: int) -> Any:
    scope = urllib.parse.quote(f"{repository.organization}/{repository.path}", safe="/")
    return _request_json(f"{DETAIL_API_ROOT}/repos/{scope}/{resource}", timeout)[0]


def _revision(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", value) is not None


def _index_canary(repository: Repository, head: str, timeout: int) -> dict[str, Any] | None:
    """Find a searchable token from a bounded HEAD file sample."""

    def find_hit(entries: list[dict]) -> dict[str, Any] | None:
        paths = [row["path"] for row in entries if row["type"] == "blob" and Path(row["path"]).suffix in SOURCE_SUFFIXES]
        paths.sort(key=lambda path: (Path(path).suffix in {".md", ".rst", ".txt"}, path.count("/"), path))
        for path in paths[:2]:
            encoded_path = urllib.parse.quote(path, safe="/")
            blob = _repo_api(repository, f"contents/{encoded_path}?ref={head}", timeout)
            if blob.get("encoding") != "base64" or not isinstance(blob.get("content"), str) or blob.get("size", 0) > 256_000:
                continue
            source = base64.b64decode(blob["content"]).decode("utf-8", errors="replace")
            tokens = set(re.findall(r"\b[A-Za-z][A-Za-z_0-9]{11,}\b", source))
            for token in sorted(tokens, key=lambda word: ("_" not in word, -len(word), word))[:3]:
                audit = search_namespace(repository.organization, token, timeout, repository=repository)
                for hit in audit["matches"]:
                    if hit["path"] == path and hit["branch"] == repository.default_branch and _revision(hit["revision"]):
                        return {"query": token, "path": path, "branch": hit["branch"], "revision": hit["revision"], "head_blob_sha": blob.get("sha")}
        return None

    root = _repo_api(repository, f"git/trees/{head}?per_page=100&page=1", timeout)["tree"]
    if canary := find_hit(root):
        return canary
    preferred_dirs = [row["path"] for row in root if row["type"] == "tree" and row["path"] in CANARY_SUBDIRECTORIES]
    for directory in preferred_dirs[:2]:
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
    for item in payload["files"]:
        path = item.get("filename")
        if not isinstance(path, str) or not path or path in seen_paths or item.get("truncated") is not False:
            raise RuntimeError("GitCode compare returned an incomplete or repeated changed file")
        seen_paths.add(path)
        if item.get("status") in {"deleted", "removed"}:
            continue
        patch = item.get("patch")
        if not isinstance(patch, str) or not patch.strip():
            if item.get("additions") != 0 or item.get("deletions") != 0:
                raise RuntimeError(f"GitCode compare returned no textual patch for {path}")
            encoded_path = urllib.parse.quote(path, safe="/")
            blob = _repo_api(repository, f"contents/{encoded_path}?ref={head}", timeout)
            if blob.get("type") != "file" or blob.get("size") != 0:
                raise RuntimeError(f"GitCode compare returned no textual patch for nonempty file {path}")
            patch = ""

        added_lines = []
        removed_lines = 0
        line_number = None
        for line in patch.splitlines():
            if match := re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", line):
                line_number = int(match[1])
            elif line_number is not None and line.startswith((" ", "+")):
                if line.startswith("+"):
                    added_lines.append({"line": line_number, "content": line[1:]})
                line_number += 1
            elif line_number is not None and line.startswith("-"):
                removed_lines += 1
        if patch and line_number is None:
            raise RuntimeError(f"GitCode compare returned an unrecognized patch for {path}")
        if item.get("additions", len(added_lines)) != len(added_lines) or item.get("deletions", removed_lines) != removed_lines:
            raise RuntimeError(f"GitCode compare patch line counts disagree for {path}")

        for query in queries:
            snippets = [row for row in added_lines if query.casefold() in row["content"].casefold()]
            if snippets or query.casefold() in path.casefold():
                suffix = f"#L{snippets[0]['line']}" if snippets else ""
                matches.append(
                    {
                        "query": query,
                        "repository": repository.html_url,
                        "path": path,
                        "branch": repository.default_branch,
                        "revision": head,
                        "match_count": len(snippets) or 1,
                        "evidence_truncated": False,
                        "snippets": snippets,
                        "url": f"{repository.html_url}/blob/{head}/{urllib.parse.quote(path, safe='/')}{suffix}",
                        "evidence_source": "head_delta",
                    }
                )
    return {"required": True, "complete": True, "files_examined": len(seen_paths), "matches": matches}


def _audit_repository(repository: Repository, queries: list[str], timeout: int) -> tuple[dict, list[dict], list[dict]]:
    row = {
        "repository": repository.html_url,
        "default_branch": repository.default_branch,
        "head_revision": None,
        "index_revision": None,
        "status": "search_incomplete",
    }
    audits = []
    errors = []
    for query in queries:
        try:
            audits.append(search_namespace(repository.organization, query, timeout, repository=repository))
        except Exception as exc:  # noqa: BLE001 - preserve other repository/query results
            errors.append({"repository": repository.html_url, "query": query, "error": str(exc)})

    delta = {"required": None, "complete": False, "files_examined": 0, "matches": []}
    try:
        branch = urllib.parse.quote(repository.default_branch, safe="")
        branch_data = _repo_api(repository, f"branches/{branch}", timeout)
        head = (branch_data.get("commit") or {}).get("id")
        if branch_data.get("name") != repository.default_branch or branch_data.get("default") is not True or not _revision(head):
            raise RuntimeError("GitCode default branch HEAD was not verified")
        row["head_revision"] = head

        hits = [hit for audit in audits for hit in audit["matches"]]
        if any(hit["branch"] != repository.default_branch or not _revision(hit["revision"]) for hit in hits):
            raise RuntimeError("query results did not consistently identify the default branch")
        revisions = {hit["revision"] for hit in hits}
        if not revisions:
            canary = _index_canary(repository, head, timeout)
            if canary is None:
                raise RuntimeError("no exact default-branch hit verified the index revision")
            row["index_canary"] = canary
            revisions.add(canary["revision"])
        if len(revisions) != 1:
            raise RuntimeError("index revision changed across repository query results")
        indexed = revisions.pop()
        row["index_revision"] = indexed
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


def _build_repository_report(args: argparse.Namespace, queries: list[str], repositories: list[Repository], sources: list[dict], enumeration_errors: list[dict]) -> dict[str, Any]:
    rows = []
    audits = []
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for row, repo_audits, repo_errors in executor.map(lambda repo: _audit_repository(repo, queries, args.timeout), repositories):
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
        "search_mode": "gitcode_repository_code_search",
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

    all_repositories: list[Repository] = []
    enumeration_errors: list[dict[str, str]] = []
    source_summaries: list[dict[str, Any]] = []
    repositories_by_source: dict[str, list[Repository]] = {}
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

    if getattr(args, "verify_repositories", False):
        return _build_repository_report(args, queries, all_repositories, source_summaries, enumeration_errors)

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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator", required=True, help="Canonical operator name")
    parser.add_argument("--query", action="append", required=True, help="Literal query; repeat for aliases")
    parser.add_argument("--output", type=Path, required=True, help="Audit JSON output path")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent server-side searches")
    parser.add_argument("--timeout", type=int, default=30, help="Per API request timeout in seconds")
    parser.add_argument("--verify-repositories", action="store_true", help="Search each repository, verify the indexed default branch revision, and check the HEAD delta")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    report = build_report(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[operator-search] enumerated={report['repositories_expected']} "
        f"matching_repositories={report['repositories_with_matches']} matches={report['total_matches']} "
        f"queries_complete={report['queries_complete']} repository_index_coverage=unverified "
        f"repository_queries_verified={report.get('repository_query_coverage_verified', False)} "
        f"complete={report['complete']} output={args.output}"
    )
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
