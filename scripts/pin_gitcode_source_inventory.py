#!/usr/bin/env python3
"""Lock the public Ascend and CANN repository inventory for a full index build."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import monotonic, sleep
from urllib.parse import quote

try:
    from scripts import search_operator_communities as search
except ModuleNotFoundError:
    import search_operator_communities as search


def _git_head(stdout: str) -> tuple[str, str] | None:
    branches, commits = [], []
    for line in stdout.splitlines():
        value, separator, ref = line.partition("\t")
        if not separator or ref != "HEAD":
            continue
        if value.startswith("ref: refs/heads/"):
            branches.append(value.removeprefix("ref: refs/heads/"))
        elif search._revision(value):
            commits.append(value)
    return (branches[0], commits[0]) if len(branches) == len(commits) == 1 and branches[0] else None


def _new_inventory(timeout: int) -> dict:
    sources = []
    rows = []
    for source in search.SOURCES.values():
        repositories = search.enumerate_repositories(source["organization"], timeout)
        sources.append(source | {"repositories_enumerated": len(repositories)})
        rows.extend({"repository": repo.html_url, "default_branch": repo.default_branch, "head_revision": None} for repo in repositories)
    if not rows or len({row["repository"].casefold() for row in rows}) != len(rows):
        raise ValueError("public inventory is empty or contains duplicate repositories")
    return {"schema_version": 1, "pinned_at": datetime.now(timezone.utc).isoformat(), "sources": sources, "repositories": rows}


def pin_inventory(path: Path, *, workers: int, timeout: int, resume: bool = False) -> dict:
    if path.exists() and not resume:
        raise ValueError("inventory already exists; use --resume to fill unresolved HEADs")
    inventory = json.loads(path.read_text(encoding="utf-8")) if path.exists() else _new_inventory(timeout)
    if inventory.get("schema_version") != 1 or not isinstance(inventory.get("repositories"), list) or not inventory["repositories"]:
        raise ValueError("invalid pinned source inventory")

    env = {name: value for name, value in os.environ.items() if not name.startswith("GIT_") and name != "GITCODE_TOKEN"}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_ALLOW_PROTOCOL="https", GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    lock = Lock()
    next_request = 0.0

    def pin(row: dict) -> dict:
        nonlocal next_request
        url = row["repository"]
        namespace, _, name = url.rpartition("/")
        scopes = {source["organization_url"].casefold(): source["organization"] for source in search.SOURCES.values()}
        if namespace.casefold() not in scopes or name in {"", ".", ".."} or Path(name).name != name or any(character in name for character in "?#%\\"):
            raise ValueError("inventory contains an invalid community repository URL")
        if search._revision(row.get("head_revision")):
            return row
        repo = search.Repository(scopes[namespace.casefold()], name, url, row["default_branch"])
        for attempt in range(2):
            with lock:
                delay = next_request - monotonic()
                if delay > 0:
                    sleep(delay)
                next_request = monotonic() + 0.23
            try:
                result = subprocess.run(
                    ["git", "-c", "credential.helper=", "-c", "http.followRedirects=false", "ls-remote", "--symref", f"{namespace}/{quote(name)}.git", "HEAD"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    check=True,
                )
                if head := _git_head(result.stdout):
                    return {"repository": url, "default_branch": head[0], "head_revision": head[1], "pin_method": "git_ls_remote"}
            except (OSError, subprocess.SubprocessError):
                sleep(1 + attempt)
        try:
            revision = search._default_branch_head(repo, timeout)
        except Exception as exc:  # noqa: BLE001 - record unresolved repositories for continuation
            return {**row, "head_revision": None, "error": str(exc)}
        return {"repository": url, "default_branch": repo.default_branch, "head_revision": revision, "pin_method": "gitcode_openapi"}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = sorted(executor.map(pin, inventory["repositories"]), key=lambda row: row["repository"].casefold())
    errors = [row for row in rows if not row["head_revision"]]
    inventory.update(repositories=rows, repositories_expected=len(rows), repositories_pinned=len(rows) - len(errors), errors=errors)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            json.dump(inventory, output, ensure_ascii=False, indent=2)
            output.write("\n")
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return inventory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.timeout) < 1:
        parser.error("workers and timeout must be positive")
    try:
        inventory = pin_inventory(args.output, workers=args.workers, timeout=args.timeout, resume=args.resume)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"[gitcode-pin] {exc}\n")
    print(f"[gitcode-pin] {inventory['repositories_pinned']}/{inventory['repositories_expected']} HEADs pinned, report={args.output}")
    return int(bool(inventory["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
