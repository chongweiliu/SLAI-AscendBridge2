#!/usr/bin/env python3
"""Collect compact source packages for a locked public GitCode inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

try:
    from scripts.build_gitcode_source_index import Snapshot, _canonical_repository, build_source_index
    from scripts.gitcode_blob_scan import SOURCE_MATCHER_VERSION
    from scripts.gitcode_index_pack import MANIFEST_NAME, MAX_MANIFEST_BYTES, read_index_package
except ModuleNotFoundError:
    from build_gitcode_source_index import Snapshot, _canonical_repository, build_source_index
    from gitcode_blob_scan import SOURCE_MATCHER_VERSION
    from gitcode_index_pack import MANIFEST_NAME, MAX_MANIFEST_BYTES, read_index_package

_COMMIT = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
_SIDECAR = "manifest.sha256"


@dataclass(frozen=True)
class RepositoryPin:
    url: str
    branch: str
    commit: str

    def directory(self, packages: Path) -> Path:
        owner, name = self.url.split("/")[-2:]
        return packages / owner / name


class GitCommandFailure(RuntimeError):
    pass


def _inventory(path: Path) -> list[RepositoryPin]:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("repositories") if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError("inventory must contain a nonempty repositories list")
    result = []
    seen = set()
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"invalid inventory repository at row {index}")
        url, branch, commit = row.get("repository"), row.get("default_branch"), row.get("head_revision")
        if not isinstance(url, str) or not isinstance(branch, str) or not branch.strip() or not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
            raise ValueError(f"invalid repository URL, branch or pinned commit at inventory row {index}")
        canonical = _canonical_repository(url)
        if url.casefold() != canonical.casefold() or not canonical.isascii() or canonical.casefold() in seen:
            raise ValueError(f"noncanonical or duplicate repository at inventory row {index}")
        seen.add(canonical.casefold())
        result.append(RepositoryPin(canonical, branch, commit))
    return result


def _git_environment(home: Path) -> dict[str, str]:
    # Git is intentionally anonymous. An isolated HOME also disables .netrc
    # and per-user Git/curl config without relying on their installed defaults.
    return {
        "PATH": os.environ.get("PATH", os.defpath),
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(home),
        "CURL_HOME": str(home),
        "LC_ALL": "C",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_ALLOW_PROTOCOL": "https",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "/bin/false",
        "GIT_NO_LAZY_FETCH": "1",
    }


def _run_git(args: list[str], *, env: dict[str, str], timeout: float) -> bytes:
    cmd = ["git", "--no-replace-objects", "-c", "credential.helper=", "-c", "http.followRedirects=false", *args]
    with subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            # Kill remote-https and any other descendants, not just the git
            # parent that spawned them. Do not reuse this temporary repository.
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise GitCommandFailure(f"Git command timed out after {timeout:g}s") from None
    if process.returncode:
        message = b" ".join(stderr.split())[-400:].decode("utf-8", errors="replace")
        message = re.sub(r"[\x00-\x1f\x7f]", " ", message)
        raise GitCommandFailure(f"Git exited {process.returncode}" + (f": {message}" if message else ""))
    return stdout


def _fetch_snapshot(pin: RepositoryPin, workspace: Path, *, timeout: float) -> Snapshot:
    home = workspace / "home"
    home.mkdir()
    env = _git_environment(home)
    repo = workspace / "snapshot.git"
    object_format = "sha1" if len(pin.commit) == 40 else "sha256"
    _run_git(["init", "--quiet", "--bare", "--template=", f"--object-format={object_format}", str(repo)], env=env, timeout=min(timeout, 30.0))
    _run_git(
        ["-C", str(repo), "fetch", "--quiet", "--depth=1", "--no-tags", "--no-recurse-submodules", "--no-auto-maintenance", "--", pin.url + ".git", pin.commit],
        env=env,
        timeout=timeout,
    )
    git_args = ["-C", str(repo), "rev-parse", "--verify"]
    fetched = _run_git([*git_args, "FETCH_HEAD"], env=env, timeout=min(timeout, 30.0)).strip()
    commit = _run_git([*git_args, "FETCH_HEAD^{commit}"], env=env, timeout=min(timeout, 30.0)).strip()
    if fetched != pin.commit.encode("ascii") or fetched != commit:
        raise ValueError("FETCH_HEAD is not the exact inventory commit")
    return Snapshot(pin.url, pin.commit, repo)


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        scratch = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            scratch.replace(path)
        finally:
            scratch.unlink(missing_ok=True)


def _read_manifest_digest(package: Path) -> str:
    manifest = package / MANIFEST_NAME
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("package does not have a regular manifest file")
    with manifest.open("rb") as stream:
        body = stream.read(MAX_MANIFEST_BYTES + 1)
    if len(body) > MAX_MANIFEST_BYTES:
        raise ValueError("package manifest exceeds its size limit")
    return hashlib.sha256(body).hexdigest()


def _verify_package(package: Path, pin: RepositoryPin, digest: str) -> None:
    manifest, records = read_index_package(package, manifest_sha256=digest, matcher_version=SOURCE_MATCHER_VERSION)
    repositories = manifest["repositories"]
    if set(repositories) != {pin.url} or repositories[pin.url]["head"] != pin.commit:
        raise ValueError("existing package pins a different repository or commit")
    for _ in records:
        pass  # The reader verifies every compressed shard and tree record.


def _resume_existing(package: Path, pin: RepositoryPin) -> None:
    digest = _read_manifest_digest(package)
    sidecar = package / _SIDECAR
    if sidecar.is_symlink() or (sidecar.exists() and not sidecar.is_file()):
        raise ValueError("package digest sidecar is not a regular file")
    has_sidecar = sidecar.is_file()
    if has_sidecar:
        with sidecar.open("rb") as stream:
            recorded = stream.read(129)
        if len(recorded) > 128 or re.fullmatch(rb"[0-9a-f]{64}(?:  manifest\.json)?[\r\n]*", recorded) is None or recorded[:64] != digest.encode("ascii"):
            raise ValueError("package digest sidecar does not match the manifest")
    _verify_package(package, pin, digest)
    if not has_sidecar:
        _write_atomic(sidecar, (digest + "\n").encode("ascii"))


def _collect(pin: RepositoryPin, args: argparse.Namespace) -> str:
    package = pin.directory(args.packages)
    if package.is_symlink() or package.parent.is_symlink():
        raise ValueError("package directory or organization directory is a symlink")
    if package.exists():
        _resume_existing(package, pin)
        return "reused"

    for attempt in range(1, args.retry + 1):
        try:
            with tempfile.TemporaryDirectory(prefix="gitcode-", dir=args.scratch_dir) as temporary:
                snapshot = _fetch_snapshot(pin, Path(temporary), timeout=args.fetch_timeout)
                # Git identity and hashes are rechecked by the offline builder.
                digest = build_source_index([snapshot], package)
        except GitCommandFailure as exc:
            if attempt == args.retry:
                raise
            delay = min(2 ** min(attempt - 1, 5), 30)
            print(f"[gitcode-collect] {pin.url} fetch attempt {attempt}/{args.retry} failed ({exc}); retrying in {delay}s", file=sys.stderr, flush=True)
            time.sleep(delay)
        else:
            _write_atomic(package / _SIDECAR, (digest + "\n").encode("ascii"))
            return "built"
    raise AssertionError("at least one fetch attempt is required")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True, help="Locked public repository inventory JSON")
    parser.add_argument("--packages", type=Path, required=True, help="Directory for per-repository source packages")
    parser.add_argument("--scratch-dir", type=Path, required=True, help="Parent directory for temporary shallow Git repositories")
    parser.add_argument("--workers", type=int, default=4, help="Maximum concurrent repositories")
    parser.add_argument("--retry", type=int, default=3, help="Maximum fetch attempts per repository")
    parser.add_argument("--fetch-timeout", type=float, default=600, help="Timeout in seconds per fetch attempt")
    parser.add_argument("--failures", type=Path, help="Failures report path (default: PACKAGE_ROOT/failures.json)")
    args = parser.parse_args()
    if args.workers < 1 or args.retry < 1 or not math.isfinite(args.fetch_timeout) or args.fetch_timeout <= 0:
        parser.error("workers, retry and fetch-timeout must be positive")

    try:
        pins = _inventory(args.inventory)
        args.packages = args.packages.resolve()
        args.scratch_dir = args.scratch_dir.resolve()
        failures_path = args.failures or args.packages / "failures.json"
        failures_path = failures_path.parent.resolve() / failures_path.name
        if failures_path == args.inventory.resolve() or any(failures_path.is_relative_to(pin.directory(args.packages)) for pin in pins):
            raise ValueError("failures report must not overwrite the inventory or be placed inside a source package")
        args.packages.mkdir(parents=True, exist_ok=True)
        args.scratch_dir.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"[gitcode-collect] {exc}\n")

    counts = {"built": 0, "reused": 0}
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        jobs = {executor.submit(_collect, pin, args): pin for pin in pins}
        for index, job in enumerate(as_completed(jobs), start=1):
            pin = jobs[job]
            try:
                status = job.result()
            except Exception as exc:  # Keep independently pinned repositories moving.
                status = f"failed ({exc})"
                failures.append({"repository": pin.url, "default_branch": pin.branch, "head_revision": pin.commit, "error": str(exc)})
            else:
                counts[status] += 1
            print(f"[gitcode-collect] {index}/{len(pins)} {pin.url} {pin.commit} {status}", file=sys.stderr, flush=True)

    report = {"repositories": len(pins), **counts, "failed": len(failures), "failures": sorted(failures, key=lambda item: item["repository"])}
    try:
        _write_atomic(failures_path, (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    except OSError as exc:
        parser.exit(1, f"[gitcode-collect] could not write failures report: {exc}\n")
    print(f"[gitcode-collect] built={counts['built']} reused={counts['reused']} failed={len(failures)} report={failures_path}")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
