#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
CACHE_PARENT="${PROJECT_ROOT}/.cache/cannbot"
LEGACY_ROOT="${CACHE_PARENT}/cannbot-skills"
UPSTREAM_REPO="${CACHE_PARENT}/upstream.git"
SNAPSHOTS_DIR="${CACHE_PARENT}/snapshots"
LATEST_FILE="${CACHE_PARENT}/latest-commit"
UPSTREAM_URL="https://gitcode.com/cann/cannbot.git"
UPSTREAM_BRANCH="master"
LOCK_DIR="${CACHE_PARENT}/.sync-lock"

usage() {
  printf '%s\n' \
    "Usage: scripts/sync_cannbot.sh [--print-path|--status]" \
    "" \
    "Without --status, checks upstream master and prints its commit snapshot path." \
    "With --status, prints the last available revision without querying upstream." \
    "A published snapshot is never changed by later synchronizations." \
    "The cache never modifies Claude user settings or project identity files."
}

mode="sync"
case "${1:-}" in
  ""|--print-path) mode="sync" ;;
  --status) mode="status" ;;
  -h|--help) usage; exit 0 ;;
  *) usage >&2; exit 2 ;;
esac

if [ "${mode}" = "status" ]; then
  if [ -f "${LATEST_FILE}" ]; then
    commit="$(cat "${LATEST_FILE}")"
    if [[ ! "${commit}" =~ ^([a-f0-9]{40}|[a-f0-9]{64})$ ]] || [ ! -f "${SNAPSHOTS_DIR}/${commit}/.slai-upstream-version" ]; then
      printf '[error] CANNBot cache has no published snapshot for its latest commit\n' >&2
      exit 1
    fi
    printf '%s\n' "${commit}"
    exit 0
  elif [ -d "${LEGACY_ROOT}/.git" ]; then
    git -C "${LEGACY_ROOT}" rev-parse HEAD
    exit 0
  fi
  printf 'not installed\n'
  exit 1
fi

mkdir -p "${CACHE_PARENT}"

acquire_lock() {
  attempts=0
  while ! mkdir "${LOCK_DIR}" 2>/dev/null; do
    attempts=$((attempts + 1))
    if [ "${attempts}" -ge 120 ]; then
      printf '[error] timed out waiting for CANNBot project-cache lock: %s\n' "${LOCK_DIR}" >&2
      exit 1
    fi
    sleep 0.25
  done
}

cleanup() {
  if [ -n "${staging}" ]; then
    rm -rf -- "${staging}" 2>/dev/null || true
  fi
  rm -f -- "${LOCK_DIR}/pid" 2>/dev/null || true
  rm -rf -- "${LOCK_DIR}" 2>/dev/null || true
}

acquire_lock
staging=""
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf '%s\n' "$$" > "${LOCK_DIR}/pid"
staging="$(mktemp -d "${CACHE_PARENT}/.sync.XXXXXX")"

if [ ! -e "${UPSTREAM_REPO}" ] && [ ! -L "${UPSTREAM_REPO}" ]; then
  git clone --bare --branch "${UPSTREAM_BRANCH}" --single-branch "${UPSTREAM_URL}" "${staging}/upstream.git" >&2
  mv -- "${staging}/upstream.git" "${UPSTREAM_REPO}"
else
  current_url="$(git --git-dir="${UPSTREAM_REPO}" config --local --get remote.origin.url || true)"
  if [ "${current_url}" = "https://gitcode.com/cann/cannbot-skills.git" ]; then
    rm -rf -- "${UPSTREAM_REPO}"
    git clone --bare --branch "${UPSTREAM_BRANCH}" --single-branch "${UPSTREAM_URL}" "${staging}/upstream.git" >&2
    mv -- "${staging}/upstream.git" "${UPSTREAM_REPO}"
  elif [ "${current_url}" != "${UPSTREAM_URL}" ]; then
    printf '[error] unexpected CANNBot cache origin at: %s\n' "${UPSTREAM_REPO}" >&2
    exit 1
  else
    git --git-dir="${UPSTREAM_REPO}" fetch --prune origin "+refs/heads/${UPSTREAM_BRANCH}:refs/heads/${UPSTREAM_BRANCH}" >&2
  fi
fi

commit="$(git --git-dir="${UPSTREAM_REPO}" rev-parse --verify "refs/heads/${UPSTREAM_BRANCH}^{commit}")"
CANNBOT_ROOT="${SNAPSHOTS_DIR}/${commit}"
mkdir -p -- "${SNAPSHOTS_DIR}"
if [ -e "${CANNBOT_ROOT}" ] || [ -L "${CANNBOT_ROOT}" ]; then
  if [ -L "${CANNBOT_ROOT}" ] || ! grep -Fxq -- "commit=${commit}" "${CANNBOT_ROOT}/.slai-upstream-version"; then
    printf '[error] invalid CANNBot snapshot at: %s\n' "${CANNBOT_ROOT}" >&2
    exit 1
  fi
  assets="${CANNBOT_ROOT}"
else
  assets="${staging}/snapshot"
  mkdir -- "${assets}"
  git --git-dir="${UPSTREAM_REPO}" archive --format=tar "${commit}" | tar -xf - -C "${assets}"
fi
required_paths=(
  "plugins-official/ops-direct-invoke/agents/ops-direct-invoke-architect.md"
  "plugins-official/ops-direct-invoke/agents/ops-direct-invoke-developer.md"
  "plugins-official/ops-direct-invoke/agents/ops-direct-invoke-verifier.md"
  "plugins-official/ops-direct-invoke/agents/ops-direct-invoke-perf-coordinator.md"
  "plugins-official/ops-direct-invoke/orchestrations/workflows/ascend/ascendc/basic.yaml"
)
for required_path in "${required_paths[@]}"; do
  if [ ! -f "${assets}/${required_path}" ] || [ -L "${assets}/${required_path}" ]; then
    printf '[error] latest CANNBot is missing required asset: %s\n' "${required_path}" >&2
    exit 1
  fi
done

if [ "${assets}" != "${CANNBOT_ROOT}" ]; then
  if [ -e "${assets}/.slai-upstream-version" ] || [ -L "${assets}/.slai-upstream-version" ]; then
    printf '[error] CANNBot source contains the reserved .slai-upstream-version path\n' >&2
    exit 1
  fi
  subject="$(git --git-dir="${UPSTREAM_REPO}" log -1 --format=%s "${commit}")"
  printf 'source=%s\nbranch=%s\ncommit=%s\nsubject=%s\n' \
    "${UPSTREAM_URL}" "${UPSTREAM_BRANCH}" "${commit}" "${subject}" > "${assets}/.slai-upstream-version"
  mv -- "${assets}" "${CANNBOT_ROOT}"
fi

printf '%s\n' "${commit}" > "${staging}/latest-commit"
mv -f -- "${staging}/latest-commit" "${LATEST_FILE}"

printf '%s\n' "${CANNBOT_ROOT}"
