#!/usr/bin/env python3
"""Check that an operator-gap report is ready to hand to cannbot-adapter."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

OPERATOR_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*")
STAGE_KINDS = {
    "adaptation": {"unsupported"},
    "optimization": {"cpu_fallback", "performance"},
}
METHODS = {"torch_native", "torch_npu", "gitcode_community", "ascend_community", "cannbot"}


def read_object(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def nonempty_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def finite_number(value: object) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def nonempty_local_file(root: Path, value: object) -> bool:
    if not nonempty_text(value) or Path(value).is_absolute():
        return False
    try:
        path = (root / value).resolve()
        return path.is_relative_to(root.resolve()) and path.is_file() and path.stat().st_size > 0
    except (OSError, RuntimeError):
        return False


def resolve_adaptation(path: Path) -> Path:
    if path.is_absolute() or path.exists():
        return path.resolve()
    return (Path(__file__).resolve().parents[1] / "adaptations" / path).resolve()


def validate_gap(data: dict, root: Path, operator: str) -> list[str]:
    errors = []
    if type(data.get("contract_version")) is not int or data["contract_version"] != 1:
        errors.append("contract_version must be 1")
    if data.get("operator") != operator or not OPERATOR_NAME.fullmatch(operator):
        errors.append("operator must match its directory name")
    for field in ("model_id", "callsite", "command"):
        if not nonempty_text(data.get(field)):
            errors.append(f"{field} is required")
    device = data.get("device")
    if not isinstance(device, str) or not re.fullmatch(r"npu(?::[0-9]+)?", device):
        errors.append("device must identify the target NPU")
    stage, kind = data.get("stage"), data.get("kind")
    if not isinstance(stage, str) or not isinstance(kind, str) or kind not in STAGE_KINDS.get(stage, set()):
        errors.append("kind must be unsupported for adaptation, or cpu_fallback/performance for optimization")
    inputs = data.get("inputs")
    if (
        not isinstance(inputs, list)
        or not inputs
        or any(not isinstance(item, dict) or not nonempty_text(item.get("dtype")) or not isinstance(item.get("shape"), list) or any(type(dim) is not int or dim < 0 for dim in item["shape"]) for item in inputs)
    ):
        errors.append("inputs must list actual tensor dtypes and integer shapes")
    environment = data.get("environment")
    if not isinstance(environment, dict) or not all(nonempty_text(environment.get(field)) for field in ("profile", "python", "torch", "torch_npu", "cann")):
        errors.append("environment must record profile, python, torch, torch_npu and cann")
    evidence = data.get("evidence")
    if not isinstance(evidence, list) or not evidence or not all(nonempty_local_file(root, path) for path in evidence):
        errors.append("evidence must list nonempty files under the adaptation")
    if stage == "optimization":
        baseline = data.get("baseline")
        baseline = baseline if isinstance(baseline, dict) else {}
        artifact_path = baseline.get("artifact")
        wall_clock = baseline.get("wall_clock_s")
        if not finite_number(wall_clock) or wall_clock <= 0:
            errors.append("baseline.wall_clock_s must be finite and positive")
        if not nonempty_local_file(root, artifact_path):
            errors.append("optimization requires a local baseline.artifact")
        else:
            try:
                measurement = read_object(root / artifact_path)
            except (OSError, ValueError) as exc:
                errors.append(f"baseline.artifact is not valid JSON evidence: {exc}")
            else:
                if "wall_clock_s" in measurement and measurement["wall_clock_s"] != wall_clock:
                    errors.append("baseline.wall_clock_s must match its measurement")
    return errors


def load_gap(root: Path, operator: str) -> tuple[dict, list[str]]:
    if not OPERATOR_NAME.fullmatch(operator):
        return {}, ["operator must be a single directory name"]
    path = root / "operators" / operator / "operator_gap.json"
    if not nonempty_local_file(root, str(path.relative_to(root))):
        return {}, [f"missing or unreadable gap report: {path}"]
    try:
        data = read_object(path)
    except (OSError, ValueError) as exc:
        return {}, [str(exc)]
    return data, validate_gap(data, root, operator)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapt", required=True, type=Path)
    parser.add_argument("--operator", required=True)
    args = parser.parse_args()
    _, errors = load_gap(resolve_adaptation(args.adapt), args.operator)
    for error in errors:
        print(f"[operator-gap] {error}")
    if not errors:
        print(f"[operator-gap] report ready for triage: {args.operator}")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
