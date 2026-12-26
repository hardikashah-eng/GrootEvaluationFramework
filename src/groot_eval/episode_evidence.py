"""Create and reproduce portable evidence cards for offline score reports."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import TypeGuard

from . import grounding_audit, household_scorecard

SCORERS: dict[str, tuple[ModuleType, Callable[..., dict], set[str]]] = {
    "grounding-v1": (grounding_audit, grounding_audit.score_grounding, {"min_confidence"}),
    "household-v1": (household_scorecard, household_scorecard.score_household, {"seed", "resamples"}),
}
BASE_ROLES = {"model", "dataset", "observations"}
ROLES = BASE_ROLES | {"simulator"}
_RUNTIME_VERSION = re.compile(r"(\d+)\.(\d+)\.\d+")
_DIGEST = re.compile(r"[a-f0-9]{64}")


def _canonical(data: object) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _local_artifact(root: Path, role: str, name: object) -> Path:
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError(f"{role}: expected a portable relative path")
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError(f"{role}: expected a portable relative path")
    root = root.resolve()
    target = (root / name).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"{role}: path resolves outside evidence root")
    if not target.is_file():
        raise ValueError(f"{role}: missing artifact {name!r}")
    return target


def _scorer(name: object, options: object) -> tuple[Path, Callable[..., dict], dict]:
    if not isinstance(name, str) or name not in SCORERS:
        raise ValueError("unknown offline scorer")
    module, run, allowed = SCORERS[name]
    if not isinstance(options, dict) or set(options) - allowed:
        raise ValueError("unexpected scorer options")
    if module.__file__ is None:
        raise ValueError(f"scorer source is unavailable: {name}")
    return Path(module.__file__), run, options


def _score(run, observations: Path, options: dict) -> dict:
    with observations.open(encoding="utf-8") as f:
        dataset = json.load(f)
    if not isinstance(dataset, dict):
        raise ValueError("observations must contain a JSON object")
    return run(dataset, **options)


def _seeds(value: object) -> TypeGuard[list[int]]:
    return (isinstance(value, list) and bool(value) and all(type(x) is int for x in value)
            and len(set(value)) == len(value))


def _artifact_roles(artifacts: object, scorer: object) -> TypeGuard[dict]:
    required = BASE_ROLES if scorer == "grounding-v1" else ROLES
    if not isinstance(artifacts, dict) or not required <= artifacts.keys() <= ROLES:
        raise ValueError(f"required artifact roles: {', '.join(sorted(required))}; unknown roles are not allowed")
    return True


def _python_series(version: object) -> tuple[str, str] | None:
    match = _RUNTIME_VERSION.fullmatch(version) if isinstance(version, str) else None
    return (match[1], match[2]) if match else None


def make_card(root: Path, *, artifacts: object, scorer: object, seeds: object, options: object) -> dict:
    """Pin artifacts and the versioned score, without bundling model or scene contents."""
    scorer_path, run, resolved_options = _scorer(scorer, options)
    if not _artifact_roles(artifacts, scorer) or not _seeds(seeds):
        raise ValueError("unique integer seeds are required")
    paths = {role: _local_artifact(root, role, name) for role, name in sorted(artifacts.items())}
    metadata = {role: {"path": artifacts[role], "sha256": _sha256(path)} for role, path in paths.items()}
    result = _score(run, paths["observations"], resolved_options)
    # Do not attest to bytes that changed while the result was being computed.
    if _sha256(paths["observations"]) != metadata["observations"]["sha256"]:
        raise ValueError("observations changed while scoring")
    return {
        "schema_version": 1,
        "artifacts": metadata,
        "scorer": scorer, "scoring_sha256": _sha256(scorer_path),
        "seeds": list(seeds), "options": dict(resolved_options), "python_version": platform.python_version(),
        "expected_result_sha256": hashlib.sha256(_canonical(result)).hexdigest(),
    }


def reproduce(root: Path, card: dict) -> dict:
    """Check availability and identity before rerunning the recorded offline scorer."""
    if not isinstance(card, dict) or type(card.get("schema_version")) is not int or card["schema_version"] != 1:
        raise ValueError("unsupported evidence card schema")
    artifacts = card.get("artifacts")
    scorer = card.get("scorer")
    if not isinstance(scorer, str):
        raise ValueError("invalid offline scorer")
    if scorer not in SCORERS:
        return {"status": "blocked", "issues": {"scoring": f"unsupported offline scorer: {scorer}"}}
    scorer_path, run, options = _scorer(scorer, card.get("options"))
    if not _artifact_roles(artifacts, card.get("scorer")) or not _seeds(card.get("seeds")):
        raise ValueError("unique integer seeds are required")
    for field in ("expected_result_sha256", "scoring_sha256"):
        if not isinstance(card.get(field), str) or not _DIGEST.fullmatch(card[field]):
            raise ValueError(f"invalid {field}")

    issues: dict[str, str] = {}
    paths = {}
    for role, entry in sorted(artifacts.items()):
        if (not isinstance(entry, dict) or not isinstance(entry.get("sha256"), str)
                or not _DIGEST.fullmatch(entry["sha256"])):
            raise ValueError(f"{role}: invalid artifact digest")
        try:
            paths[role] = _local_artifact(root, role, entry.get("path"))
            if _sha256(paths[role]) != entry["sha256"]:
                issues[role] = f"sha256 mismatch: {entry['path']}"
        except (OSError, ValueError) as exc:
            issues[role] = str(exc)
    if _sha256(scorer_path) != card["scoring_sha256"]:
        issues["scoring"] = f"scorer version differs: {card['scorer']}"
    recorded_version = card.get("python_version")
    running_version = platform.python_version()
    recorded_series = _python_series(recorded_version)
    if recorded_series is None:
        raise ValueError("invalid python_version")
    if recorded_series != _python_series(running_version):
        issues["python"] = f"recorded {recorded_version}, running {running_version}; major/minor must match"
    if issues:
        return {"status": "blocked", "issues": issues}
    result = _score(run, paths["observations"], options)
    if _sha256(paths["observations"]) != artifacts["observations"]["sha256"]:
        return {"status": "blocked", "issues": {"observations": "changed while scoring"}}
    digest = hashlib.sha256(_canonical(result)).hexdigest()
    return {"status": "reproduced" if digest == card["expected_result_sha256"] else "result_mismatch",
            "result_sha256": digest, "result": result}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd, help_text in [("create", "write a card to stdout from a local recipe"),
                           ("reproduce", "verify artifacts and rerun offline scoring")]:
        p = sub.add_parser(cmd, help=help_text)
        p.add_argument("input", type=Path)
        p.add_argument("--root", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.input.read_text(encoding="utf-8"))
        if args.command == "create":
            if not isinstance(data, dict):
                raise ValueError("recipe must be a JSON object")
            result = make_card(args.root, artifacts=data.get("artifacts"), scorer=data.get("scorer"),
                               seeds=data.get("seeds"), options=data.get("options", {}))
        else:
            result = reproduce(args.root, data)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0 if args.command == "create" or result["status"] == "reproduced" else 1


if __name__ == "__main__":
    raise SystemExit(main())
