"""Register and account for every episode in a civilian household holdout."""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
from pathlib import Path
from typing import Any


def _entries(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if set(manifest) != {"schema_version", "episodes"} or type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1:
        raise ValueError("Expected a version 1 household manifest")
    episodes = manifest["episodes"]
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("Register at least one holdout episode")
    entries: dict[str, dict[str, Any]] = {}
    task_seeds: set[tuple[str, int]] = set()
    for row in episodes:
        if not isinstance(row, dict) or set(row) != {"episode_id", "task", "seed"}:
            raise ValueError("Each episode requires episode_id, task and seed")
        episode_id, task, seed = row["episode_id"], row["task"], row["seed"]
        if not (isinstance(episode_id, str) and episode_id.strip() and isinstance(task, str) and task.strip()
                and type(seed) is int and seed >= 0):
            raise ValueError("Invalid episode identity or seed")
        if episode_id in entries or (task, seed) in task_seeds:
            raise ValueError("Duplicate episode ID or task/seed")
        entries[episode_id] = row
        task_seeds.add((task, seed))
    return entries


def seal_manifest(manifest: dict[str, Any]) -> str:
    """Hash canonical JSON; preserve and independently store before scoring."""
    _entries(manifest)
    data = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def account_episodes(manifest: dict[str, Any], seal: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep missing evidence, observed failures and observed passes distinct."""
    expected = seal_manifest(manifest)
    if not hmac.compare_digest(expected.encode("ascii"), seal.strip().encode("utf-8")):
        raise ValueError("Manifest seal mismatch; compare against the independently registered seal")
    entries = _entries(manifest)
    if not isinstance(results, list):
        raise ValueError("Expected a list of result records")
    observations: dict[str, dict[str, Any]] = {}
    for row in results:
        if not isinstance(row, dict):
            raise ValueError("Result records must be objects")
        eid = row.get("episode_id")
        if not isinstance(eid, str) or eid not in entries or eid in observations:
            raise ValueError("Result episode ID is unknown or repeated")
        verdict = row.get("outcome")
        if verdict == "excluded":
            if set(row) != {"episode_id", "outcome", "reason"} or row["reason"] not in (
                "missing-recording", "invalid-recording", "missing-sensor-evidence",
            ):
                raise ValueError("Excluded episodes require a supported evidence reason")
        elif verdict not in ("pass", "fail") or set(row) != {"episode_id", "outcome"}:
            raise ValueError("Observed outcomes must be pass or fail without an exclusion reason")
        observations[eid] = row
    ledger = [
        {**entry, **observations.get(eid, {"outcome": "excluded", "reason": "missing-result"})}
        for eid, entry in entries.items()
    ]
    passed = sum(row["outcome"] == "pass" for row in ledger)
    failed = sum(row["outcome"] == "fail" for row in ledger)
    scored = passed + failed
    return {
        "schema_version": 1,
        "manifest_sha256": expected,
        "planned": len(ledger),
        "scored": scored,
        "passed": passed,
        "failed": failed,
        "excluded": len(ledger) - scored,
        "scored_success_rate": passed / scored if scored else None,
        "observed_pass_fraction_of_planned": passed / len(ledger),
        "episodes": ledger,
    }


def _manifest(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected a household manifest object")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    seal = sub.add_parser("seal")
    seal.add_argument("manifest", type=Path)
    account = sub.add_parser("account")
    account.add_argument("manifest", type=Path)
    account.add_argument("--seal", type=Path, required=True)
    account.add_argument("--results", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        manifest = _manifest(args.manifest)
        if args.action == "seal":
            print(seal_manifest(manifest))
        else:
            report = account_episodes(manifest, args.seal.read_text(encoding="ascii"),
                                      json.loads(args.results.read_text(encoding="utf-8")))
            print(json.dumps(report, indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
