"""Prepare metadata-only blind review queues and local reuse-rights receipts."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def _clip_rows(dataset: object) -> list[dict]:
    if not isinstance(dataset, dict) or not isinstance(dataset.get("clips"), list):
        raise ValueError("clips must be a list")
    clips = dataset["clips"]
    ids: set[str] = set()
    for clip in clips:
        if not isinstance(clip, dict):
            raise ValueError("clip must be an object")
        for field in ("clip_id", "reference_id", "policy_id"):
            if not isinstance(clip.get(field), str) or not clip[field].strip():
                raise ValueError(f"missing {field}")
        if clip["clip_id"] in ids:
            raise ValueError("duplicate clip_id")
        ids.add(clip["clip_id"])
    return clips


def blind_queue(dataset: object, seed: int) -> tuple[dict, dict]:
    """Return a reviewer queue and a separate private join map (metadata only)."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    clips = sorted(_clip_rows(dataset), key=lambda row: row["clip_id"])
    random.Random(seed).shuffle(clips)
    mapping = {
        f"clip-{i:06d}": {key: clip[key] for key in ("clip_id", "reference_id", "policy_id")}
        for i, clip in enumerate(clips, 1)
    }
    return (
        {"schema_version": 1, "clips": [{"review_id": key} for key in mapping]},
        {"schema_version": 1, "seed": seed, "mapping": mapping},
    )


def join_reviews(private_map: object, reviews: object) -> dict:
    """Restore exact reference IDs only in the coordinator's local result."""
    if not isinstance(private_map, dict) or not isinstance(private_map.get("mapping"), dict):
        raise ValueError("invalid private map")
    mapping = private_map["mapping"]
    if not isinstance(reviews, dict) or not isinstance(reviews.get("reviews"), list):
        raise ValueError("reviews must be a list")
    seen = set()
    result = []
    for row in reviews["reviews"]:
        if not isinstance(row, dict) or not isinstance(row.get("review_id"), str):
            raise ValueError("missing review_id")
        rid = row["review_id"]
        if rid not in mapping or rid in seen:
            raise ValueError("unknown or duplicate review_id")
        if not isinstance(row.get("label"), str) or not row["label"].strip():
            raise ValueError("missing label")
        entry = mapping[rid]
        if not isinstance(entry, dict) or any(
            not isinstance(entry.get(field), str) for field in ("clip_id", "reference_id", "policy_id")
        ):
            raise ValueError("invalid private map entry")
        seen.add(rid)
        result.append({**entry, "review_id": rid, "label": row["label"]})
    return {"schema_version": 1, "reviews": result, "unreviewed_count": len(mapping) - len(seen)}


def reuse_receipt(dataset: object) -> dict:
    """Report local, user-supplied rights evidence; never distribute recordings."""
    rows = []
    for clip in _clip_rows(dataset):
        rights = clip.get("reuse_rights", {})
        if not isinstance(rights, dict):
            raise ValueError("reuse_rights must be an object")
        status = rights.get("status", "unknown")
        if status not in ("documented", "restricted", "unknown"):
            raise ValueError("invalid reuse_rights status")
        source = rights.get("evidence_reference")
        if status == "documented" and (not isinstance(source, str) or not source.strip()):
            raise ValueError("documented reuse_rights require an evidence_reference")
        allowed = rights.get("public_example_allowed", False)
        if type(allowed) is not bool:
            raise ValueError("public_example_allowed must be boolean")
        rows.append({
            "clip_id": clip["clip_id"], "status": status, "evidence_reference": source,
            "public_example_eligible": status == "documented" and allowed,
        })
    return {
        "schema_version": 1, "evidence": "user_supplied_not_independently_verified",
        "clips": rows,
        "public_example_eligible_count": sum(row["public_example_eligible"] for row in rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    blind = sub.add_parser("blind")
    blind.add_argument("input", type=Path)
    blind.add_argument("--seed", required=True, type=int)
    blind.add_argument("--private-map", required=True, type=Path)
    blind.add_argument("--public-example", action="store_true", help="include only documented permitted clips")
    join = sub.add_parser("join")
    join.add_argument("input", type=Path)
    join.add_argument("--private-map", required=True, type=Path)
    rights = sub.add_parser("rights")
    rights.add_argument("input", type=Path)
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.input.read_text(encoding="utf-8"))
        if args.command == "blind":
            if args.public_example:
                eligible = {row["clip_id"] for row in reuse_receipt(data)["clips"]
                            if row["public_example_eligible"]}
                data = {"clips": [row for row in _clip_rows(data) if row["clip_id"] in eligible]}
            result, private = blind_queue(data, args.seed)
            # Exclusive creation, owner-only permissions on POSIX; never print private mapping.
            import os
            fd = os.open(args.private_map, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(private, f, indent=2)
        elif args.command == "join":
            result = join_reviews(json.loads(args.private_map.read_text(encoding="utf-8")), data)
        else:
            result = reuse_receipt(data)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
