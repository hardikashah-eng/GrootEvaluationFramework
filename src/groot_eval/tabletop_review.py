"""Prepare metadata-only blind review queues and local reuse-rights receipts."""
from __future__ import annotations

import argparse
import hashlib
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


REVIEW_SCHEMA_VERSION = 2
LABEL_SCHEMA = "household-cup-placement-v1"
LABELS = ("cup-in-tray", "cup-outside", "unobservable")
MAP_FIELDS = ("clip_id", "reference_id", "policy_id")


def _queue_id(seed: int, mapping: dict) -> str:
    payload = {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "label_schema": LABEL_SCHEMA,
        "seed": seed,
        "mapping": mapping,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return "queue-" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def blind_queue(dataset: object, seed: int) -> tuple[dict, dict]:
    """Return a reviewer queue and a separate private join map (metadata only)."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    clips = sorted(_clip_rows(dataset), key=lambda row: row["clip_id"])
    random.Random(seed).shuffle(clips)
    mapping = {
        f"clip-{i:06d}": {key: clip[key] for key in MAP_FIELDS}
        for i, clip in enumerate(clips, 1)
    }
    envelope = {
        "schema_version": REVIEW_SCHEMA_VERSION,
        "queue_id": _queue_id(seed, mapping),
        "label_schema": LABEL_SCHEMA,
    }
    return (
        {**envelope, "labels": list(LABELS), "clips": [{"review_id": key} for key in mapping]},
        {**envelope, "seed": seed, "mapping": mapping},
    )


def _validate_envelope(data: dict) -> None:
    if type(data.get("schema_version")) is not int or data["schema_version"] != REVIEW_SCHEMA_VERSION:
        raise ValueError("unsupported review schema_version")
    if data.get("label_schema") != LABEL_SCHEMA:
        raise ValueError("unsupported label_schema")


def join_reviews(private_map: object, reviews: object) -> dict:
    """Restore exact reference IDs only in the coordinator's local result."""
    if not isinstance(private_map, dict) or not isinstance(private_map.get("mapping"), dict):
        raise ValueError("invalid private map")
    _validate_envelope(private_map)
    seed = private_map.get("seed")
    if type(seed) is not int:
        raise ValueError("invalid private map seed")
    mapping: dict[str, dict[str, str]] = {}
    clip_ids = set()
    for rid, entry in private_map["mapping"].items():
        if not isinstance(rid, str) or not isinstance(entry, dict) or any(
            not isinstance(entry.get(key), str) or not entry[key].strip() for key in MAP_FIELDS
        ):
            raise ValueError("invalid private map entry")
        if entry["clip_id"] in clip_ids:
            raise ValueError("duplicate private map clip_id")
        clip_ids.add(entry["clip_id"])
        mapping[rid] = {key: entry[key] for key in MAP_FIELDS}
    if set(mapping) != {f"clip-{i:06d}" for i in range(1, len(mapping) + 1)}:
        raise ValueError("invalid private map review IDs")
    queue_id = _queue_id(seed, mapping)
    if private_map.get("queue_id") != queue_id:
        raise ValueError("private map queue identity mismatch")
    if not isinstance(reviews, dict) or not isinstance(reviews.get("reviews"), list):
        raise ValueError("reviews must be a list")
    _validate_envelope(reviews)
    if reviews.get("queue_id") != queue_id:
        raise ValueError("review submission queue identity mismatch")
    seen = set()
    result = []
    for row in reviews["reviews"]:
        if not isinstance(row, dict) or not isinstance(row.get("review_id"), str):
            raise ValueError("missing review_id")
        rid = row["review_id"]
        if rid not in mapping or rid in seen:
            raise ValueError("unknown or duplicate review_id")
        if row.get("label") not in LABELS:
            raise ValueError("unsupported label")
        seen.add(rid)
        result.append({**mapping[rid], "review_id": rid, "label": row["label"]})
    return {
        "schema_version": REVIEW_SCHEMA_VERSION, "queue_id": queue_id, "label_schema": LABEL_SCHEMA,
        "reviews": result, "unreviewed_count": len(mapping) - len(seen),
    }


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
