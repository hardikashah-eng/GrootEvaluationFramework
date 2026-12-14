"""Compare matched, manually labeled household tabletop observations offline."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

_TRANSITIONS = (
    "both_pass",
    "both_fail",
    "improved",
    "regressed",
)


def paired_matrix(rows: Iterable[dict[str, object]]) -> dict[str, object]:
    """Compare baseline and candidate only for identical pair IDs and slices.

    Pair IDs are assigned by the reviewer, not inferred from file order or name.
    A missing take remains visible and does not enter any transition count.
    """
    pairs: dict[tuple[str, str], dict[str, bool]] = {}
    for row in rows:
        pair_id, scene_slice = row.get("pair_id"), row.get("slice")
        side, success = row.get("side"), row.get("success")
        if not isinstance(pair_id, str) or not pair_id.strip():
            raise ValueError("pair_id must be nonempty text")
        if not isinstance(scene_slice, str) or not scene_slice.strip():
            raise ValueError("slice must be nonempty text")
        if not isinstance(side, str) or side not in ("baseline", "candidate"):
            raise ValueError("side must be baseline or candidate")
        if not isinstance(success, bool):
            raise ValueError("success must be a boolean")
        takes = pairs.setdefault((scene_slice, pair_id), {})
        if side in takes:
            raise ValueError(f"duplicate take: {scene_slice}/{pair_id}/{side}")
        takes[side] = success

    counts: Counter[str] = Counter()
    slices: dict[str, Counter[str]] = {}
    missing = []
    for (scene_slice, pair_id), takes in sorted(pairs.items()):
        by_slice = slices.setdefault(scene_slice, Counter())
        if len(takes) != 2:
            missing.append(
                {
                    "slice": scene_slice,
                    "pair_id": pair_id,
                    "missing": "candidate" if "baseline" in takes else "baseline",
                }
            )
            continue
        baseline, candidate = takes["baseline"], takes["candidate"]
        if baseline == candidate:
            outcome = "both_pass" if baseline else "both_fail"
        else:
            outcome = "improved" if candidate else "regressed"
        counts[outcome] += 1
        by_slice[outcome] += 1

    def serialize(counter: Counter[str]) -> dict[str, int]:
        return {"paired": counter.total(), **{key: counter[key] for key in _TRANSITIONS}}

    return {
        "overall": serialize(counts),
        "by_slice": {key: serialize(counter) for key, counter in slices.items()},
        "missing_takes": missing,
    }


def calibration_reason(
    *,
    ratings_disagree: bool,
    rubric_distinguishes: bool,
    observation_visible: bool,
    observation_noted_by_both: bool,
) -> str:
    """Classify disagreement using separately adjudicated evidence.

    Insufficient or conflicting evidence is kept out of either calibration class.
    """
    if not ratings_disagree:
        return "agreement"
    if not observation_visible:
        return "unresolved"
    if not rubric_distinguishes and observation_noted_by_both:
        return "rubric_ambiguity"
    if rubric_distinguishes and not observation_noted_by_both:
        return "missed_observation"
    return "unresolved"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path, help="JSON array of labeled tabletop takes")
    args = parser.parse_args()
    try:
        rows = json.loads(args.labels.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or any(not isinstance(item, dict) for item in rows):
            raise ValueError("labels must be an array of take objects")
        result = paired_matrix(rows)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
