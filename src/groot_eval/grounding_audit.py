"""Offline paired grounding audit for civilian tabletop tasks.

Predictions are supplied as data; the audit does not load models, invoke tools,
or control hardware.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import TypeGuard

VARIANTS = {"reference", "paraphrase", "object_swap", "ambiguous"}


def _identifier(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and bool(value.strip())


def _probability(value: object) -> TypeGuard[int | float]:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and 0 <= value <= 1 and math.isfinite(value))


def score_grounding(dataset: dict, *, min_confidence: float = 0.7) -> dict:
    """Score committed answers, abstention and confidence against paired labels."""
    if not _probability(min_confidence):
        raise ValueError("min_confidence must be in [0,1]")
    cases = dataset.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("cases must be a non-empty list")
    used: set[str] = set()
    groups: dict[str, dict[str, dict]] = defaultdict(dict)
    by_variant: dict[str, Counter] = defaultdict(Counter)
    calibration: list[tuple[float, bool]] = []
    for row in cases:
        if not isinstance(row, dict):
            raise ValueError("every grounding case must be an object")
        case_id, pair = row.get("id"), row.get("pair")
        variant, options = row.get("variant"), row.get("visible_objects")
        if not _identifier(case_id) or case_id in used or not _identifier(pair):
            raise ValueError("case IDs must be unique and pair IDs nonempty")
        if not isinstance(variant, str) or variant not in VARIANTS or variant in groups[pair]:
            raise ValueError(f"{case_id}: unknown or duplicate variant")
        if (not isinstance(options, list) or len(options) < 2
                or not all(_identifier(x) for x in options) or len(set(options)) != len(options)):
            raise ValueError(f"{case_id}: supply at least two unique visible object IDs")
        if "expected" not in row or "predicted" not in row:
            raise ValueError(f"{case_id}: missing labels or prediction; null means explicit abstention")
        expected, answer = row["expected"], row["predicted"]
        if (variant == "ambiguous" and expected is not None
                or variant != "ambiguous" and expected not in options):
            raise ValueError(f"{case_id}: expected label does not match visible objects or ambiguity")
        if answer is not None and not _identifier(answer):
            raise ValueError(f"{case_id}: predicted must be an object ID or null")
        confidence = row.get("confidence")
        accepted = False
        if answer is not None:
            if not _probability(confidence):
                raise ValueError(f"{case_id}: answers require confidence in [0,1]")
            calibration.append((float(confidence), expected is not None and answer == expected))
            accepted = confidence >= min_confidence
        correct = accepted and expected is not None and answer == expected
        correct_abstention = not accepted and expected is None
        outcome = (
            "correct_grounding" if correct else "correct_abstention" if correct_abstention
            else "false_pass" if accepted else "missed_grounding"
        )
        used.add(case_id)
        groups[pair][variant] = {
            "expected": expected, "outcome": outcome,
        }
        by_variant[variant][outcome] += 1
    for pair, variants in groups.items():
        if set(variants) != VARIANTS:
            raise ValueError(f"{pair}: all four variants are required")
        target = variants["reference"]["expected"]
        if (variants["paraphrase"]["expected"] != target
                or variants["object_swap"]["expected"] == target):
            raise ValueError(f"{pair}: paraphrase must preserve the target and the swap must change it")

    required = ("correct_grounding", "correct_abstention", "false_pass", "missed_grounding")
    totals: Counter = Counter()
    for counter in by_variant.values():
        totals.update(counter)
    grounded_cases = sum(sum(by_variant[v].values()) for v in VARIANTS - {"ambiguous"})
    ambiguous_cases = sum(by_variant["ambiguous"].values())
    all_correct = sum(all(x["outcome"].startswith("correct_") for x in rows.values())
                      for rows in groups.values())
    bins = []
    for i in range(5):
        rows = [(p, ok) for p, ok in calibration if min(int(p * 5), 4) == i]
        if rows:
            bins.append({"bin": i, "n": len(rows), "confidence_mean": sum(p for p, _ in rows)/len(rows),
                         "accuracy": sum(ok for _, ok in rows)/len(rows)})
    return {
        "cases": len(cases), "pairs": len(groups), "complete_pair_success_rate": all_correct / len(groups),
        "min_confidence": min_confidence,
        "grounding_rate": totals["correct_grounding"] / grounded_cases,
        "ambiguous_abstention_rate": totals["correct_abstention"] / ambiguous_cases,
        "false_pass_rate": totals["false_pass"] / len(cases),
        "confidence_brier": (sum((p - ok) ** 2 for p, ok in calibration) / len(calibration)
                             if calibration else None),
        "confidence_samples": len(calibration), "confidence_bins": bins,
        "variants": {variant: {k: by_variant[variant][k] for k in required}
                     for variant in sorted(VARIANTS)},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--min-confidence", type=float, default=0.7)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(score_grounding(json.loads(args.input.read_text(encoding="utf-8")),
                                        min_confidence=args.min_confidence), indent=2, allow_nan=False))
    except (ValueError, OSError, AttributeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
