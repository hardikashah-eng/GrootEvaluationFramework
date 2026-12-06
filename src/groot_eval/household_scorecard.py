"""Offline held-out scorecard for paired household policy results."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


MIN_BOOTSTRAP_CLUSTERS = 20


def _percentile(sorted_values: list[float], q: float) -> float:
    offset = (len(sorted_values) - 1) * q
    i = int(offset)
    return (sorted_values[i] if i == len(sorted_values) - 1
            else sorted_values[i] + (offset - i) * (sorted_values[i + 1] - sorted_values[i]))


def _bootstrap_units(holdout: list[dict]) -> list[list[dict]]:
    """Connected scene/family components: no correlated family is resampled independently."""
    roots: dict[tuple[str, str], tuple[str, str]] = {}

    def find(key: tuple[str, str]) -> tuple[str, str]:
        roots.setdefault(key, key)
        while key != roots[key]:
            roots[key] = roots[roots[key]]
            key = roots[key]
        return key

    for row in holdout:
        scene = find(("scene", row["scene"]))
        family = find(("family", row["object_family"]))
        roots[scene] = family

    clusters: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in holdout:
        clusters[find(("scene", row["scene"]))].append(row)
    return list(clusters.values())


def score_household(dataset: dict, *, seed: int = 0, resamples: int = 2000) -> dict:
    """Compare paired outcomes on a split validated against scene and object-family leakage."""
    if type(seed) is not int or type(resamples) is not int or not 100 <= resamples <= 100_000:
        raise ValueError("seed must be an integer and resamples must be in [100, 100000]")
    raw = dataset.get("episodes")
    if not isinstance(raw, list) or not raw:
        raise ValueError("episodes must be a non-empty list")
    by_split: dict[str, list[dict]] = {"calibration": [], "holdout": []}
    ids: set[str] = set()
    for row in raw:
        if not isinstance(row, dict):
            raise ValueError("every episode must be an object")
        fields = ("id", "scene", "object_family", "split")
        if any(not isinstance(row.get(x), str) or not row[x].strip() for x in fields):
            raise ValueError("episode IDs, scene, object_family and split are required")
        if row["split"] not in by_split or row["id"] in ids:
            raise ValueError(f"unknown split or duplicate episode ID: {row['id']}")
        if type(row.get("baseline_pass")) is not bool or type(row.get("candidate_pass")) is not bool:
            raise ValueError(f"{row['id']}: both paired outcomes must be boolean")
        ids.add(row["id"])
        by_split[row["split"]].append(row)
    calibration, holdout = by_split["calibration"], sorted(by_split["holdout"], key=lambda r: r["id"])
    if not calibration or not holdout:
        raise ValueError("calibration and holdout must each have episodes")
    for field in ("scene", "object_family"):
        overlap = {r[field] for r in calibration} & {r[field] for r in holdout}
        if overlap:
            raise ValueError(f"holdout leakage in {field}: {', '.join(sorted(overlap))}")

    units = _bootstrap_units(holdout)
    unit_counts = [
        (sum(r["candidate_pass"] - r["baseline_pass"] for r in cluster), len(cluster))
        for cluster in units
    ]
    interval = None
    if len(units) >= MIN_BOOTSTRAP_CLUSTERS:
        rng = random.Random(seed)
        values = []
        for _ in range(resamples):
            sample = rng.choices(unit_counts, k=len(unit_counts))
            values.append(sum(d for d, _ in sample) / sum(n for _, n in sample))
        values.sort()
        interval = [_percentile(values, 0.025), _percentile(values, 0.975)]
    b = sum(r["baseline_pass"] for r in holdout)
    c = sum(r["candidate_pass"] for r in holdout)
    n = len(holdout)
    return {
        "calibration_pairs": len(calibration), "holdout_pairs": n,
        "holdout_clusters": len(units), "min_bootstrap_clusters": MIN_BOOTSTRAP_CLUSTERS,
        "baseline_rate": b / n, "candidate_rate": c / n,
        "paired_delta": (c - b) / n, "candidate_only_pass": sum(
            r["candidate_pass"] and not r["baseline_pass"] for r in holdout),
        "baseline_only_pass": sum(r["baseline_pass"] and not r["candidate_pass"] for r in holdout),
        "paired_cluster_bootstrap_95": interval, "seed": seed, "resamples": resamples,
        "interval_status": "estimated" if interval is not None else "insufficient_independent_clusters",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resamples", type=int, default=2000)
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.input.read_text(encoding="utf-8"))
        result = score_household(data, seed=args.seed, resamples=args.resamples)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, AttributeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
