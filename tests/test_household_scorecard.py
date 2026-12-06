import json
from pathlib import Path

import pytest

from groot_eval.household_scorecard import main, score_household

INPUT = (Path(__file__).resolve().parents[1]
         / "benchmarks" / "livechorebench" / "examples" / "household-scorecard.json")


def episodes():
    return json.loads(INPUT.read_text())


def test_small_holdout_reports_point_estimates_without_interval():
    data = episodes()
    result = score_household(data, resamples=200)
    assert result["calibration_pairs"] == 1
    assert result["holdout_pairs"] == 4
    assert result["holdout_clusters"] == 2
    assert result["paired_delta"] == 0.5
    assert result["candidate_only_pass"] == 2
    assert result["baseline_only_pass"] == 0
    assert result["paired_cluster_bootstrap_95"] is None
    assert result["interval_status"] == "insufficient_independent_clusters"
    data["episodes"].reverse()
    assert score_household(data, resamples=200) == result


@pytest.mark.parametrize(("clusters", "has_interval"), [(19, False), (20, True)])
def test_interval_requires_minimum_independent_clusters(clusters, has_interval):
    data = episodes()
    calibration = data["episodes"][0]
    data["episodes"] = [calibration] + [
        {"id": f"h-{i}", "scene": f"new-scene-{i}", "object_family": f"new-family-{i}",
         "split": "holdout", "baseline_pass": i % 3 == 0, "candidate_pass": i % 2 == 0}
        for i in range(clusters)
    ]
    result = score_household(data, seed=19)
    assert result["holdout_clusters"] == clusters
    assert result["min_bootstrap_clusters"] == 20
    interval = result["paired_cluster_bootstrap_95"]
    assert (interval is not None) == has_interval
    if interval is not None:
        assert interval[0] < interval[1]
    data["episodes"].reverse()
    assert score_household(data, seed=19) == result


@pytest.mark.parametrize("field", ["scene", "object_family"])
def test_both_split_leakage_checks(field):
    data = episodes()
    data["episodes"][-1][field] = data["episodes"][0][field]
    with pytest.raises(ValueError, match=field):
        score_household(data)


def test_incomplete_pair_and_duplicate_id_rejected():
    data = episodes()
    data["episodes"][-1]["candidate_pass"] = 1
    with pytest.raises(ValueError, match="paired outcomes"):
        score_household(data)
    data = episodes()
    data["episodes"][-1]["id"] = data["episodes"][1]["id"]
    with pytest.raises(ValueError, match="duplicate"):
        score_household(data)


def test_correlated_families_connect_scenes():
    result = episodes()
    for row in result["episodes"][1:]:
        row["object_family"] = "common"
    report = score_household(result)
    assert report["holdout_clusters"] == 1
    assert report["paired_cluster_bootstrap_95"] is None


def test_cli(capsys):
    assert main([str(INPUT), "--seed", "9", "--resamples", "125"]) == 0
    assert json.loads(capsys.readouterr().out)["seed"] == 9
