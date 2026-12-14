"""Frozen civilian tabletop examples: mug placement, never robot control."""

import json
import subprocess
import sys

import pytest

from groot_eval.tabletop_pairs import calibration_reason, paired_matrix


def _take(pair_id, scene_slice, side, success):
    return {"pair_id": pair_id, "slice": scene_slice, "side": side, "success": success}


def test_tabletop_cli_reports_unpaired_and_distractor_separately(tmp_path):
    rows = [
        _take("mug", "clean", "baseline", True),
        _take("mug", "clean", "candidate", True),
        _take("mug", "added_spoon", "baseline", True),
        _take("mug", "added_spoon", "candidate", False),
        _take("missing-baseline", "clean", "candidate", True),
        _take("missing-candidate", "clean", "baseline", False),
    ]
    scores = tmp_path / "labels.json"
    scores.write_text(json.dumps(rows), encoding="utf-8")
    run = subprocess.run(
        [sys.executable, "-m", "groot_eval.tabletop_pairs", str(scores)],
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(run.stdout)
    assert result == paired_matrix(reversed(rows))
    assert result["overall"]["paired"] == 2
    assert result["overall"]["improved"] == 0
    assert result["by_slice"]["clean"]["both_pass"] == 1
    assert result["by_slice"]["added_spoon"]["regressed"] == 1
    assert [item["missing"] for item in result["missing_takes"]] == [
        "baseline",
        "candidate",
    ]


def test_duplicate_take_is_rejected():
    take = _take("mug", "clean", "baseline", True)
    with pytest.raises(ValueError, match="duplicate take"):
        paired_matrix([take, take])


@pytest.mark.parametrize(
    ("rubric_distinguishes", "visible", "both_noted", "expected"),
    [
        pytest.param(False, True, True, "rubric_ambiguity", id="mug-crosses-undefined-rim"),
        pytest.param(True, True, False, "missed_observation", id="rater-missed-visible-spoon"),
        pytest.param(True, False, False, "unresolved", id="occluded-spoon"),
        pytest.param(False, True, False, "unresolved", id="multiple-explanations"),
    ],
)
def test_frozen_rater_examples(rubric_distinguishes, visible, both_noted, expected):
    assert (
        calibration_reason(
            ratings_disagree=True,
            rubric_distinguishes=rubric_distinguishes,
            observation_visible=visible,
            observation_noted_by_both=both_noted,
        )
        == expected
    )
