import json
from pathlib import Path

import pytest

from groot_eval.grounding_audit import main, score_grounding

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "benchmarks" / "livechorebench" / "examples" / "grounding-audit.json"


def cases():
    return json.loads(INPUT.read_text())


def test_grounding_calibration_and_abstention():
    result = score_grounding(cases())
    assert result["pairs"] == 2
    assert result["grounding_rate"] == 4 / 6
    assert result["ambiguous_abstention_rate"] == 1 / 2
    assert result["false_pass_rate"] == 2 / 8
    assert result["complete_pair_success_rate"] == 1 / 2
    assert result["confidence_samples"] == 7
    assert result["confidence_brier"] > 0
    assert result["variants"]["object_swap"]["false_pass"] == 1


def test_required_variants_and_capture_missing_are_not_abstention():
    data = cases()
    data["cases"].pop()
    with pytest.raises(ValueError, match="all four"):
        score_grounding(data)
    data = cases()
    del data["cases"][0]["predicted"]
    with pytest.raises(ValueError, match="missing labels"):
        score_grounding(data)


def test_label_semantics_and_confidence_rejected():
    data = cases()
    data["cases"][2]["expected"] = "blue"
    with pytest.raises(ValueError, match="must change"):
        score_grounding(data)
    data = cases()
    data["cases"][0]["confidence"] = True
    with pytest.raises(ValueError, match="confidence"):
        score_grounding(data)


def test_cli_prints_json(capsys):
    assert main([str(INPUT), "--min-confidence", "0.95"]) == 0
    assert json.loads(capsys.readouterr().out)["grounding_rate"] == 0
