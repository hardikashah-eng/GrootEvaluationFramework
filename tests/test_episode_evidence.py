import json
import shutil
from pathlib import Path

import pytest

from groot_eval.episode_evidence import main, make_card, reproduce

INPUT = (Path(__file__).resolve().parents[1]
         / "benchmarks" / "livechorebench" / "examples" / "household-scorecard.json")


@pytest.fixture
def recipe(tmp_path):
    artifacts = {key: f"{key}.json" for key in ("model", "simulator", "dataset", "observations")}
    for key in ("model", "simulator", "dataset"):
        (tmp_path / artifacts[key]).write_text(json.dumps({"fixture": key}))
    shutil.copyfile(INPUT, tmp_path / artifacts["observations"])
    return {"artifacts": artifacts, "scorer": "household-v1", "seeds": [1, 2], "options": {"seed": 4}}


def test_portable_and_reports_missing_or_changed_role(tmp_path, recipe):
    old = make_card(tmp_path, **recipe)
    another = tmp_path / "elsewhere"
    another.mkdir()
    for artifact in recipe["artifacts"].values():
        shutil.copyfile(tmp_path / artifact, another / artifact)
    assert reproduce(another, old)["status"] == "reproduced"
    (another / "model.json").unlink()
    (another / "dataset.json").write_text("changed")
    result = reproduce(another, old)
    assert result["status"] == "blocked"
    assert "missing artifact" in result["issues"]["model"]
    assert "sha256 mismatch" in result["issues"]["dataset"]
    assert "result" not in result


def test_path_escape_and_scorer_allowlist(tmp_path, recipe):
    recipe["artifacts"]["simulator"] = "../out"
    with pytest.raises(ValueError, match="relative path"):
        make_card(tmp_path, **recipe)
    recipe["scorer"] = "arbitrary-action"
    with pytest.raises(ValueError, match="unknown offline scorer"):
        make_card(tmp_path, **recipe)


def test_changed_scoring_version_or_output(tmp_path, recipe):
    card = make_card(tmp_path, **recipe)
    different = {**card, "scoring_sha256": "a" * 64}
    assert "scoring" in reproduce(tmp_path, different)["issues"]
    assert reproduce(tmp_path, {**card, "expected_result_sha256": "a" * 64})["status"] == "result_mismatch"


def test_cli_roundtrip_and_nonzero_when_missing(tmp_path, recipe, capsys):
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe))
    assert main(["create", str(path), "--root", str(tmp_path)]) == 0
    card = tmp_path / "card.json"
    card.write_text(capsys.readouterr().out)
    assert main(["reproduce", str(card), "--root", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "reproduced"
    (tmp_path / "simulator.json").unlink()
    assert main(["reproduce", str(card), "--root", str(tmp_path)]) == 1
    assert set(json.loads(capsys.readouterr().out)["issues"]) == {"simulator"}
