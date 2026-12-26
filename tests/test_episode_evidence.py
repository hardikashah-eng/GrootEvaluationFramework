import json
import platform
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


def test_grounding_needs_no_simulator_but_household_does(tmp_path, recipe):
    del recipe["artifacts"]["simulator"]
    (tmp_path / "simulator.json").unlink()
    with pytest.raises(ValueError, match="simulator"):
        make_card(tmp_path, **recipe)
    shutil.copyfile(INPUT.with_name("grounding-audit.json"), tmp_path / "observations.json")
    recipe.update(scorer="grounding-v1", options={})
    card = make_card(tmp_path, **recipe)
    assert set(card["artifacts"]) == {"model", "dataset", "observations"}
    assert reproduce(tmp_path, card)["status"] == "reproduced"
    (tmp_path / "simulator.json").write_text("actual simulator provenance")
    recipe["artifacts"]["simulator"] = "simulator.json"
    with_simulator = make_card(tmp_path, **recipe)
    (tmp_path / "simulator.json").unlink()
    assert "simulator" in reproduce(tmp_path, with_simulator)["issues"]


def test_patch_release_can_differ_but_result_digest_still_matters(tmp_path, recipe):
    card = make_card(tmp_path, **recipe)
    major, minor, patch = platform.python_version_tuple()
    card["python_version"] = f"{major}.{minor}.{int(patch) + 1}"
    assert reproduce(tmp_path, card)["status"] == "reproduced"
    assert reproduce(tmp_path, {**card, "expected_result_sha256": "a" * 64})["status"] == "result_mismatch"
    card["python_version"] = f"{major}.{int(minor) + 1}.{patch}"
    assert reproduce(tmp_path, card)["status"] == "blocked"
    assert "major/minor must match" in reproduce(tmp_path, card)["issues"]["python"]


def test_unsupported_scorer_version_is_explicitly_blocked(tmp_path, recipe, monkeypatch, capsys):
    from groot_eval import episode_evidence

    card = make_card(tmp_path, **recipe)
    card["scorer"] = "household-v99"

    def never_run(*args, **kwargs):
        pytest.fail("unsupported scorer must not run")

    monkeypatch.setattr(episode_evidence, "_score", never_run)
    path = tmp_path / "card.json"
    path.write_text(json.dumps(card))
    assert main(["reproduce", str(path), "--root", str(tmp_path)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result == {"status": "blocked", "issues": {"scoring": "unsupported offline scorer: household-v99"}}
