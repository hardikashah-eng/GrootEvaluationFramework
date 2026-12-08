import json

import pytest

from groot_eval.household_evidence import account_episodes, main, seal_manifest


def manifest():
    return {"schema_version": 1, "episodes": [
        {"episode_id": f"mug-{seed}", "task": "mug-rack", "seed": seed} for seed in range(4)
    ]}


def test_account_keeps_missing_and_invalid_evidence_in_planned_denominator():
    m = manifest()
    result = account_episodes(m, seal_manifest(m), [
        {"episode_id": "mug-0", "outcome": "pass"},
        {"episode_id": "mug-1", "outcome": "fail"},
        {"episode_id": "mug-2", "outcome": "excluded", "reason": "invalid-recording"},
    ])
    assert (result["planned"], result["scored"], result["failed"], result["excluded"]) == (4, 2, 1, 2)
    assert result["scored_success_rate"] == .5
    assert result["observed_pass_fraction_of_planned"] == .25
    assert [e.get("reason") for e in result["episodes"]] == [None, None, "invalid-recording", "missing-result"]
    assert account_episodes(m, seal_manifest(m), [])["scored_success_rate"] is None


@pytest.mark.parametrize(("field", "value"), [("seed", 37), ("task", "drawer")])
def test_seal_detects_changed_assignment(field, value):
    m = manifest()
    seal = seal_manifest(m)
    m["episodes"][0][field] = value
    with pytest.raises(ValueError, match="seal mismatch"):
        account_episodes(m, seal, [])


def test_duplicate_or_unknown_observation_cannot_hide_missing_data():
    m = manifest()
    good = {"episode_id": "mug-0", "outcome": "pass"}
    for rows in ([good, good], [{**good, "episode_id": "unregistered"}]):
        with pytest.raises(ValueError, match="unknown or repeated"):
            account_episodes(m, seal_manifest(m), rows)
    m["episodes"].append({**m["episodes"][0], "episode_id": "duplicate-seed"})
    with pytest.raises(ValueError, match="Duplicate"):
        seal_manifest(m)


def test_cli_seal_and_account(tmp_path, capsys):
    source = tmp_path / "plan.json"
    source.write_text(json.dumps(manifest()))
    assert main(["seal", str(source)]) == 0
    seal = tmp_path / "seal"
    seal.write_text(capsys.readouterr().out)
    results = tmp_path / "results.json"
    results.write_text("[]")
    assert main(["account", str(source), "--seal", str(seal), "--results", str(results)]) == 0
    assert json.loads(capsys.readouterr().out)["excluded"] == 4
