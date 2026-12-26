import json

import pytest

from groot_eval.tabletop_review import blind_queue, join_reviews, main, reuse_receipt


def example():
    return {"clips": [
        {"clip_id": "cup-left", "reference_id": "ref-left", "policy_id": "private-A",
         "reuse_rights": {"status": "documented", "evidence_reference": "local consent note",
                          "public_example_allowed": True}},
        {"clip_id": "cup-right", "reference_id": "ref-right", "policy_id": "private-B"},
        {"clip_id": "cup-other", "reference_id": "ref-other", "policy_id": "private-C",
         "reuse_rights": {"status": "restricted", "public_example_allowed": True}},
    ]}


def test_blind_queue_and_exact_join():
    public, mapping = blind_queue(example(), 7)
    assert blind_queue(example(), 7) == (public, mapping)
    serialized = json.dumps(public)
    assert all(v not in serialized for v in ("private-", "cup-", "ref-"))
    annotations = {"reviews": [{"review_id": rid, "label": entry["reference_id"]}
                               for rid, entry in mapping["mapping"].items()]}
    result = join_reviews(mapping, annotations)
    assert result["unreviewed_count"] == 0
    assert all(row["label"] == row["reference_id"] for row in result["reviews"])
    annotations["reviews"].append(annotations["reviews"][0])
    with pytest.raises(ValueError, match="duplicate"):
        join_reviews(mapping, annotations)


def test_rights_unknown_excluded_and_documentation_required():
    receipt = reuse_receipt(example())
    assert receipt["public_example_eligible_count"] == 1
    assert [r["public_example_eligible"] for r in receipt["clips"]] == [True, False, False]
    bad = example()
    del bad["clips"][0]["reuse_rights"]["evidence_reference"]
    with pytest.raises(ValueError, match="evidence_reference"):
        reuse_receipt(bad)


def test_cli_private_map_not_in_stdout(tmp_path, capsys):
    data = tmp_path / "clips.json"
    mapping = tmp_path / "private.json"
    data.write_text(json.dumps(example()))
    assert main(["blind", str(data), "--seed", "7", "--private-map", str(mapping)]) == 0
    public = json.loads(capsys.readouterr().out)
    assert set(public["clips"][0]) == {"review_id"}
    assert "private-A" in mapping.read_text()
    assert main(["rights", str(data)]) == 0
    assert json.loads(capsys.readouterr().out)["public_example_eligible_count"] == 1


def test_public_example_excludes_unknown_and_restricted(tmp_path, capsys):
    data = tmp_path / "clips.json"
    mapping = tmp_path / "private.json"
    data.write_text(json.dumps(example()))
    assert main(["blind", str(data), "--seed", "7", "--private-map", str(mapping), "--public-example"]) == 0
    assert len(json.loads(capsys.readouterr().out)["clips"]) == 1
    private = json.loads(mapping.read_text())
    assert list(private["mapping"].values())[0]["clip_id"] == "cup-left"
