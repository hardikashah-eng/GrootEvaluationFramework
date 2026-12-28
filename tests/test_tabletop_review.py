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
    assert all(clip[field] not in serialized for clip in example()["clips"]
               for field in ("clip_id", "reference_id", "policy_id"))
    annotations = submission(public, [{"review_id": rid, "label": "cup-in-tray"}
                                      for rid in mapping["mapping"]])
    result = join_reviews(mapping, annotations)
    assert result["unreviewed_count"] == 0
    assert all(row["label"] == "cup-in-tray" for row in result["reviews"])
    assert {row["reference_id"] for row in result["reviews"]} == {"ref-left", "ref-right", "ref-other"}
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


def submission(queue, rows):
    return {**{key: queue[key] for key in ("schema_version", "queue_id", "label_schema")},
            "reviews": rows}


def test_swapped_queue_with_same_review_ids_is_rejected():
    queue, mapping = blind_queue(example(), 7)
    another = example()
    another["clips"][0]["reference_id"] = "other-reference"
    other_queue, other_map = blind_queue(another, 7)
    assert queue["clips"] == other_queue["clips"]
    assert queue["queue_id"] != other_queue["queue_id"]
    annotations = submission(queue, [{"review_id": "clip-000001", "label": "unobservable"}])
    with pytest.raises(ValueError, match="queue identity"):
        join_reviews(other_map, annotations)
    assert join_reviews(mapping, annotations)["unreviewed_count"] == 2


@pytest.mark.parametrize("label", ["cup-in-tray", "cup-outside", "unobservable"])
def test_pinned_label_vocabulary(label):
    queue, mapping = blind_queue(example(), 7)
    assert label in queue["labels"]
    annotations = submission(queue, [{"review_id": "clip-000001", "label": label}])
    assert join_reviews(mapping, annotations)["reviews"][0]["label"] == label
    annotations["reviews"][0]["label"] = "cup-insde"
    with pytest.raises(ValueError, match="unsupported label"):
        join_reviews(mapping, annotations)


def test_map_validation_and_allowlist():
    queue, mapping = blind_queue(example(), 7)
    rid = "clip-000001"
    mapping["mapping"][rid]["private_note"] = "do not disclose"
    annotations = submission(queue, [{"review_id": rid, "label": "cup-outside"}])
    result = join_reviews(mapping, annotations)
    assert set(result["reviews"][0]) == {
        "review_id", "clip_id", "reference_id", "policy_id", "label",
    }
    assert "do not disclose" not in json.dumps(result)
    for envelope in (mapping, annotations):
        envelope["schema_version"] = 999
        with pytest.raises(ValueError, match="unsupported review schema"):
            join_reviews(mapping, annotations)
        envelope["schema_version"] = queue["schema_version"]
    mapping["mapping"]["clip-000002"]["reference_id"] = "tampered-unreviewed-entry"
    with pytest.raises(ValueError, match="queue identity"):
        join_reviews(mapping, annotations)


def test_cli_join_bound_queue(tmp_path, capsys):
    data = tmp_path / "clips.json"
    private = tmp_path / "private.json"
    reviews = tmp_path / "reviews.json"
    data.write_text(json.dumps(example()))
    assert main(["blind", str(data), "--seed", "7", "--private-map", str(private)]) == 0
    queue = json.loads(capsys.readouterr().out)
    reviews.write_text(json.dumps(submission(queue, [
        {"review_id": "clip-000001", "label": "unobservable"},
    ])))
    assert main(["join", str(reviews), "--private-map", str(private)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["queue_id"] == queue["queue_id"]
    assert result["reviews"][0]["label"] == "unobservable"
