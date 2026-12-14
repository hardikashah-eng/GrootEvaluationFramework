# Comparing matched tabletop takes

Run `uv run python -m groot_eval.tabletop_pairs labels.json`. This command only reads manually labeled JSON and neither runs a simulator nor controls hardware.

```json
[
  {"pair_id": "mug-1", "slice": "clear", "side": "baseline", "success": true},
  {"pair_id": "mug-1", "slice": "clear", "side": "candidate", "success": true},
  {"pair_id": "mug-1", "slice": "added-spoon", "side": "baseline", "success": true},
  {"pair_id": "mug-1", "slice": "added-spoon", "side": "candidate", "success": false}
]
```

Assign a shared pair ID only to deliberately matched takes. Compare only within the same slice: a new distractor gets its own baseline and candidate. Missing sides are listed and never counted as transitions. A slice with no complete pairs reports zero pairs, not zero regressions in observed pairs. Duplicate takes are rejected.

For rater calibration, the frozen tests show a mug crossing a rim when the rubric fails to define that boundary, versus a plainly visible spoon one rater failed to note under an unambiguous rule. The helper takes independently adjudicated inputs; it does not infer disagreement reasons from ratings alone.
