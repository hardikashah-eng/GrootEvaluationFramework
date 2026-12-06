# Held-out household-task scorecard

```sh
uv run python -m groot_eval.household_scorecard benchmarks/livechorebench/examples/household-scorecard.json
```

Build the held-out split before selecting or tuning either policy. One row is one paired episode:
baseline and candidate must both use the same initial scene, object family, task variant and seed.
Encode those run keys in the episode ID or retain them in the evidence manifest. Use stable canonical
scene and family IDs across both splits; don't relabel near-duplicates to pass the check. The scorer
fails if either namespace overlaps between calibration and holdout, even if the episode IDs differ.

Only held-out rows contribute to the reported rates and paired delta. The percentile bootstrap
resamples entire connected scene/family clusters with replacement, preserving pairs inside each
cluster. A single independent cluster produces no interval. The bundled synthetic fixture is for
mechanical validation only; two clusters do not establish a useful production confidence interval.
