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
cluster. Below 20 independent clusters the scorecard reports point estimates only, with
`interval_status: insufficient_independent_clusters`. This is a conservative reporting floor, not
a guarantee of nominal coverage: inspect cluster balance and how representative the holdout is.
The bundled two-cluster fixture exercises scoring, not estimation of uncertainty.
