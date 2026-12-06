# Paired tabletop grounding audit

Run the bundled **synthetic** prediction fixture offline:

```sh
uv run python -m groot_eval.grounding_audit benchmarks/livechorebench/examples/grounding-audit.json
```

For each scene, author four labeled rows: the reference, a paraphrase that preserves the target,
an object swap that changes it, and an instruction with no unambiguous target. Record the exact scene
and instruction in the underlying dataset; give the scorer stable object IDs and an aligned prediction
for each row. A null prediction is explicit abstention. A missing row or field is not abstention.

Choose the confidence cutoff before a held-out run. An accepted wrong object or a committed answer on an
ambiguous instruction counts as a false pass. Report correct grounding, ambiguous abstention, false passes,
all-variants pair pass, and confidence Brier score and reliability bins (on committed predictions before
thresholding, excluding explicit abstentions). Brier and bins are descriptive; small fixtures don't establish
calibration. This scorer runs no vision model and sends no commands to a robot.
