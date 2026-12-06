# Portable episode evidence cards

Pin the exact local model, dataset, simulator and observations artifacts used to make an
offline [household scorecard](household-scorecard.md) or [grounding audit](grounding-audit.md).
The card stores relative paths, SHA-256 digests, episode seeds, scorer version and bytes,
Python version and canonical result hash. It does not contain the model or the episode
payloads. It reruns **scoring**, not model inference or the original simulation.

Save a recipe such as:

```json
{
  "artifacts": {
    "model": "model.safetensors",
    "dataset": "household-source.jsonl",
    "simulator": "household-sim.tar",
    "observations": "paired-outcomes.json"
  },
  "scorer": "household-v1",
  "seeds": [7, 42],
  "options": {"seed": 0, "resamples": 2000}
}
```

```sh
uv run python -m groot_eval.episode_evidence create recipe.json --root ./artifacts > card.json
uv run python -m groot_eval.episode_evidence reproduce card.json --root ./artifacts
```

Use the same runtime version when moving a card to another machine. A missing artifact,
digest mismatch, or different scoring/runtime version identifies the affected input without
running the score. Paths cannot escape the supplied root, and cards cannot run arbitrary
commands. A nonzero exit also reports mismatched output. Pin actual assets where possible;
hashing a descriptor only pins that descriptor, not assets it references. Artifact integrity
does not establish that the labeled observations truly came from those inputs.
