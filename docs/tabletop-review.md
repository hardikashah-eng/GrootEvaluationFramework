# Offline tabletop review queues

This metadata-only example prepares a blind annotation queue for prerecorded
civilian household tabletop clips. It never copies or executes a model, clip,
or simulation. Use neutral clip filenames corresponding to review IDs and
check that the recordings themselves contain no identifying overlay before
sharing them with a reviewer.

Create a local input containing clip, reference and policy IDs:

```json
{"clips":[{"clip_id":"cup-1","reference_id":"ref-1","policy_id":"sample-A",
  "reuse_rights":{"status":"documented","evidence_reference":"local consent record",
    "public_example_allowed":true}},
  {"clip_id":"cup-2","reference_id":"ref-2","policy_id":"sample-B"}]}
```

```sh
python -m groot_eval.tabletop_review blind clips.json --seed 7 --private-map private.json > queue.json
python -m groot_eval.tabletop_review rights clips.json
python -m groot_eval.tabletop_review blind clips.json --seed 7 --private-map public-private.json --public-example > public-queue.json
```

The review queue contains opaque review IDs and a versioned submission envelope. Keep the private map and seed with
the coordinator, never with the reviewer. Exclusive creation prevents
overwriting an existing map. This is controlled blinding, not cryptographic
anonymization; the assigned IDs and ordering are reproducible using the
coordinator's source and seed. The public queue declares `schema_version: 2`, a `queue_id`, the
`household-cup-placement-v1` label schema, and the allowed vocabulary
(`cup-in-tray`, `cup-outside`, `unobservable`). Copy these three
envelope fields from the queue into the submission, for example:

```json
{"schema_version":2,"queue_id":"<copy from queue.json>",
 "label_schema":"household-cup-placement-v1",
 "reviews":[{"review_id":"clip-000001","label":"cup-in-tray"}]}
```

Join locally:

```sh
python -m groot_eval.tabletop_review join reviews.json --private-map private.json
```

The join validates the full private map, binds the submission to its deterministic
queue identity, restores the exact IDs and counts unreviewed clips. Only the
declared identifier and annotation fields are emitted; extra private metadata
is not copied. Unknown labels or unsupported versions are rejected. Version 1
queues must be regenerated and annotated again because they lack queue identity
and a pinned vocabulary. The queue digest detects accidental mix-ups; it is not
a signature or protection against a deliberate coordinator-side forgery. Rights receipts are
user-supplied assertions, not legal verification. Unknown or restricted rights
(and documented rights without explicit example permission) are excluded by
`--public-example`. The command outputs only metadata; it does not publish
anything or authorize use of source material.
