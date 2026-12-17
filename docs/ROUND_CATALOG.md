# Discover temperature rounds offline

The [public catalog](../examples/catalog/catalog-v1.md) gives Web and Desktop a dated list of [pilot](PROSPECTIVE_COMPETITION.md) rounds. It shows the target hour, deadline, airport count, intake status and whether a verified report is available in the dataset. All submissions require a private invitation. The catalog cannot register anyone, accept forecasts or pay rewards.

## Reproduce the example

Use the locked Python environment from the repository root. All example inputs, forecasts, observations and approvals are synthetic.

```sh
set -eu
DEMO=examples/catalog
PIN=c36e24e1b973a43a6518fad813a4f1ae958dbf0026d41897b65a15dfe6b8546e
.venv/bin/python -P -m wrfcomp.catalog "$DEMO/index.json" --index-sha256 "$PIN" > catalog-output.json
cmp catalog-output.json "$DEMO/catalog-v1.json"
```

Choose a new output file. A nonzero exit invalidates the redirected file. The command makes no network requests and leaves source files unchanged. The [expected bytes](../examples/catalog/catalog-v1.json) have SHA-256 `69d66797fe88437ef4f66f79d02a616b14a799a3bfd9a618d2a33238e30030bf`.

At the simulated snapshot, demo-3 has an hour left for invited entrants. Demo-2 is on hold. Only demo-1 has a released [Desktop report](../examples/catalog/demo-1/round-report.json). The example pins show file consistency. They cannot establish independent publication.

## Assemble the private inputs

Keep the input tree private. Share only the generated catalog after review. Report distribution requires separate approval. The example tree includes invented rosters and baseline values for testing.

1. Obtain the organizer's [index](../examples/catalog/index.json) and independently recorded SHA-256 of its exact bytes. Use schema `wrfcomp-catalog-index-v1`, source `pilot` or `synthetic`, and a fixed UTC snapshot time `as_of_utc` no later than the current clock. The rounds array can be empty. Use a unique, deliberately public round ID for each listing. Never encode personal identifiers, addresses or secrets into labels.
2. Place each original `rules.json` in a directory named for its round ID beside the index. Check `round_sha256` against the witnessed digest from the pilot's open command. It covers the pilot version and canonical rules. The exporter validates the original rules and derives the cutoff and airport count. It never reads the intake database or an entry file.
3. Record `status` as `accepting` only while the recorder accepts entries from existing invitees before cutoff. Use `closed` from cutoff onward or `held` for a suspended round. Set `report` to null by default. A report left in a directory never enables publication.
4. For a closed, approved release, place `round-report.json` beside its rules. Use the [Desktop wrapper](FORECAST_SERIES.md) with exactly three strings, `sealed`, `observations` and `result`, preserving original UTF-8 text including line endings. Obtain the observer's archive digest and the witnessed seal digest independently. Record these as `truth_sha256` and `seal_sha256`, plus the approved wrapper's file digest `sha256` and byte count `bytes` in the index's report object. Recording that object authorizes listing the report in this snapshot. Confirm authorization before pinning the index.

The exporter checks all pins, replays the unchanged pilot scorer against temporary copies of the embedded seal and observations, checks observation completion against the snapshot, and compares the entire canonical result. Invalid evidence stops the whole export. No availability is inferred from elapsed time. The recorder and witness remain responsible for consent, accurate clocks, eligibility, timely publication and resolving disputes.

## Consume the snapshot

Validate the [v1 contract](../examples/catalog/catalog-v1.md) and label synthetic data clearly. Display status as of the recorded time. Obtain a fresh snapshot before relying on intake status. Route available reports through an independently approved asset mapping keyed by digest. Verify the byte count and SHA-256 before import, then replay with independent witness pins. Never derive a URL from the round ID. The catalog supplies no endpoint or automatic submission path.
