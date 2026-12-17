# Replay a series of six-hour temperature rounds

This offline report compares point forecasts on public airport observations. It keeps the [pilot rules, receipts and scores](PROSPECTIVE_COMPETITION.md) intact. Each award column represents a separate simulation. No WRF is paid. This workflow makes no network requests and does not evaluate models for promotion.

## Reproduce the synthetic report

Use the locked Python environment from the repository root. With dependencies already cached, run the following in a POSIX shell.

```sh
set -eu
uv sync --locked --offline
DEMO=examples/accuracy
PIN=cabd6fa47be9b87f2e603c4b1f2659d7bab35f735aecf330ceb21f8d6441fd80
.venv/bin/python -P -m wrfcomp.series report "$DEMO/manifest.json" --manifest-sha256 "$PIN" > report.json
cmp report.json "$DEMO/report-v1.json"
```

Use a new output filename. The report command reads the archive, verifies every round and emits one JSON document on success. A nonzero exit invalidates the redirected file. The [interchange contract](../examples/accuracy/report-v1.md) and [golden report](../examples/accuracy/report-v1.json) are suitable for offline display tests. For single-round imports, [round-report.json](../examples/accuracy/round-report.json) contains the original UTF-8 strings under `sealed`, `observations` and `result`. [witness.json](../examples/accuracy/witness.json) contains the matching round, seal and truth pins. Both files describe demo-1. All clocks, people, methods, forecasts, observations and witness records in the example are fictional.

In demo-1 the observed temperatures are 10 and 20 °C. The baseline is 5 °C warm at both airports. Iris and Reed each submit 11 and 21 °C using Breeze 1.0. That gives the method two matched cases with MAE 1 °C and bias +1 °C. Fern edits the output to 8 and 18 °C. The resulting −2 °C bias belongs to Fern alone. Demo-2 has a missing observation archive. Iris changes alias and uses release 2.0. That release has one held round and no measured error. The missed invitation has no known person or method.

## Bind attribution at intake

Agree on a recorder, witness, independent observer and public aliases as in the pilot. Check the roster and consent through an independent channel. Publish only agreed pseudonyms. Keep private inputs, receipts and the database off the public report. Use the original `open` and `prepare` commands. Before the deadline the entrant sends the recorder the entry and a separate declaration like this synthetic example.

```json
{
  "person": "iris",
  "method": {
    "name": "breeze",
    "release": "1.0",
    "sha256": "49df3e4878a74f22af3dace2b28b5568c98759e69b10de460392518a4bb29834"
  },
  "manual_edit": false
}
```

Use JSON null for `person` without explicit opt-in. The person or team alias and method name follow the pilot alias rules. A release starts with an ASCII letter or digit and allows letters, digits, dots, underscores and hyphens up to 64 characters. Agree on an immutable method artifact covering the code, configuration and weights. Record its lowercase SHA-256. A changed artifact gets a separate row even if the release text stays the same. Mark any human adjustment true. The declaration records a claim. Software cannot determine which model ran or whether someone edited its output.

Set `R` to the private round directory on each machine. The recorder uses the new submit command **on first intake**. The original submit command can then return its unchanged four-field receipt for that same entry.

```sh
python -P -m wrfcomp.series submit "$R/intake.sqlite" north "$R/entry.json" "$R/declaration.json" > "$R/binding-north.json"
python -P -m wrfcomp.competition submit "$R/intake.sqlite" north "$R/entry.json" > "$R/receipt.json"
```

The first command commits the receipt and binding digest in one recorder transaction. Identical retries recover the same binding. An earlier ordinary submission cannot acquire attribution later. The recorder sends both files privately to the entrant. The entrant checks their retained entry, declaration and receipt against the binding.

```sh
python -P -m wrfcomp.series confirm "$R/rules.json" "$R/entry.json" "$R/receipt.json" "$R/declaration.json" "$R/binding-north.json"
```

The witness obtains the binding from the recorder and the confirmed digest independently from the entrant. Compare the agreed rules with the receipt and verify the digest below matches the entrant's confirmation. Retain the first agreed pair of digest and witness timestamp in a separate record **strictly before target minus six hours**. Return that record to both parties. Do not pass forecast values to the witness.

```sh
python -P -m wrfcomp.series witness "$R/rules.json" "$R/binding-north.json"
```

The binding hashes the complete versioned sidecar including the four receipt fields and the declaration. Use SHA-256 over the pilot's sorted compact JSON encoding. Witness and receipt times use UTC with six fractional digits, for example `20240201T051000.000000Z`. The witness command reads its own clock. The confirmation command can be repeated later and cannot establish the time of publication.

## Assemble the evidence index

Follow the existing seal, check-entry, observation and verification procedure. Preserve original files. Obtain an independently assembled [manifest](../examples/accuracy/manifest.json) and its exact file SHA-256 through the agreed witness channel. Check it against retained records for every expected round and entry, including any holds. A hash computed from the download alone cannot prove completeness, identity, consent, reliable clocks or timely publication.

* Use schema `wrfcomp-series-v1` and a single source, `synthetic` or `pilot`. Use distinct round IDs and target hours. Keep the reference method, geography and observing policy comparable within a series.
* Each round directory is named by round ID and contains the original `sealed.json`. Supply the pilot rules digest and exact seal file digest. Under `bindings`, map each attributed round alias to the independently retained witness pair. Include one `binding-ALIAS.json` per pair. Replay checks the entire receipt against the seal and requires receipt time ≤ witness time < cutoff. Keep legacy entries unbound. Never reuse a round alias as a person identifier.
* A scored round requires `reason` null, the observer's exact `truth_sha256`, `observations.json` and `result.json`. The pilot replays all awards and compares the complete result using canonical JSON. The report independently reconstructs each airport's error and matched baseline from the sealed values and replayed truth.
* For a verified seal with missing observations or a dispute, use a short reason such as `missing-observations` or `disputed` and null truth digest. Keep any disputed settlement files separately. Held directories omit observations and results. A missed invitation is an alias absent from the seal. Missing or inconsistent required evidence stops the report. An unverifiable seal must be resolved outside this format. Never silently omit a disputed binding or replace a late witness record.

Each summary pools integer errors over its matched airport and target pairs. MAE averages absolute errors and bias averages signed forecast minus observation errors. Skill is one minus the ratio of total absolute error to matched baseline absolute error. A perfect baseline gives null skill. Zero scored cases gives null metrics. Compare coverage before comparing summaries. Different people may have different sets of rounds.

A person can appear only once per round. Unedited forecasts with one method digest must agree within a round. They contribute one set of cases and one round to the method, while its paper points sum the actual allocations to those entries. Edited entries count only for an opted-in person. The three alternative award columns preserve the pilot's rounding and unallocated points. Never add them together or combine person and method totals.
