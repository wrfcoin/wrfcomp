# A prospective temperature competition

This offline pilot answers one question. For the **same forecasts submitted before the weather happens**, who earns more under each of three reward rules?

One round covers one future UTC hour and a fixed set of public airports. Each participant submits one point prediction per airport. The deadline is exactly six hours before that hour. The recorder issues receipts and freezes the entries. Anyone with the frozen round, the observation archive and independently obtained file hashes can reproduce the result. Each rule has its own hypothetical 10,000-point budget. There are no WRF payments, deposits, penalties or chain writes.

## What verification means

A trusted recorder checks each participant's identity through a previously agreed channel and runs the intake commands. Participants never need access to its database. A separate witness keeps the rules digest, the timestamped round seal and the observation archive digest. Publish those records through an agreed independent channel. The software checks file integrity, timing consistency, airport coverage, observation selection and the scoring arithmetic. It cannot authenticate the recorder's clock, the identities of independent entrants, the origin of a file or the time a digest became public.

Use disposable aliases and agree that submitted predictions and receipt times will be disclosed at close. Keep the database private. It contains readable forecasts. If the witness misses the deadline, the original files are unavailable or a participant disputes their inclusion, place the round on hold. A newly calculated digest alone cannot establish earlier publication.

This pilot is separate from model promotion, [live v4 issue publication](LIVE_DAILY.md) and the [stake-weighted shadow ledger](SHADOW_LEDGER.md). It asks for a prediction of a common **valid time**. For example, a model cycle initialized at 00:00 but delivered at 04:15 cannot enter the 06:00 target in this pilot. It missed the 00:00 cutoff. A six-hour label on the model output does not establish six hours of advance notice.

## 1. Agree on the round

Use a clean checkout of the same revision throughout. Install the locked environment with `uv sync --locked`. Run the commands from the repository root. Set `ROUND` to your own working directory outside the repository and all research and evaluation folders. Only exchange the named files, never the SQLite database. The examples use a POSIX shell.

The organizer prepares `rules.json` with exactly six fields:

| Field | Contents |
| --- | --- |
| `round_id` | A unique short label, for example `trial-1`. Labels begin with a lowercase ASCII letter, then lowercase letters, digits, hyphens or underscores, 32 characters total at most. |
| `target_utc` | A future hour in `YYYY-MM-DDTHH:00:00Z` form. Open the round more than six hours ahead. |
| `participants` | A list of 2–100 distinct, pre-registered labels using the same rules. |
| `observer` | Independent observation collector's pre-agreed alias. It must be distinct from all contestants. |
| `collection_minute` | Whole minutes after the target when archive collection must start, 16 to 119 inclusive. For example, 30 fixes a one-minute start slot from target +30 minutes up to but excluding +31. |
| `baseline_tenths_c` | An object mapping each selected airport's four-character ICAO code to an integer point forecast in tenths of a degree Celsius. Use the [public airport list](../src/wrfcomp/live/stations_icao.csv). |

Use a real, independently reproducible reference available before intake. Publish the reference method, its issue and availability times, source archive digest, the observation collection plan and the software revision alongside the rules. The recorder does not choose or certify the baseline. The baseline and every entrant must use the same airports, units and target. Temperatures must be integers in the range −800 through 600 inclusive. Convert Celsius to tenths before preparing files. Do not send Kelvin values or a model initialization time in place of the target.

```sh
uv run --locked python -P -m wrfcomp.competition open "$ROUND/intake.sqlite" "$ROUND/rules.json"
```

Send the rules, printed `round_sha256` and deadline to all entrants and the witness. Keep this digest as `RULES`. The round ID, observer, collection minute, participant order, baseline, target and pilot version are bound by this digest. The file's whitespace does not matter.

## 2. Prepare and receive forecasts

Each entrant makes a private `values.json` object with the same airport keys as the baseline and their own predicted temperatures. Every airport is required exactly once. In the following commands `alice` stands for an invited alias.

```sh
uv run --locked python -P -m wrfcomp.competition prepare "$ROUND/rules.json" alice "$ROUND/values.json" > "$ROUND/alice.json"
```

Compare the embedded round digest with the one received from the witness. Retain the entry and send it privately to the recorder. The recorder checks the sender, then runs:

```sh
uv run --locked python -P -m wrfcomp.competition submit "$ROUND/intake.sqlite" alice "$ROUND/alice.json" > "$ROUND/alice.receipt.json"
```

Return the receipt to that participant. Intake uses the recorder's UTC clock after acquiring the database write lock. An entry exactly at the deadline is too late. The first accepted forecast stands. Repeating the identical entry returns its original receipt, even after the deadline. A different entry is refused. Do not overwrite a receipt file when attempting a changed submission.

## 3. Seal and check inclusion

Run at or after the deadline and **strictly before target minus 15 minutes**, the opening of the observation window. At least two timely entries are required.

```sh
uv run --locked python -P -m wrfcomp.competition seal "$ROUND/intake.sqlite" "$ROUND/sealed.json"
```

Retain the printed `seal_sha256` as `SEAL`. Give the frozen file to every participant and obtain the witness's timestamped digest before the observation window. Existing output files are never replaced. If exporting fails, re-export the already frozen round to a new filename. A late re-export cannot replace a missing timely witness record.

Each participant checks the witnessed seal against the entry and receipt they retained:

```sh
uv run --locked python -P -m wrfcomp.competition check-entry "$ROUND/sealed.json" "$ROUND/alice.json" "$ROUND/alice.receipt.json" --seal-sha256 "$SEAL"
```

## 4. Collect the observations and replay the scores

Before intake, name the independent observer and choose one collection time, such as target plus 30 minutes. Use the **first archive from the agreed collection slot** from the existing NOAA Aviation Weather Center [METAR fetch format](../src/wrfcomp/live/metar.py). Keep its exact bytes. The request must start during the announced minute and finish no later than target plus two hours. If that archive is incomplete or ambiguous, leave the round unscored. Do not fetch a replacement or discard a conflicting report. A new round requires a new target and fresh submissions. No data is fetched by these commands. The observer must supply the archive digest independently as `TRUTH`. Never choose a later correction based on the resulting rankings.

The file contains `source`, `started_at`, `completed_at`, `hours` and `reports`. The integer lookback must cover the entire observation window even for the final batch. Completion minus `hours` must be at or before target minus 15 minutes. Use at least three hours of lookback to cover any permitted finish. A time range alone cannot prove NOAA delivered every report. Use the timestamps written by `metar.fetch`. The scorer checks the airport and raw measurement time against the report metadata and uses the existing METAR decoder. The closest usable temperature within ±900 seconds counts. An equal distance favors the earlier observation. At the same measurement time an explicit COR report supersedes an original in either order. A correction without a usable temperature withdraws that time. Conflicting values with the same priority prevent settlement, even if one report simply has less precision (for example, 10 °C and 10.4 °C) or omits the temperature. Records without an airport, raw report or observation time are ignored. This pilot uses its own correction policy, separate from the live v4 builder. If any airport lacks usable truth, no partial ranking is issued.

```sh
uv run --locked python -P -m wrfcomp.competition score "$ROUND/sealed.json" "$ROUND/observations.json" --seal-sha256 "$SEAL" --truth-sha256 "$TRUTH" --round-sha256 "$RULES" > "$ROUND/result.json"
uv run --locked python -P -m wrfcomp.competition verify "$ROUND/sealed.json" "$ROUND/observations.json" "$ROUND/result.json" --seal-sha256 "$SEAL" --truth-sha256 "$TRUTH" --round-sha256 "$RULES"
```

Add `--table` to the verify command to see the entrants side by side. The table prints only after the result matches the replay. The JSON report retains the unrounded values, the signed error at each airport in tenths of a degree and the measurement offsets in seconds.

Run verification independently on a second machine. A successful replay returns `VERIFIED`. Missing data, changed bytes, mismatched receipts or an edited score cause a nonzero exit. Check the exit code before sharing a redirected result.

## Read the three awards

All forecasts are ranked by mean absolute error (MAE) in degrees Celsius. Signed station errors are prediction minus observation in tenths. Shared ranks use 1, 1, 3 ordering. Absent participants are listed separately. Relative skill is `1 − MAE / baseline MAE`, or null when the reference is perfect. Only entrants strictly beating the baseline qualify for points.

| Column | Award |
| --- | --- |
| `best` | Divide equally among the lowest-error qualifying entrants. |
| `individual` | Divide in proportion to each entrant's reduction in MAE versus the baseline. |
| `contribution` | Average the qualifying predictions at each airport. Remove one entrant and recompute MAE. Divide in proportion to the positive increases caused by removal. For a lone qualifier use the baseline as the comparison. |

Weights use exact arithmetic before whole-point allocations are rounded down. The report retains unallocated points, including the entire pool if no weight is positive. If the only two qualifiers gave identical forecasts, removing either leaves the mean unchanged, so all contribution points stay unallocated. Never add the three columns together. The contribution rule can favor complementary forecasts over the strongest individual. Compare the three columns over many independently witnessed rounds before drawing conclusions.

For a rehearsal with no real forecasts, run `uv run --locked --extra dev python -P -m pytest -q tests/test_competition.py`. The tests create synthetic data inside temporary test directories and drive the same recorder, decoder and replay checks. No test result is evidence of real weather performance.

The pilot assumes distinct invited people, one entry each. It has no automated independence, public-model copy or stake checks. It does not evaluate forecast spreads, extremes or statistical significance. Never present pilot points as ensemble promotion, the production reward formula or an actual payout.

For optional attribution, read [Replay a series of six-hour temperature rounds](FORECAST_SERIES.md) before intake. It includes a synthetic two-round archive and a read-only summary command. Existing receipts remain valid without attribution.

For read-only discovery, [export a public round catalog](ROUND_CATALOG.md). It lists invitation-only intake and verified closed report availability without exposing the roster or forecasts.
