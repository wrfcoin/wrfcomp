# Compare airport point forecasts offline

Compare two model releases and one reference against the same observations at each airport, target and lead. The output includes a time series and scores for each variable and lead. It uses public airport codes and works offline. It leaves the [six-hour pilot](PROSPECTIVE_COMPETITION.md), its receipts and the probability evaluator unchanged. It makes no payment or model promotion decisions.

## Reproduce the synthetic example

Use a locked installation from the repository root. With dependencies cached, `uv sync --locked --offline --extra dev` prepares the environment. In a POSIX shell, use a new output filename.

```sh
set -eu
D=examples/comparison
PIN=2dc3f68a563784ce3cdcfaaef048f662598da20d4810f72167af669c6e27d5c5
.venv/bin/python -P -m wrfcomp.comparison "$D/manifest.json" --manifest-sha256 "$PIN" > comparison.json
cmp comparison.json "$D/comparison-v1.json"
.venv/bin/python -P -m pytest -q tests/test_comparison.py
```

The [example report](../examples/comparison/comparison-v1.json) is fictional. At six hours, four of six temperature cases match. One method arrived exactly at the cutoff for one airport, and one observation was held. The second method's MAE is 1.25 K against 1.5 K for the reference. Dew point has only three matches. The pressure reference is perfect, so relative skill is unavailable. No performance inference follows from these invented cases.

To check tamper detection, run this after the reproduction. The copy has one extra byte in its reference file. Expect exit 2 and empty stdout.

```sh
T=$(mktemp -d)
cp "$D"/*.json "$T/"
printf ' ' >> "$T/reference.json"
code=0
.venv/bin/python -P -m wrfcomp.comparison "$T/manifest.json" --manifest-sha256 "$PIN" > "$T/out" || code=$?
test "$code" -eq 2
test ! -s "$T/out"
```

## Prepare inputs in Desktop

Export the six input files below to one directory. Run the Python command once with an independently obtained manifest digest. Only use stdout after a successful exit. Import it using the [comparison v1 contract](../examples/comparison/comparison-v1.md). A viewer can select a slice and chart each airport's rows directly. It does not need to select cases, derive wind or calculate scores. Output contains the actual matched points. Keep unapproved data private.

1. Agree on the [grid](../examples/comparison/manifest.json), methods, permitted input sources and observation procedure in advance. Use UTC whole seconds in `YYYY-MM-DDTHH:MM:SSZ`. A case is one [airport](../src/wrfcomp/live/stations_icao.csv), target and integer lead of 1–240 hours. Set a common cutoff for all forecasts in that case, strictly between issue and target. A six-hour issue lead need not mean six hours of advance notice.
2. Write [releases.json](../examples/comparison/releases.json) mapping each of four distinct IDs to a nonempty text description. The example uses short fictional labels. For reproducibility include code, weights, configuration and source version identifiers, and the truth selection rule. Hash the decoded UTF-8 text of each description as `release_sha256`. Use distinct forecast release digests. IDs and source IDs start with a lowercase ASCII letter and allow lowercase letters, digits, underscores and hyphens, up to 32 characters.
3. Write [reference.json](../examples/comparison/reference.json), [first.json](../examples/comparison/first.json) and [second.json](../examples/comparison/second.json) with roles `reference`, `method` and `method`. Include one row per grid case. Record `airport`, `target_utc`, `lead_hours`, `issued_utc`, `inputs_available_utc`, `available_utc` and `values`. Issue plus lead must equal target. Record when the last required input actually became available and when the output was available. Require issue ≤ inputs ≤ output. Output and inputs must both precede the cutoff for a match.
4. Write [truth.json](../examples/comparison/truth.json) with role `truth`. Use one row per airport and target, shared across leads. Include `airport`, `target_utc`, `available_utc` strictly after target, `status` (`ok` or `held`) and `values`. Use explicit nulls for unavailable fields. Never drop rows to conceal gaps.
5. Finalize `manifest.json` with schema `wrfcomp-points-v1`, source `synthetic` or `offline`, `grid` and four evidence records in order of truth, reference, first and second. Each file has `id`, `role`, `source_id`, `release_sha256`, `fields` and `rows`. Copy the first four fields into its evidence record and add `sha256` over the original file bytes. Preserve the manifest's exact bytes and their SHA-256 separately. File digests use lowercase hex. The exporter rejects duplicate JSON keys, extra fields, identity mismatches, duplicate cases and incomplete grids before emitting a report.

## Point data and matching

Each file's `fields` maps each of the five keys to `unit`, `level` and `period` exactly as below. Every row has a `values` object with all five keys and finite numbers or null. Use instantaneous points only.

| Key | Unit | Level | Period | Meaning |
| --- | --- | --- | --- | --- |
| t2m | K | 2m-agl | instant | Air temperature |
| td2m | K | 2m-agl | instant | Dew point |
| u10 | m/s | 10m-agl | instant | Eastward wind |
| v10 | m/s | 10m-agl | instant | Northward wind |
| msl | Pa | mean-sea-level | instant | Mean sea-level pressure |

Use 193.15–333.15 K, dew point at or below air temperature, wind speed up to 90 m/s and sea-level pressure of 85,000–109,000 Pa. Never substitute station pressure or an altimeter setting. Leave msl null if only station pressure exists. Accumulated precipitation needs matching accumulation intervals and is outside this instantaneous format.

Each slice retains all declared cases. A hold takes priority, then late availability, missing inputs and calm direction. An unusable value in any of the four series excludes that case for all four in the affected slice. Speed is the vector length. Meteorological direction is `degrees(atan2(-u10, -v10)) mod 360`. A calm vector has zero speed and undefined direction. Either missing component excludes both derived fields.

Compute errors as forecast minus observation, wrapping direction to [−180°, 180°). A 1° forecast against 359° gives +2°. Bias averages these signed errors. MAE averages their magnitudes. Compare each magnitude to the matched reference for wins, ties and losses. Skill is one minus the ratio of summed absolute errors to the reference sum. A zero denominator yields null skill. No matches yields null metrics. Score before rounding display values to six decimals. Never pool unlike variables or leads.

Digests and declared times establish consistency only. They cannot authenticate the clock, prove timely publication or establish which model ran. Metadata checks cannot detect an in-range station pressure falsely labeled as sea-level pressure. Retain independent source and availability records for review. Airport cases can be correlated and the selected sample can change by variable.
