# Forecast leaderboard

Which model made the best predictions? Which model helped the ensemble most? Who received the largest share of a simulated pool? These can have three different answers.

## Compare the archived models

From the repository root run:

```sh
uv run --locked python -P -m wrfcomp.leaderboard
uv run --locked python -P -m wrfcomp.leaderboard --quarter 2024-Q1 --variable t2m --lead 6 --json
```

The first command compares six-hour temperature forecasts for each of the eight archived quarters separately. Choose temperature (`t2m`), dew point (`td2m`), eastward or northward wind (`u10`, `v10`) or sea-level pressure (`msl`). Common leads are 3, 6, 12, 24 and 48 hours from initialization. A one-hour comparison with raw GEFS is unavailable. The report refuses a missing lead instead of substituting a different horizon.

Each quarter compares the [v3](../results/gefs-station-corrected-v3/summary.json) and [v4](../results/gefs-station-corrected-v4/summary.json) station-corrected forecasts against the same raw NOAA GEFS reference. The fair skill score is one minus the ratio of the model's loss to the GEFS loss. The locked evaluator includes both ordinary and tail-weighted errors in that loss. Higher is better. The ECDF column gives the companion estimate from the empirical ensemble distribution. See the [verification protocol](VERIFICATION_PROTOCOL.md).

For example, in 2024 Q1 v4 had 26.94% skill versus 25.34% for v3 at six hours for temperature, on 90,296 matched pairs. The difference is 1.60 percentage points of skill on that comparison. Those are retrospective scores. The lead measures time from the model cycle, which can precede a live submission by hours.

The JSON includes the reference and forecast digests, truth digest, pair and station counts, unrounded stored scores and the candidate's all-variable GEFS gate. The rank is based on the selected fair score alone. Promotion also requires the other gates and reference periods. Use the locked promotion check for that decision.

The command reads the pinned GEFS card and the corresponding candidate comparisons from a trusted checkout. It checks the GEFS file digest against the reference inventory and each candidate file against its adjacent promotion verdict. It then checks compatible periods, versions, coverage and the two published loss ratios. It does not regenerate forecasts or independently certify the input data. There are no recorder receipts for these historical entries. Their status is `uncommitted`, rewards are zero, and ensemble and reward ranks are absent. No data is downloaded or published.

## Compare one paper settlement

Pass an existing `ComputePoolSettlement` from [the shadow ledger](SHADOW_LEDGER.md) to the reporting function. For an epoch settlement use its `compute` member.

```python
from wrfcomp.leaderboard import settlement_board

report = settlement_board(settlement)
for row in report["rows"]:
    print(row["miner_id"], row["skill_rank"], row["contribution_rank"],
          row["reward_rank"], row["status"])
```

| Rank | Value used | Meaning |
| --- | --- | --- |
| `skill_rank` | `crpss` | Individual predictive skill for this settlement |
| `contribution_rank` | `delta_crps` | Marginal contribution as calculated by the ledger |
| `reward_rank` | `reward` | Positive paper payment after the existing rules and stake weighting |

Only entries marked `eligible` by the ledger compete for these ranks. Eligibility means admission to scoring. An eligible entrant with a negative composite score can be slashed and excluded from the final ensemble while still receiving skill and contribution ranks. In that case its contribution reflects the pool when it was evaluated, which can differ from the final pool. Other entries remain visible with their original status and any diagnostics or penalties. Missing scores have no rank. A zero payment has no reward rank. Exact ties share a rank and use the next occupied position (1, 1, 3). The display orders by individual rank, then participant ID. Scores are never rounded before ranking.

The function copies the results, including stake, composite score, gross reward and slash. It neither reallocates the pool nor changes eligibility. The scorecard-only settlement approximates the ensemble with losses and cannot measure full ensemble diversity. Use the raw ensemble settlement to study that distinction.

See the fixed-seed test in [test_leaderboard.py](../tests/test_leaderboard.py) for a case where the strongest individual forecast and the most useful ensemble contribution come from different participants. These reports are research diagnostics. No WRF is paid.
