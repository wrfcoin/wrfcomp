"""Compare forecast skill, ensemble contribution and paper rewards without changing settlement."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict
from pathlib import Path

from wrfcomp.harness.schemas import Scorecard
from wrfcomp.pofs_shadow import ComputePoolSettlement

QUARTERS = tuple(f"{year}-Q{q}" for year in (2023, 2024) for q in range(1, 5))
MODELS = {"v3": ("gefs-station-corrected", "3"), "v4": ("gefs-station-corrected-own", "1")}


def _ranks(values: Iterable[float]) -> dict[float, int]:
    """Exact ties occupy the same place, e.g. 1, 1, 3."""
    ranks = {}
    for i, value in enumerate(sorted(values, reverse=True), 1):
        if not math.isfinite(value):
            raise ValueError("cannot rank a non-finite metric")
        ranks.setdefault(value, i)
    return ranks


def settlement_board(settlement: ComputePoolSettlement) -> dict:
    """Report one existing compute settlement. Only eligible entrants compete for ranks."""
    eligible = [p for p in settlement.payouts if p.status == "eligible"]
    skill = _ranks(p.crpss for p in eligible if p.crpss is not None)
    contribution = _ranks(p.delta_crps for p in eligible if p.delta_crps is not None)
    reward = _ranks(p.reward for p in eligible if p.reward > 0)
    rows = []
    for p in settlement.payouts:
        ranked = p.status == "eligible"
        rows.append(
            {
                **asdict(p),
                "skill_rank": skill.get(p.crpss) if ranked else None,
                "contribution_rank": contribution.get(p.delta_crps) if ranked else None,
                "reward_rank": reward.get(p.reward) if ranked else None,
            }
        )
    rows.sort(key=lambda row: (row["skill_rank"] or math.inf, row["miner_id"]))
    return {
        "mode": "paper",
        "pool_amount": settlement.pool_amount,
        "total_paid": settlement.total_paid,
        "total_slashed": settlement.total_slashed,
        "unpaid_remainder": settlement.unpaid_remainder,
        "rows": rows,
    }


def _comparison(card: Scorecard, reference: Scorecard, variable: str, lead: int) -> dict:
    """Check the published comparison against the matching GEFS loss, before ranking."""
    if (
        card.sealed_data_used
        or reference.sealed_data_used
        or reference.model_id != "noaa-gefs"
        or card.baseline_id != reference.model_id
        or card.baseline_sha256 != reference.forecast_sha256
        or any(
            getattr(card, name) != getattr(reference, name)
            for name in (
                "harness_version",
                "protocol_version",
                "truth_sha256",
                "thresholds_sha256",
                "period_start",
                "period_end",
                "n_init_times",
                "init_hours_scored",
                "n_stations",
                "leads_scored",
            )
        )
    ):
        raise ValueError("scorecard does not match the GEFS reference")
    if variable not in card.metrics or variable not in reference.metrics:
        raise ValueError(f"unavailable variable: {variable}")
    if lead not in reference.leads_scored:
        raise ValueError(f"unavailable lead: {lead}h")
    metric, base = card.metrics[variable][str(lead)], reference.metrics[variable][str(lead)]
    if (
        not metric.n_pairs
        or metric.n_pairs != base.n_pairs
        or metric.n_masked_no_threshold != base.n_masked_no_threshold
    ):
        raise ValueError("incompatible coverage")
    for skill, loss, reference_loss in (
        (metric.crpss_vs_baseline, metric.loss, base.loss),
        (metric.crpss_vs_baseline_ecdf, metric.loss_ecdf, base.loss_ecdf),
    ):
        if skill is None or loss is None or reference_loss is None or reference_loss <= 0:
            raise ValueError("undefined skill or loss")
        # Published losses and skill are rounded separately. Do not round scores for rank.
        if not math.isclose(skill, 1 - loss / reference_loss, abs_tol=1e-8, rel_tol=0):
            raise ValueError("reported skill disagrees with published losses")
    return {"crpss": metric.crpss_vs_baseline, "crpss_ecdf": metric.crpss_vs_baseline_ecdf}


def _candidate(path: Path) -> Scorecard:
    verdict = json.loads(path.with_name("verdict.json").read_text(encoding="utf-8"))
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != verdict["scorecards"][path.name]:
        raise ValueError(f"{path.parent.name}: candidate digest mismatch")
    return Scorecard.model_validate_json(raw)


def historical_board(quarter: str, variable: str, lead: int, *, root: Path = Path(".")) -> dict:
    """Compare the two archived models on a single field, quarter and lead. No receipts inferred."""
    if quarter not in QUARTERS:
        raise ValueError(f"unsupported quarter: {quarter}")
    inventory = json.loads((root / "experiments/REFERENCES.json").read_text(encoding="utf-8"))
    expected = inventory["periods"][quarter]["references"]["noaa-gefs"]["scorecard_sha256"]
    raw = (root / "experiments" / f"gefs_{quarter}.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{quarter}: GEFS reference digest mismatch")
    ref = Scorecard.model_validate_json(raw)
    start = ref.period_start
    if f"{start.year}-Q{(start.month - 1) // 3 + 1}" != quarter:
        raise ValueError("reference does not match the requested quarter")
    rows = []
    for model, identity in MODELS.items():
        folder = root / "results" / f"gefs-station-corrected-{model}" / quarter[:4]
        paths = list(folder.glob(f"promotion_{quarter}_*/candidate_vs_noaa-gefs.json"))
        if len(paths) != 1:
            raise ValueError(f"{quarter} {model}: expected one GEFS comparison, found {len(paths)}")
        card = _candidate(paths[0])
        if (card.model_id, card.model_version) != identity:
            raise ValueError(f"{quarter} {model}: unexpected candidate identity")
        rows.append(
            {
                "model": model,
                "forecast_sha256": card.forecast_sha256,
                **_comparison(card, ref, variable, lead),
                "gefs_gate_all_variables": card.passed_gate,
                "status": "uncommitted",
                "reward": 0.0,
                "contribution_rank": None,
                "reward_rank": None,
            }
        )
    ranks = _ranks(row["crpss"] for row in rows)
    for row in rows:
        row["skill_rank"] = ranks[row["crpss"]]
    rows.sort(key=lambda row: (row["skill_rank"], row["model"]))
    return {
        "mode": "historical",
        "quarter": quarter,
        "variable": variable,
        "lead_hours": lead,
        "baseline": ref.model_id,
        "baseline_sha256": ref.forecast_sha256,
        "truth_sha256": ref.truth_sha256,
        "n_stations": ref.n_stations,
        "n_pairs": ref.metrics[variable][str(lead)].n_pairs,
        "rows": rows,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Rank archived forecasts from the wrfcomp repository root.")
    parser.add_argument("--quarter", choices=QUARTERS, help="default: all eight quarters separately")
    parser.add_argument("--variable", default="t2m", choices=("t2m", "td2m", "u10", "v10", "msl"))
    parser.add_argument("--lead", type=int, default=6, help="hours from model initialization (default: 6)")
    parser.add_argument("--json", action="store_true", help="include exact scores and provenance")
    args = parser.parse_args(argv)
    quarters = (args.quarter,) if args.quarter else QUARTERS
    try:
        boards = [historical_board(q, args.variable, args.lead) for q in quarters]
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(boards, indent=2, allow_nan=False))
        return
    print(f"Historical skill vs NOAA GEFS | {args.variable} | {args.lead}h from initialization")
    print("No commitment receipts: uncommitted models earn zero. No ensemble or payment ranks.")
    print("Quarter     Pairs   Rank   Model    Skill     ECDF")
    for board in boards:
        for row in board["rows"]:
            print(
                f"{board['quarter']}  {board['n_pairs']:>7}   {row['skill_rank']:>4}   "
                f"{row['model']:>5}   {row['crpss']:>7.2%}  {row['crpss_ecdf']:>7.2%}"
            )


if __name__ == "__main__":
    main()
