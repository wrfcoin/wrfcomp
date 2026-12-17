"""Real committed model records and a fixed-seed, synthetic paper competition."""

import json
from dataclasses import replace

import numpy as np
import pytest
from pofs_fixtures import recorded_epoch

from wrfcomp.leaderboard import historical_board, main, settlement_board
from wrfcomp.pofs_shadow import MinerEntry, ShadowLedgerParams


def _competition():
    rng = np.random.default_rng(123)
    obs = rng.normal(0.0, 2.0, 600)

    def model(scale):
        return obs[:, None] + rng.normal(0, scale, (600, 1)) + rng.normal(0, scale, (600, 31))

    baseline, a, b = model(2.0), model(1.0), model(1.1)
    c = a + rng.normal(0, 0.35, (600, 1))
    miners = [MinerEntry(k, stake=100, forecast=f) for k, f in zip("ABC", (a, b, c), strict=True)]
    miners.append(MinerEntry("copy", stake=100, forecast=a))
    return recorded_epoch(
        miners,
        pool_amount=1000,
        params=ShadowLedgerParams(alpha_slash=0.5),
        baseline_forecast=baseline,
        obs=obs,
    )


def test_best_individual_can_differ_from_largest_paper_payment():
    settlement = _competition()
    board = settlement_board(settlement)
    rows = {row["miner_id"]: row for row in board["rows"]}
    assert [r["miner_id"] for r in board["rows"]] == ["A", "C", "B", "copy"]
    assert rows["A"]["skill_rank"] == 1
    assert rows["B"]["skill_rank"] == 3
    assert rows["B"]["contribution_rank"] == rows["B"]["reward_rank"] == 1
    assert rows["copy"]["status"] == "clone"
    assert rows["copy"]["skill_rank"] is None and rows["copy"]["reward_rank"] is None
    assert board["total_paid"] == pytest.approx(1000)
    for p in settlement.payouts:
        assert rows[p.miner_id]["reward"] == p.reward
        assert rows[p.miner_id]["delta_crps"] == p.delta_crps
        assert rows[p.miner_id]["stake"] == p.stake
        assert rows[p.miner_id]["slash"] == p.slash
    assert settlement_board(replace(settlement, payouts=settlement.payouts[::-1])) == board
    json.dumps(board, allow_nan=False)


def test_shared_ranks_without_an_id_tiebreak_or_a_zero_payout_winner():
    settlement = _competition()
    a, b, c, copy = settlement.payouts
    tied = replace(c, crpss=a.crpss)
    board = settlement_board(replace(settlement, payouts=(tied, b, a, copy)))
    assert [(r["miner_id"], r["skill_rank"]) for r in board["rows"]] == [
        ("A", 1),
        ("C", 1),
        ("B", 3),
        ("copy", None),
    ]
    no_receipt = replace(a, status="uncommitted", reward=0.0, delta_crps=None, composite_score=None)
    unpaid = replace(settlement, payouts=(no_receipt,), total_paid=0, unpaid_remainder=1000)
    row = settlement_board(unpaid)["rows"][0]
    assert row["skill_rank"] is row["contribution_rank"] is row["reward_rank"] is None
    assert row["crpss"] == a.crpss
    eligible = replace(no_receipt, status="eligible", delta_crps=0.0, composite_score=0.0)
    assert settlement_board(replace(unpaid, payouts=(eligible,)))["rows"][0]["reward_rank"] is None


@pytest.mark.parametrize("year", [2023, 2024])
@pytest.mark.parametrize("quarter", [1, 2, 3, 4])
def test_archived_six_hour_temperature_comparisons(year, quarter):
    period = f"{year}-Q{quarter}"
    result = historical_board(period, "t2m", 6)
    assert result["quarter"] == period and result["n_stations"] == 500
    assert result["n_pairs"] > 0
    assert result["mode"] == "historical"
    best, other = result["rows"]
    assert (best["model"], other["model"]) == ("v4", "v3")
    assert best["skill_rank"] == 1 and best["crpss"] > other["crpss"]
    assert best["reward"] == other["reward"] == 0
    assert best["status"] == other["status"] == "uncommitted"
    assert best["contribution_rank"] is None and best["reward_rank"] is None
    assert best["forecast_sha256"] != other["forecast_sha256"]


def test_archived_longer_lead_tie_and_missing_lead():
    board = historical_board("2024-Q1", "t2m", 12)
    assert [row["skill_rank"] for row in board["rows"]] == [1, 1]
    with pytest.raises(ValueError, match="lead"):
        historical_board("2024-Q1", "t2m", 1)
    with pytest.raises(ValueError, match="quarter"):
        historical_board("2025-Q1", "t2m", 6)


def test_cli(capsys):
    main(["--quarter", "2024-Q1", "--json"])
    (board,) = json.loads(capsys.readouterr().out)
    assert board["rows"][0]["crpss"] == pytest.approx(0.2694286688)
    main([])
    output = capsys.readouterr().out
    assert "2023-Q1" in output and "2024-Q4" in output and "uncommitted" in output
    with pytest.raises(SystemExit) as err:
        main(["--quarter", "2024-Q1", "--lead", "1"])
    assert err.value.code == 2
    assert not capsys.readouterr().out


def test_corrupted_reference_cannot_supply_a_ranking(tmp_path):
    from pathlib import Path

    (tmp_path / "experiments").mkdir()
    for name in ("REFERENCES.json", "gefs_2024-Q1.json"):
        path = Path("experiments") / name
        (tmp_path / path).write_bytes(path.read_bytes())
    with (tmp_path / path).open("ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="reference digest"):
        historical_board("2024-Q1", "t2m", 6, root=tmp_path)


@pytest.mark.parametrize(
    "change",
    [
        "truth",
        "sealed",
        "baseline",
        "count",
        "mask",
        "loss",
        "ecdf",
        "model_id",
        "model_version",
        "n_stations",
        "period_end",
        "thresholds_sha256",
        "harness_version",
    ],
)
def test_incomparable_cards_are_refused(monkeypatch, change):
    from wrfcomp import leaderboard

    load = leaderboard._candidate

    def changed(path):
        card = load(path)
        if card.model_id != "gefs-station-corrected":
            return card
        if change in {
            "model_id",
            "model_version",
            "n_stations",
            "period_end",
            "thresholds_sha256",
            "harness_version",
        }:
            return card.model_copy(update={change: None})
        if change in {"truth", "baseline"}:
            return card.model_copy(update={f"{change}_sha256": "0" * 64})
        if change == "sealed":
            return card.model_copy(update={"sealed_data_used": True})
        metric = card.metrics["t2m"]["6"]
        field = {
            "count": "n_pairs",
            "mask": "n_masked_no_threshold",
            "loss": "loss",
            "ecdf": "crpss_vs_baseline_ecdf",
        }[change]
        card.metrics["t2m"]["6"] = metric.model_copy(update={field: getattr(metric, field) + 1})
        return card

    monkeypatch.setattr(leaderboard, "_candidate", changed)
    with pytest.raises(ValueError):
        historical_board("2024-Q1", "t2m", 6)


@pytest.mark.parametrize("damage", ["changed", "missing", "duplicate", "wrong_digest"])
def test_candidate_must_match_its_archived_verdict(tmp_path, damage):
    from pathlib import Path
    from shutil import copytree

    copytree("experiments", tmp_path / "experiments")
    root = Path("results/gefs-station-corrected-v3/2024")
    (source,) = root.glob("promotion_2024-Q1_*")
    folder = copytree(source, tmp_path / source)
    other = Path("results/gefs-station-corrected-v4/2024")
    copytree(other, tmp_path / other)
    if damage == "duplicate":
        copytree(folder, folder.with_name(folder.name + "_extra"))
    elif damage == "missing":
        (folder / "verdict.json").unlink()
    elif damage == "wrong_digest":
        verdict = folder / "verdict.json"
        data = json.loads(verdict.read_bytes())
        data["scorecards"]["candidate_vs_noaa-gefs.json"] = "0" * 64
        verdict.write_text(json.dumps(data), encoding="utf-8")
    else:
        with (folder / "candidate_vs_noaa-gefs.json").open("ab") as f:
            f.write(b"\n")
    with pytest.raises((ValueError, FileNotFoundError), match="digest mismatch|expected one|verdict.json"):
        historical_board("2024-Q1", "t2m", 6, root=tmp_path)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_skill_cannot_be_ranked(value):
    settlement = _competition()
    first, *rest = settlement.payouts
    with pytest.raises(ValueError, match="non-finite"):
        settlement_board(replace(settlement, payouts=(replace(first, crpss=value), *rest)))
