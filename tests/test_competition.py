"""Prospective rounds with a controlled recorder clock and synthetic METAR reports."""

import hashlib
import json
from datetime import UTC, datetime, timedelta

import pytest

from wrfcomp import competition as game
from wrfcomp.live import metar

TARGET = datetime(2024, 2, 1, 12, tzinfo=UTC)
CUTOFF = TARGET - timedelta(hours=6)
HOUR = timedelta(hours=1)
US = timedelta(microseconds=1)


def write(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def report(site, temp, seconds=0):
    t = TARGET + timedelta(seconds=seconds)
    return {"icaoId": site, "obsTime": int(t.timestamp()), "rawOb": f"{site} {t:%d%H%M}Z CLR {temp:02d}/01"}


def weather(tmp_path, reports=None):
    return write(
        tmp_path / "truth.json",
        {
            "source": metar.API,
            "hours": 2,
            "started_at": "20240201T123000.000000Z",
            "completed_at": "20240201T123100.000000Z",
            "reports": reports if reports is not None else [report("KDIJ", 10), report("KEYW", 20)],
        },
    )


@pytest.fixture
def clock(monkeypatch):
    times = [CUTOFF - HOUR]
    monkeypatch.setattr(game, "_now", lambda: times[0])
    return times


@pytest.fixture
def contest(tmp_path, clock):
    rules = write(
        tmp_path / "rules.json",
        {
            "observer": "witness",
            "collection_minute": 30,
            "round_id": "trial-1",
            "target_utc": "2024-02-01T12:00:00Z",
            "participants": ["alice", "bob", "cam", "absent"],
            "baseline_tenths_c": {"KDIJ": 150, "KEYW": 250},
        },
    )
    db = tmp_path / "recorder.sqlite"
    game.open_round(db, rules)

    def submit(name, x, y):
        values = write(tmp_path / "values.json", {"KEYW": y, "KDIJ": x})
        entry = write(tmp_path / "entry.json", game.prepare(rules, name, values))
        return game.submit(db, name, entry)

    return db, rules, submit


def test_cutoffs_and_first_submission(contest, clock, tmp_path):
    db, rules, submit = contest
    with pytest.raises(ValueError):
        game.open_round(db, rules)
    with pytest.raises(ValueError):
        game.seal(db, tmp_path / "early.json")
    clock[0] = CUTOFF - US
    first = submit("alice", 100, 200)
    assert first == submit("alice", 100, 200)
    with pytest.raises(ValueError, match="already"):
        submit("alice", 101, 200)
    clock[0] = CUTOFF
    with pytest.raises(ValueError, match="deadline"):
        submit("bob", 100, 200)
    clock[0] = TARGET - timedelta(minutes=15)
    with pytest.raises(ValueError):
        game.seal(db, tmp_path / "late.json")


@pytest.mark.parametrize(
    "field,value",
    [
        ("participant", "bob"),
        ("round_sha256", "f" * 64),
        ("time", "2024-01-01"),
        ("forecast_tenths_c", {"KEYW": 100}),
        ("forecast_tenths_c", {"KEYW": 100, "KDIJ": True}),
        ("forecast_tenths_c", {"KEYW": 100, "KDIJ": 700}),
    ],
)
def test_rejected_entries_do_not_reserve_a_slot(contest, tmp_path, field, value):
    db, rules, submit = contest
    values = write(tmp_path / "values.json", {"KEYW": 200, "KDIJ": 100})
    entry = game.prepare(rules, "alice", values)
    entry[field] = value
    with pytest.raises(ValueError):
        game.submit(db, "alice", write(tmp_path / "bad.json", entry))
    assert submit("alice", 100, 200)["participant"] == "alice"


@pytest.fixture
def sealed(contest, clock, tmp_path):
    db, rules, submit = contest
    for name, x, y in [("alice", 110, 210), ("bob", 80, 180), ("cam", 120, 220)]:
        submit(name, x, y)
    clock[0] = CUTOFF
    path = tmp_path / "sealed.json"
    assert game.seal(db, path) == sha(path)
    clock[0] = TARGET + HOUR
    assert game.seal(db, tmp_path / "again.json") == sha(path)
    return path


def _pin(sealed):
    return game.Round.model_validate_json(sealed.read_bytes()).rules.digest


def score(sealed, truth):
    return game.score(sealed, truth, sha(sealed), sha(truth), _pin(sealed))


def test_early_scoring_and_missing_truth_are_refused(sealed, tmp_path, clock):
    truth = weather(tmp_path)
    clock[0] = TARGET
    with pytest.raises(ValueError):
        score(sealed, truth)
    clock[0] += HOUR
    for reports in ([], [report("KEYW", 20), report("KDIJ", 10, 901)]):
        with pytest.raises(ValueError, match="KDIJ"):
            score(sealed, weather(tmp_path, reports))


def test_three_ways_to_allocate_the_same_pool(sealed, tmp_path):
    board = score(sealed, weather(tmp_path))
    assert board["missing"] == ["absent"]
    a, b, c = board["rows"]
    assert [r["participant"] for r in board["rows"]] == ["alice", "bob", "cam"]
    assert [r["rank"] for r in board["rows"]] == [1, 2, 2]
    assert [r["mae_c"] for r in board["rows"]] == [1, 2, 2]
    assert a["skill"] == pytest.approx(0.8)
    assert a["points"] == {"best": 10000, "individual": 4000, "contribution": 0}
    assert b["points"] == {"best": 0, "individual": 3000, "contribution": 8750}
    assert c["points"]["contribution"] == 1250
    for rule, left in board["unallocated"].items():
        assert sum(r["points"][rule] for r in board["rows"]) + left == 10000


def test_observation_time_ties_corrections_and_provenance(sealed, tmp_path):
    reports = [
        report("KDIJ", 12, 900),
        report("KDIJ", 11, -900),
        report("KDIJ", 10, -900),
        report("KEYW", 20),
    ]
    reports[2]["rawOb"] = "METAR COR " + reports[2]["rawOb"]
    truth = weather(tmp_path, reports)
    result = score(sealed, truth)
    assert result["truth_tenths_c"] == {"KDIJ": 100, "KEYW": 200}
    with pytest.raises(ValueError):
        game.score(sealed, truth, "0" * 64, sha(truth), _pin(sealed))
    with pytest.raises(ValueError):
        game.score(sealed, truth, sha(sealed), "0" * 64, _pin(sealed))
    reports[-1]["rawOb"] = reports[0]["rawOb"]
    with pytest.raises(ValueError):
        score(sealed, weather(tmp_path, reports))


def test_cli_replay_and_changed_result(sealed, tmp_path, capsys):
    truth = weather(tmp_path)
    args = [
        str(sealed),
        str(truth),
        "--seal-sha256",
        sha(sealed),
        "--truth-sha256",
        sha(truth),
        "--round-sha256",
        _pin(sealed),
    ]
    game.main(["score", *args])
    published = json.loads(capsys.readouterr().out)
    path = write(tmp_path / "published.json", published)
    game.main(["verify", *args, str(path)])
    assert "VERIFIED" in capsys.readouterr().out
    published["rows"][0]["points"]["best"] = 1
    write(path, published)
    with pytest.raises(SystemExit) as e:
        game.main(["verify", *args, str(path)])
    assert e.value.code != 0


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("rawOb", "KDIJ 011201Z CLR 10/01", "report time does not match"),
        ("rawOb", "KEYW 011200Z CLR 10/01", "airport does not match"),
        ("obsTime", TARGET.timestamp(), "invalid observation"),
    ],
)
def test_report_checks_are_independent(sealed, tmp_path, field, value, error):
    candidate = report("KDIJ", 10)
    candidate[field] = value
    with pytest.raises(ValueError, match=error):
        score(sealed, weather(tmp_path, [candidate, report("KEYW", 20)]))


def test_receipt_one_microsecond_before_opening_is_refused(sealed, tmp_path):
    data = json.loads(sealed.read_bytes())
    assert data["opened"] == "20240201T050000.000000Z"
    data["arrivals"]["alice"] = "20240201T045959.999999Z"
    with pytest.raises(ValueError, match="invalid submission time"):
        score(write(tmp_path / "early.json", data), weather(tmp_path))


def test_sealed_receipts_revalidate_even_with_replacement_file_hashes(sealed, tmp_path):
    truth = weather(tmp_path)
    for key, change in (
        ("late receipt", lambda d: d["arrivals"].update(alice="20240201T060000.000000Z")),
        ("late seal", lambda d: d.update(sealed="20240201T114500.000000Z")),
        ("missing receipt", lambda d: d["arrivals"].pop("cam")),
        ("altered rules", lambda d: d["rules"]["baseline_tenths_c"].update(KEYW=220)),
        ("wrong version", lambda d: d.update(version="other")),
        ("wrong name", lambda d: d["entries"]["alice"].update(participant="bob")),
    ):
        data = json.loads(sealed.read_bytes())
        change(data)
        with pytest.raises(ValueError):
            score(write(tmp_path / f"{key}.json", data), truth)


def test_perfect_reference_and_no_qualifiers_keep_all_points(contest, tmp_path, clock):
    db, _, submit = contest
    submit("alice", 150, 250)
    submit("bob", 140, 260)
    clock[0] = CUTOFF
    path = tmp_path / "frozen"
    game.seal(db, path)
    clock[0] = TARGET + HOUR
    result = score(path, weather(tmp_path, [report("KDIJ", 15), report("KEYW", 25)]))
    assert result["baseline_mae_c"] == 0
    assert result["ensemble_mae_c"] is None
    assert all(r["skill"] is None and not r["beats_baseline"] for r in result["rows"])
    assert all(n == 10000 for n in result["unallocated"].values())


def test_ties_leave_rounding_dust_unallocated(contest, tmp_path, clock):
    db, _, submit = contest
    for player, x, y in (("cam", 98, 200), ("alice", 101, 201), ("bob", 100, 198)):
        submit(player, x, y)
    clock[0] = CUTOFF
    path = tmp_path / "frozen"
    game.seal(db, path)
    clock[0] = TARGET + HOUR
    result = score(path, weather(tmp_path))
    assert [r["participant"] for r in result["rows"]] == ["alice", "bob", "cam"]
    for row in result["rows"]:
        assert row["rank"] == 1 and row["points"]["best"] == 3333
    assert result["unallocated"]["best"] == result["unallocated"]["individual"] == 1


def test_no_quorum_or_duplicate_json_fields(contest, clock, tmp_path):
    db, rules, submit = contest
    bad = tmp_path / "bad.json"
    bad.write_text('{"KDIJ":100,"KEYW":100,"KEYW":110}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        game.prepare(rules, "alice", bad)
    submit("alice", 100, 200)
    clock[0] = CUTOFF
    with pytest.raises(ValueError, match="two"):
        game.seal(db, tmp_path / "too-few")
    assert not (tmp_path / "too-few").exists()


def test_untrusted_label_or_window(sealed, tmp_path):
    truth = weather(tmp_path)
    for key, value in [
        ("source", "other"),
        ("started_at", "20240201T121500.000000Z"),
        ("completed_at", "20240201T122900.000000Z"),
        ("completed_at", "20240201T150000.000000Z"),
    ]:
        data = json.loads(truth.read_bytes())
        data[key] = value
        with pytest.raises(ValueError):
            score(sealed, write(tmp_path / "bad", data))


def test_all_cli_steps_with_separate_submission_files(tmp_path, clock, capsys):
    def call(*args):
        game.main([str(arg) for arg in args])
        return json.loads(capsys.readouterr().out)

    rules = write(
        tmp_path / "rules.json",
        {
            "observer": "witness",
            "collection_minute": 30,
            "round_id": "two-players",
            "participants": ["a", "b"],
            "target_utc": "2024-02-01T12:00:00Z",
            "baseline_tenths_c": {"KEYW": 230},
        },
    )
    db = tmp_path / "round.sqlite"
    description = call("open", db, rules)
    for player, forecast in [("a", 200), ("b", 260)]:
        entry = call("prepare", rules, player, write(tmp_path / player, {"KEYW": forecast}))
        assert entry["round_sha256"] == description["round_sha256"]
        receipt = call("submit", db, player, write(tmp_path / f"{player}.json", entry))
        assert receipt["entry_sha256"] == game._digest(entry)
        assert "forecast_tenths_c" not in receipt
    clock[0] = CUTOFF
    bundle = tmp_path / "sealed.json"
    pin = call("seal", db, bundle)
    clock[0] = TARGET + HOUR
    truth = weather(tmp_path)
    args = [
        bundle,
        truth,
        "--seal-sha256",
        pin["seal_sha256"],
        "--truth-sha256",
        sha(truth),
        "--round-sha256",
        description["round_sha256"],
    ]
    result = call("score", *args)
    assert set(result["rows"][0]["points"].values()) == {10000}
    assert set(result["rows"][1]["points"].values()) == {0}
    assert call("verify", *args, write(tmp_path / "board.json", result))["replay"] == "VERIFIED"


def test_a_participant_can_check_inclusion_before_observations(contest, clock, tmp_path, capsys):
    db, _, submit = contest
    receipt = submit("alice", 100, 200)
    original = tmp_path / "entry.json"
    mine = write(tmp_path / "mine.json", json.loads(original.read_bytes()))
    submit("bob", 101, 201)
    clock[0] = CUTOFF
    bundle = tmp_path / "bundle.json"
    pin = game.seal(db, bundle)
    proof = write(tmp_path / "receipt.json", receipt)
    game.main(["check-entry", str(bundle), str(mine), str(proof), "--seal-sha256", pin])
    assert json.loads(capsys.readouterr().out)["inclusion"] == "VERIFIED"
    with pytest.raises(ValueError):
        game.check_entry(bundle, original, proof, pin)
    receipt["received_utc"] = "20240201T055959.999999Z"
    with pytest.raises(ValueError):
        game.check_entry(bundle, mine, write(proof, receipt), pin)


def test_no_partial_board_when_observations_are_missing(sealed, tmp_path, capsys):
    truth = weather(tmp_path, [report("KDIJ", 10)])
    with pytest.raises(SystemExit) as stopped:
        game.main(
            [
                "score",
                str(sealed),
                str(truth),
                "--seal-sha256",
                sha(sealed),
                "--truth-sha256",
                sha(truth),
                "--round-sha256",
                _pin(sealed),
            ]
        )
    assert stopped.value.code == 2
    assert capsys.readouterr().out == ""


def test_seal_recovery_does_not_overwrite_or_change_receipts(contest, clock, tmp_path):
    db, _, submit = contest
    receipt = submit("alice", 100, 200)
    submit("bob", 90, 190)
    clock[0] = CUTOFF
    occupied = write(tmp_path / "taken", {})
    with pytest.raises(FileExistsError):
        game.seal(db, occupied)
    assert occupied.read_text() == "{}"
    clock[0] = TARGET + HOUR
    reopened = tmp_path / "recovered"
    game.seal(db, reopened)
    assert json.loads(reopened.read_bytes())["arrivals"]["alice"] == receipt["received_utc"]
    with pytest.raises(ValueError):
        submit("cam", 100, 200)


def test_verified_table_is_only_shown_after_a_match(sealed, tmp_path, capsys):
    truth = weather(tmp_path)
    board = score(sealed, truth)
    result = write(tmp_path / "board.json", board)
    args = [
        "verify",
        str(sealed),
        str(truth),
        str(result),
        "--seal-sha256",
        sha(sealed),
        "--truth-sha256",
        sha(truth),
        "--round-sha256",
        _pin(sealed),
        "--table",
    ]
    game.main(args)
    output = capsys.readouterr().out
    assert "VERIFIED" in output and "paper points" in output and "trial-1" in output
    assert "Missing: absent" in output
    assert "1 alice 1.00 80.00% 10000 4000 0" in " ".join(output.split())
    assert "2 bob 2.00 60.00% 0 3000 8750" in " ".join(output.split())
    board["rows"][0]["mae_c"] = 9
    write(result, board)
    with pytest.raises(SystemExit):
        game.main(args)
    assert capsys.readouterr().out == ""


def test_parallel_recorder_requests_keep_every_accepted_entry(contest, clock, tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    db, rules, _ = contest
    entries = []
    for i, name in enumerate(("alice", "bob", "alice", "cam")):
        values = write(tmp_path / f"forecast-{i}", {"KDIJ": 100 + i, "KEYW": 200})
        entry = write(tmp_path / f"entry-{i}", game.prepare(rules, name, values))
        entries.append((name, entry))

    def record(args):
        try:
            return game.submit(db, *args)
        except ValueError as exc:
            assert "already submitted" in str(exc)
            return None

    with ThreadPoolExecutor(4) as executor:
        receipts = list(executor.map(record, entries))
    assert receipts.count(None) == 1
    clock[0] = CUTOFF
    path = tmp_path / "round.json"
    digest = game.seal(db, path)
    for (_, entry), receipt in zip(entries, receipts, strict=True):
        if receipt is not None:
            assert (
                game.check_entry(path, entry, write(tmp_path / "proof", receipt), digest)["inclusion"]
                == "VERIFIED"
            )


def test_baseline_can_be_beaten_without_improving_the_group(contest, clock, tmp_path):
    db, _, submit = contest
    submit("alice", 90, 190)
    submit("bob", 110, 210)
    submit("cam", 140, 240)
    clock[0] = CUTOFF
    path = tmp_path / "round.json"
    game.seal(db, path)
    clock[0] = TARGET + HOUR
    result = score(path, weather(tmp_path))
    cam = result["rows"][2]
    assert cam["participant"] == "cam" and cam["mae_c"] == 4
    assert cam["skill"] == pytest.approx(0.2)
    assert cam["contribution_c"] == pytest.approx(-4 / 3)
    assert cam["points"]["contribution"] == 0
    assert cam["points"]["individual"] > 0


def test_rule_validation_and_late_open(tmp_path, clock):
    rules = {
        "observer": "witness",
        "collection_minute": 30,
        "round_id": "test",
        "participants": ["a", "b"],
        "target_utc": "2024-02-01T12:00:00Z",
        "baseline_tenths_c": {"KDIJ": 10},
    }
    db = tmp_path / "new.sqlite"
    for override in [
        {"participants": ["a", "a"]},
        {"participants": ["a"]},
        {"target_utc": "2024-02-01T12:10:00Z"},
        {"baseline_tenths_c": {"ZZZZ": 10}},
        {"baseline_tenths_c": {"KDIJ": 0.0}},
        {"pool": 12},
    ]:
        with pytest.raises(ValueError):
            game.open_round(db, write(tmp_path / "rules", rules | override))
        assert not db.exists()
    clock[0] = CUTOFF
    with pytest.raises(ValueError):
        game.open_round(db, write(tmp_path / "rules", rules))
    assert not db.exists()


def test_short_lookback_can_omit_nearest_observation(sealed, tmp_path, clock):
    """A one-hour fetch at +65 minutes omits the -7 minute report."""
    clock[0] = TARGET + 2 * HOUR
    rules = game.Round.model_validate_json(sealed.read_bytes()).rules
    rules = rules.model_copy(update={"collection_minute": 65})
    reports = [report("KDIJ", 10, -420), report("KDIJ", 6, 720), report("KEYW", 20)]
    data = json.loads(weather(tmp_path, reports).read_bytes())
    data.update(started_at="20240201T130500.000000Z", completed_at="20240201T130600.000000Z")
    assert game._truth(rules, data)[0]["KDIJ"] == 100
    data.update(hours=1, reports=reports[1:])
    with pytest.raises(ValueError, match="lookback"):
        game._truth(rules, data)


@pytest.mark.parametrize("hours", [None, 0, -1, False, "2", 49])
def test_invalid_archive_hours_are_refused(sealed, tmp_path, hours):
    data = json.loads(weather(tmp_path).read_bytes())
    if hours is None:
        del data["hours"]
    else:
        data["hours"] = hours
    with pytest.raises(ValueError, match="lookback"):
        score(sealed, write(tmp_path / "short", data))


def test_same_time_corrections_are_order_independent(sealed, tmp_path):
    original = report("KDIJ", 9)
    corrected = report("KDIJ", 10)
    corrected["rawOb"] = "METAR COR " + corrected["rawOb"]
    for pair in ([corrected, original], [original, corrected]):
        archive = weather(tmp_path, [*pair, report("KEYW", 20)])
        assert score(sealed, archive)["truth_tenths_c"]["KDIJ"] == 100
    with pytest.raises(ValueError, match="conflicting"):
        score(sealed, weather(tmp_path, [original, report("KDIJ", 11), report("KEYW", 20)]))


def test_predeclared_collection_time_is_enforced(sealed, tmp_path):
    data = json.loads(weather(tmp_path).read_bytes())
    data.update(started_at="20240201T124000.000000Z", completed_at="20240201T124100.000000Z")
    with pytest.raises(ValueError):
        score(sealed, write(tmp_path / "later", data))


def test_collection_is_fixed_at_registration_and_cannot_outlast_the_window(sealed, tmp_path, clock):
    truth = weather(tmp_path)
    with pytest.raises(ValueError, match="witnessed rules"):
        game.score(sealed, truth, sha(sealed), sha(truth), "0" * 64)
    clock[0] = TARGET + 3 * HOUR
    data = json.loads(truth.read_bytes())
    data.update(hours=3, completed_at="20240201T140000.000001Z")
    with pytest.raises(ValueError, match="outside verification"):
        score(sealed, write(truth, data))
    # A fetch began in time, but its last batch may no longer reach T-15.
    data.update(hours=1, completed_at="20240201T124500.000001Z")
    with pytest.raises(ValueError, match="lookback"):
        score(sealed, write(truth, data))
    data.update(completed_at="20240201T124500.000000Z")
    assert score(sealed, write(truth, data))["collection_minute"] == 30


def test_a_correction_can_withdraw_an_observation(sealed, tmp_path):
    correction = report("KDIJ", 10)
    correction["rawOb"] = "KDIJ 011200Z COR CLR"
    reports = [
        {},
        {"icaoId": "KEYW", "rawOb": None},
        correction,
        report("KDIJ", 12),
        report("KDIJ", 11, -60),
        report("KEYW", 20),
    ]
    result = score(sealed, weather(tmp_path, reports))
    assert result["truth_tenths_c"]["KDIJ"] == 110
    assert result["offset_seconds"]["KDIJ"] == -60


def test_uninvited_and_non_integer_forecasts_never_enter(contest, tmp_path):
    db, rules, submit = contest
    with pytest.raises(ValueError, match="participant"):
        submit("outsider", 100, 200)
    with pytest.raises(ValueError):
        submit("alice", float("nan"), 200)
    data = json.loads(rules.read_bytes())
    for changed in [{"observer": "alice"}, {"collection_minute": 15}, {"collection_minute": 120}]:
        with pytest.raises(ValueError):
            game.open_round(tmp_path / "other.db", write(tmp_path / "bad", data | changed))


def test_future_seal_is_refused(sealed, tmp_path, clock):
    clock[0] = CUTOFF - US
    with pytest.raises(ValueError, match="future"):
        score(sealed, weather(tmp_path))


def test_no_marginal_gain_means_no_contribution_awards(contest, clock, tmp_path):
    db, _, submit = contest
    submit("alice", 100, 200)
    submit("bob", 100, 200)
    clock[0] = CUTOFF
    path = tmp_path / "frozen"
    game.seal(db, path)
    clock[0] = TARGET + HOUR
    result = score(path, weather(tmp_path))
    assert result["unallocated"]["contribution"] == 10000
    assert all(row["points"]["best"] == 5000 for row in result["rows"])
