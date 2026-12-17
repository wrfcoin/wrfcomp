"""Synthetic offline series. All witness times and forecasts here are invented."""

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from wrfcomp import competition as game

DEMO = Path(__file__).resolve().parents[1] / "examples" / "accuracy"
PIN = "cabd6fa47be9b87f2e603c4b1f2659d7bab35f735aecf330ceb21f8d6441fd80"


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def archive(tmp_path):
    return shutil.copytree(DEMO, tmp_path / "series")


def run(*args):
    from wrfcomp import series

    series.main(list(map(str, args)))


def build(root, manifest=None):
    path = root / "manifest.json"
    if manifest is not None:
        write(path, manifest)
    run("report", path, "--manifest-sha256", sha(path))


def reject(root, capsys, manifest=None):
    with pytest.raises(SystemExit) as error:
        build(root, manifest)
    assert error.value.code == 2
    assert capsys.readouterr().out == ""


def test_golden_interchange_and_coverage(capsys):
    run("report", DEMO / "manifest.json", "--manifest-sha256", PIN)
    output = capsys.readouterr().out
    assert output.encode() == (DEMO / "report-v1.json").read_bytes()
    data = json.loads(output)
    first, second = data["rounds"]
    assert [e["status"] for e in second["entries"]] == ["held", "held", "missed"]
    assert all(e["metrics"] is None for e in second["entries"])
    assert first["unallocated"] == {"best": 0, "individual": 1, "contribution": 0}
    shared, new = data["methods"]
    assert shared["metrics"]["matched_cases"] == 2  # two operators, same two airport cases
    assert shared["metrics"]["points"] == {"best": 10000, "individual": 7272, "contribution": 5000}
    assert new["metrics"] is None and new["held"] == 1
    assert data["people"][0]["metrics"]["bias_c"] == -2  # edited, excluded from method
    assert data["people"][1]["held"] == 1  # opted in under a different round alias


def test_weight_by_case_across_releases(archive, capsys):
    # Turn the held round into a one-airport round with a perfect baseline.
    manifest = read(archive / "manifest.json")
    pins = manifest["rounds"][1]
    folder = archive / "demo-2"
    sealed = folder / "sealed.json"
    record = game.Round.model_validate(read(sealed))
    del record.rules.baseline_tenths_c["KEYW"]
    pins["round_sha256"] = record.rules.digest
    for name, entry in record.entries.items():
        del entry.forecast_tenths_c["KEYW"]
        entry.round_sha256 = record.rules.digest
        path = folder / f"binding-{name}.json"
        sidecar = read(path)
        sidecar["receipt"] = game._receipt(record, name)
        write(path, sidecar)
        pins["bindings"][name]["sha256"] = game._digest(sidecar)
    pins["seal_sha256"] = sha(write(sealed, record.model_dump()))
    weather = read(archive / "demo-1" / "observations.json")
    weather.update(started_at="20240202T123000.000000Z", completed_at="20240202T123100.000000Z")
    weather["reports"] = [
        dict(icaoId="KDIJ", obsTime=int(record.rules.target.timestamp()), rawOb="KDIJ 021200Z CLR 15/01")
    ]
    truth = write(folder / "observations.json", weather)
    pins.update(reason=None, truth_sha256=sha(truth))
    write(folder / "result.json", game.score(sealed, truth, sha(sealed), sha(truth), record.rules.digest))
    build(archive, manifest)
    data = json.loads(capsys.readouterr().out)
    person = data["people"][1]["metrics"]
    assert person["matched_cases"] == 3
    assert person["mae_c"] == 2 and person["bias_c"] == pytest.approx(-2 / 3)
    assert person["baseline_mae_c"] == pytest.approx(10 / 3)
    assert person["skill"] == pytest.approx(0.4)
    old, new = data["methods"]
    assert old["scored"] == 2 and old["metrics"]["matched_cases"] == 3
    assert new["metrics"]["skill"] is None and new["metrics"]["bias_c"] == -4
    assert new["metrics"]["points"] == dict(best=0, individual=0, contribution=0)


def test_no_alias_inference_or_legacy_backfill(archive, capsys):
    manifest = read(archive / "manifest.json")
    pins = manifest["rounds"][0]["bindings"]
    del pins["north"]
    (archive / "demo-1/binding-north.json").unlink()
    path = archive / "demo-1/binding-south.json"
    sidecar = read(path)
    sidecar["declaration"]["person"] = None
    write(path, sidecar)
    pins["south"]["sha256"] = game._digest(sidecar)
    build(archive, manifest)
    data = json.loads(capsys.readouterr().out)
    north, south, _ = data["rounds"][0]["entries"]
    assert north["metrics"] and north["method"] is north["manual_edit"] is north["person"] is None
    assert south["method"] and south["person"] is None
    assert [p["scored"] for p in data["people"]] == [1, 0, 0]
    assert data["methods"][0]["metrics"]["points"]["best"] == 5000


@pytest.mark.parametrize(
    "file",
    [
        "demo-1/sealed",
        "demo-2/sealed",
        "demo-1/observations",
        "demo-1/binding-west",
        "demo-2/binding-lake",
        "manifest",
    ],
)
def test_external_pins(archive, file, capsys):
    path = archive / f"{file}.json"
    if "binding" in file:
        sidecar = read(path)
        sidecar["declaration"]["manual_edit"] = not sidecar["declaration"]["manual_edit"]
        write(path, sidecar)
    else:
        path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(SystemExit) as error:
        run("report", archive / "manifest.json", "--manifest-sha256", PIN)
    assert error.value.code == 2 and not capsys.readouterr().out


@pytest.mark.parametrize("field", ["errors_tenths_c", "points", "truth_tenths_c", "missing"])
def test_replay_entire_result(archive, field, capsys):
    path = archive / "demo-1/result.json"
    result = read(path)
    if field == "missing":
        result[field].append("north")
    elif field == "truth_tenths_c":
        result[field]["KEYW"] += 1
    else:
        result["rows"][0][field].clear()
    write(path, result)
    reject(archive, capsys)


@pytest.mark.parametrize("change", ["receipt", "person", "edit", "version", "method", "conflict", "digest"])
def test_reject_inconsistent_even_if_repinned(archive, change, capsys):
    manifest = read(archive / "manifest.json")
    alias = "west" if change == "conflict" else "north"
    path = archive / f"demo-1/binding-{alias}.json"
    sidecar = read(path)
    declaration = sidecar["declaration"]
    match change:
        case "receipt":
            sidecar["receipt"]["received_utc"] = "20240201T050001.000000Z"
        case "person":
            declaration["person"] = "reed"
        case "edit":
            declaration["manual_edit"] = 0
        case "version":
            sidecar["schema"] = "wrfcomp-attribution-v2"
        case "method":
            declaration["method"]["release"] = "other"  # conflicting labels for one digest
        case "conflict":
            declaration["manual_edit"] = False  # conflicting raw outputs for one release
        case "digest":
            declaration["method"]["sha256"] = "x" * 64
    write(path, sidecar)
    manifest["rounds"][0]["bindings"][alias]["sha256"] = game._digest(sidecar)
    reject(archive, capsys, manifest)


@pytest.mark.parametrize(
    "change",
    [
        "late",
        "early",
        "duplicate",
        "wrong-id",
        "rules",
        "extra",
        "missing",
        "held-result",
        "unheld",
        "duplicate-key",
    ],
)
def test_manifest_consistency(archive, change, capsys):
    manifest = read(archive / "manifest.json")
    first, held = manifest["rounds"]
    match change:
        case "late" | "early":
            time = "060000" if change == "late" else "045959"
            first["bindings"]["north"]["witnessed_utc"] = f"20240201T{time}.000000Z"
        case "duplicate":
            manifest["rounds"].append(first)
        case "wrong-id":
            held["round_id"] = "other"
            (archive / "demo-2").rename(archive / "other")
        case "rules":
            held["round_sha256"] = first["round_sha256"]
        case "extra":
            held["bindings"]["vale"] = held["bindings"]["hill"]
        case "missing":
            del first["bindings"]["north"]
        case "held-result":
            write(archive / "demo-2/result.json", {})
        case "unheld":
            held["reason"] = None
        case "duplicate-key":
            path = archive / "manifest.json"
            path.write_bytes(b'{"source":"pilot",' + path.read_bytes()[1:])
            manifest = None
    reject(archive, capsys, manifest)


def test_attributed_intake_and_independent_checks(tmp_path, monkeypatch, capsys):
    record = read(DEMO / "demo-1/sealed.json")
    expected = read(DEMO / "demo-1/binding-north.json")
    rules = write(tmp_path / "rules", record["rules"])
    db = tmp_path / "db"
    now = record["opened"]
    monkeypatch.setattr(game, "_now", lambda: game._time(now))
    game.open_round(db, rules)
    entry = write(tmp_path / "entry", record["entries"]["north"])
    declaration = write(tmp_path / "method", expected["declaration"])
    now = record["arrivals"]["north"]
    submit = ("submit", db, "north", entry, declaration)
    run(*submit)
    actual = json.loads(capsys.readouterr().out)
    assert actual == expected
    binding = write(tmp_path / "binding", actual)
    receipt = write(tmp_path / "receipt", game.submit(db, "north", entry))
    confirm = ("confirm", rules, entry, receipt, declaration, binding)
    run(*confirm)
    digest = json.loads(capsys.readouterr().out)["sha256"]
    now = "20240201T051000.000000Z"
    run("witness", rules, binding)
    assert json.loads(capsys.readouterr().out) == {"sha256": digest, "witnessed_utc": now}
    write(declaration, expected["declaration"] | {"manual_edit": True})
    for command in [confirm, submit]:
        with pytest.raises(SystemExit):
            run(*command)
    write(declaration, expected["declaration"])
    legacy = write(tmp_path / "legacy", record["entries"]["south"])
    game.submit(db, "south", legacy)
    with pytest.raises(SystemExit):
        run("submit", db, "south", legacy, declaration)
    now = "20240201T060000.000000Z"
    with pytest.raises(SystemExit):
        run("witness", rules, binding)
    sealed = tmp_path / "sealed"
    pin = game.seal(db, sealed)
    assert game.check_entry(sealed, entry, receipt, pin)["inclusion"] == "VERIFIED"
    run(*submit)
    assert json.loads(capsys.readouterr().out) == expected


def test_desktop_export_and_cutoff(capsys, tmp_path):
    build(DEMO)
    first = json.loads(capsys.readouterr().out)["rounds"][0]
    assert first["deadline_utc"] == "2024-02-01T06:00:00Z"
    pins = read(DEMO / "witness.json")
    assert pins == {key: first[f"{key}_sha256"] for key in ("round", "seal", "truth")}
    wrapper = read(DEMO / "round-report.json")
    assert set(wrapper) == {"sealed", "observations", "result"}
    for key, value in wrapper.items():
        assert value.encode() == (DEMO / "demo-1" / f"{key}.json").read_bytes()
        (tmp_path / key).write_bytes(value.encode())
    game.main(
        [
            "verify",
            str(tmp_path / "sealed"),
            str(tmp_path / "observations"),
            str(tmp_path / "result"),
            "--round-sha256",
            pins["round"],
            "--seal-sha256",
            pins["seal"],
            "--truth-sha256",
            pins["truth"],
        ]
    )
    assert json.loads(capsys.readouterr().out)["replay"] == "VERIFIED"


def test_duplicate_target_even_under_new_id(archive, capsys):
    manifest = read(archive / "manifest.json")
    held = manifest["rounds"][1]
    path = archive / "demo-2/sealed.json"
    record = game.Round.model_validate(read(path))
    record.rules.target_utc = "2024-02-01T12:00:00Z"
    record.opened = "20240201T040000.000000Z"
    record.sealed = "20240201T060000.000000Z"
    for alias, entry in record.entries.items():
        entry.round_sha256 = record.rules.digest
        record.arrivals[alias] = "20240201T050000.000000Z"
        (archive / "demo-2" / f"binding-{alias}.json").unlink()
    held.update(
        bindings={}, round_sha256=record.rules.digest, seal_sha256=sha(write(path, record.model_dump()))
    )
    build(archive, manifest | {"rounds": [held]})
    assert json.loads(capsys.readouterr().out)["rounds"][0]["status"] == "held"
    reject(archive, capsys, manifest)
