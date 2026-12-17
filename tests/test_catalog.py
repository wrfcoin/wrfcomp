"""Offline discovery snapshots with invented rules and pilot evidence."""

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

from wrfcomp import competition as pilot

DEMO = Path(__file__).resolve().parents[1] / "examples" / "catalog"
PIN = "c36e24e1b973a43a6518fad813a4f1ae958dbf0026d41897b65a15dfe6b8546e"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.write_bytes(json.dumps(obj).encode())


@pytest.fixture
def root(tmp_path):
    return shutil.copytree(DEMO, tmp_path / "private-fixture")


def export(root, index=None, *, pin=None):
    from wrfcomp import catalog

    path = root / "index.json"
    if index is not None:
        write(path, index)
    catalog.main([str(path), "--index-sha256", pin or sha(path.read_bytes())])


def reject(root, capsys, index=None, *, pin=None):
    with pytest.raises(SystemExit) as exc:
        export(root, index, pin=pin)
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert str(root) not in output.err and "private-canary" not in output.err


def test_golden_public_projection_and_deterministic_order(root, capsys):
    export(DEMO, pin=PIN)
    expected = (DEMO / "catalog-v1.json").read_bytes()
    assert capsys.readouterr().out.encode() == expected
    index = read(root / "index.json")
    index["rounds"].reverse()
    export(root, index)
    assert capsys.readouterr().out.encode() == expected
    closed, held, accepting = json.loads(expected)["rounds"]
    assert [r["status"] for r in (closed, held, accepting)] == ["closed", "held", "accepting"]
    assert accepting["deadline_utc"] == "2024-02-03T06:00:00Z"
    assert all(r["access"] == "invitation-only" for r in (closed, held, accepting))
    assert held["report"] is accepting["report"] is None
    assert held["publication"] == accepting["publication"] == "withheld"
    raw = (DEMO / "demo-1/round-report.json").read_bytes()
    assert raw == (DEMO.parent / "accuracy/round-report.json").read_bytes()
    assert closed["report"]["sha256"] == sha(raw) and closed["report"]["bytes"] == len(raw)
    assert closed["publication"] == "available"


def test_allowlist_without_reading_unreleased_material(root, capsys, monkeypatch):
    index = read(root / "index.json")
    index["rounds"][0]["report"] = None  # file on disk alone grants no release
    path = root / "demo-3/rules.json"
    rules = read(path)
    rules.update(participants=["private-canary", "private-two"], observer="private-observer")
    write(path, rules)
    index["rounds"][2]["round_sha256"] = pilot.Rules.model_validate(rules).digest
    original = Path.read_bytes

    def guarded_read(path):
        assert path.name in {"index.json", "rules.json"}
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guarded_read)
    export(root, index)
    output = capsys.readouterr().out
    assert "private" not in output and str(root) not in output
    data = json.loads(output)
    assert set(data) == {"schema", "source", "as_of_utc", "rounds"}
    for row in data["rounds"]:
        assert set(row) == {
            "round_id",
            "round_sha256",
            "status",
            "access",
            "airport_count",
            "target_utc",
            "deadline_utc",
            "publication",
            "report",
        }
        assert row["report"] is None and row["publication"] == "withheld"


def test_cutoff_is_exclusive_and_clock_cannot_be_advanced(root, capsys, monkeypatch):
    index = read(root / "index.json")
    now = datetime(2024, 2, 3, 5, 59, 59, tzinfo=UTC)
    monkeypatch.setattr(pilot, "_now", lambda: now)
    index["as_of_utc"] = "2024-02-03T05:59:59Z"
    export(root, index)
    assert json.loads(capsys.readouterr().out)["rounds"][2]["status"] == "accepting"
    index["as_of_utc"] = "2024-02-03T06:00:00Z"
    index["rounds"][2]["status"] = "closed"
    reject(root, capsys, index)
    now = datetime(2024, 2, 3, 6, tzinfo=UTC)
    export(root, index)
    assert json.loads(capsys.readouterr().out)["rounds"][2]["publication"] == "withheld"
    index["rounds"][2]["status"] = "accepting"
    reject(root, capsys, index)


@pytest.mark.parametrize(
    "case",
    [
        "changed-index",
        "wrong-rules",
        "duplicate-id",
        "duplicate-key",
        "unknown",
        "public",
        "bad-time",
        "invalid-airport",
        "wrong-id",
        "extra",
        "path",
        "leaking-id",
    ],
)
def test_bad_index_or_rules_never_print_partial_catalog(root, capsys, case):
    index = read(root / "index.json")
    last = index["rounds"][-1]
    path = root / "demo-3/rules.json"
    rules = read(path)
    match case:
        case "changed-index":
            index["source"] = "pilot"
            return reject(root, capsys, index, pin=PIN)
        case "wrong-rules":
            last["round_sha256"] = "0" * 64
        case "duplicate-id":
            index["rounds"].append(last)
        case "duplicate-key":
            path.write_bytes(b'{"observer":"private-canary",' + path.read_bytes()[1:])
        case "unknown":
            index["schema"] = "wrfcomp-catalog-index-v2"
        case "public":
            last["status"] = "public"
        case "bad-time":
            index["as_of_utc"] = "2024-02-03T5:00:00Z"
        case "extra":
            last["token"] = "private-canary"
        case "path":
            last["round_id"] = "../private-canary"
        case "invalid-airport" | "wrong-id" | "leaking-id":
            if case == "invalid-airport":
                rules["baseline_tenths_c"] = {"UNKNOWN": 10}
            elif case == "wrong-id":
                rules["round_id"] = "other"
            else:
                rules["participants"][0] = last["round_id"]
            last["round_sha256"] = pilot.Rules.model_validate(rules).digest
            write(path, rules)
    reject(root, capsys, index)


@pytest.mark.parametrize("case", ["accepting", "held", "early-closed", "before-observation", "future-seal"])
def test_publication_gate_precedes_download(root, capsys, case, monkeypatch):
    index = read(root / "index.json")
    row = index["rounds"][0]
    if case == "held":
        row["status"] = "held"
    else:
        index["as_of_utc"] = {
            "accepting": "2024-02-01T05:00:00Z",
            "early-closed": "2024-02-01T05:00:00Z",
            "before-observation": "2024-02-01T12:30:59Z",
            "future-seal": "2024-02-01T06:00:00Z",
        }[case]
        if case == "accepting":
            row["status"] = "accepting"
    index["rounds"] = [row]
    original = Path.read_bytes

    def guard(path):
        if case in {"accepting", "held", "early-closed"}:
            assert path.name != "round-report.json"
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", guard)
    reject(root, capsys, index)


@pytest.mark.parametrize(
    "case",
    [
        "sha256",
        "bytes",
        "seal_sha256",
        "truth_sha256",
        "missing",
        "absent-pin",
        "wrapper",
        "result",
        "duplicate",
        "seal",
        "truth",
    ],
)
def test_report_must_match_pins_and_replay(root, capsys, case):
    index = read(root / "index.json")
    report = index["rounds"][0]["report"]
    path = root / "demo-1/round-report.json"
    wrapper = read(path)
    match case:
        case "sha256" | "seal_sha256" | "truth_sha256":
            report[case] = "0" * 64
        case "bytes":
            report["bytes"] += 1
        case "absent-pin":
            del report["truth_sha256"]
        case "missing":
            path.unlink()
        case _:
            if case == "wrapper":
                wrapper["url"] = "private-canary"
            elif case == "result":
                result = json.loads(wrapper["result"])
                result["rows"][0]["points"]["best"] += 1
                wrapper["result"] = json.dumps(result)
            elif case == "duplicate":
                wrapper["result"] = '{"units":"private-canary",' + wrapper["result"][1:]
            elif case == "seal":
                wrapper["sealed"] += " "
            else:
                wrapper["observations"] += " "
            write(path, wrapper)
            report.update(sha256=sha(path.read_bytes()), bytes=len(path.read_bytes()))
    reject(root, capsys, index)
