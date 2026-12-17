"""Point comparisons over a synthetic, pinned airport grid."""

import hashlib
import json
import math
import shutil
from pathlib import Path

import pytest

DEMO = Path(__file__).resolve().parents[1] / "examples/comparison"
PIN = "2dc3f68a563784ce3cdcfaaef048f662598da20d4810f72167af669c6e27d5c5"
FILES = ["truth", "reference", "first", "second"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_bytes(json.dumps(data).encode())


@pytest.fixture
def root(tmp_path):
    return shutil.copytree(DEMO, tmp_path / "point-inputs")


def run(root, pin=None):
    from wrfcomp import comparison

    path = root / "manifest.json"
    comparison.main([str(path), "--manifest-sha256", pin or digest(path)])


def reject(root, capsys, pin=None):
    with pytest.raises(SystemExit) as exc:
        run(root, pin)
    assert exc.value.code == 2
    output = capsys.readouterr()
    assert not output.out and str(root) not in output.err


def change(root, name, fn):
    path = root / f"{name}.json"
    data = read(path)
    fn(data)
    write(path, data)
    if name in FILES:
        index = root / "manifest.json"
        manifest = read(index)
        manifest["evidence"][FILES.index(name)]["sha256"] = digest(path)
        write(index, manifest)


def slices(root, capsys):
    run(root)
    rows = json.loads(capsys.readouterr().out)["slices"]
    return {(s["variable"], s["lead_hours"]): s for s in rows}


def test_golden_cli_and_like_for_like_errors(capsys):
    run(DEMO, PIN)
    raw = capsys.readouterr().out.encode()
    assert raw == (DEMO / "comparison-v1.json").read_bytes()
    data = json.loads(raw)
    assert data["source"] == "synthetic" and len(data["slices"]) == 14
    for name, item in zip(FILES, [data["truth"], data["reference"], *data["methods"]], strict=True):
        assert item["sha256"] == digest(DEMO / f"{name}.json")
    rows = {(r["variable"], r["lead_hours"]): r for r in data["slices"]}
    for row in rows.values():
        cases = row["cases"]
        assert len(cases) == row["total"] == 6
        assert row["matched"] == sum(c["status"] == "matched" for c in cases)
        assert [c["status"] for c in cases[-2:]] == ["late", "held"]
        for case in cases:
            if case["status"] != "matched":
                assert case["forecasts"] == [None, None] and case["observed"] is case["reference"] is None
        for score in row["scores"]:
            assert score["wins"] + score["ties"] + score["losses"] == row["matched"]
    temp = rows["t2m", 6]
    assert temp["reference_mae"] == 1.5
    assert temp["scores"][1] == dict(mae=1.25, bias=0.25, skill=0.166667, wins=2, ties=1, losses=1)
    assert rows["t2m", 12]["scores"] != temp["scores"]
    assert rows["td2m", 6]["matched"] == 3 and rows["td2m", 6]["cases"][2]["status"] == "missing"
    assert rows["msl", 6]["reference_mae"] == 0
    assert rows["msl", 6]["scores"][1]["skill"] is None
    assert rows["msl", 6]["scores"][1]["bias"] == -40
    assert rows["u10", 6]["scores"][0]["skill"] < 0
    assert rows["speed10", 6]["cases"][1]["observed"] == 0
    assert rows["direction10", 6]["cases"][1]["status"] == "calm"


def test_reordering_files_does_not_pair_by_position(root, capsys):
    change(root, "manifest", lambda m: m["grid"].reverse())
    for name in ["truth", "second"]:
        change(root, name, lambda e: e["rows"].reverse())
    run(root)
    assert json.loads(capsys.readouterr().out)["slices"] == read(DEMO / "comparison-v1.json")["slices"]


@pytest.mark.parametrize("name", [*FILES, "manifest"])
def test_exact_pin_even_for_whitespace(root, capsys, name):
    path = root / f"{name}.json"
    path.write_bytes(path.read_bytes() + b" ")
    reject(root, capsys, PIN)


@pytest.mark.parametrize(
    "case",
    [
        "release",
        "source",
        "method",
        "role",
        "station-pressure",
        "hpa",
        "magnitude",
        "level",
        "period",
        "unit",
        "duplicate",
        "dropped",
        "airport",
        "target",
        "lead",
        "issue",
        "early-input",
        "backdated",
        "extra",
        "nan",
        "boolean",
        "bad-utc",
        "missing-field",
        "dewpoint",
    ],
)
def test_bad_forecast_even_with_new_file_pin(root, capsys, case):
    def mutate(data):
        row = data["rows"][0]
        fields = data["fields"]
        match case:
            case "release":
                data["release_sha256"] = "0" * 64
            case "source":
                data["source_id"] = "other"
            case "method":
                data["id"] = "other"
            case "role":
                data["role"] = "reference"
            case "station-pressure":
                fields["msl"]["level"] = "station"
            case "hpa":
                fields["msl"]["unit"] = "hPa"
            case "magnitude":
                row["values"]["msl"] = 1012
            case "level":
                fields["u10"]["level"] = "2m-agl"
            case "period":
                fields["v10"]["period"] = "hourly-mean"
            case "unit":
                fields["td2m"]["unit"] = "C"
            case "duplicate":
                data["rows"].append(row)
            case "dropped":
                data["rows"].pop()
            case "airport":
                row["airport"] = "KNXP"
            case "target":
                row["target_utc"] = "2024-02-01T19:00:00Z"
            case "lead":
                row["lead_hours"] = 5
            case "issue":
                row["issued_utc"] = "2024-02-01T11:00:00Z"
            case "early-input":
                row["inputs_available_utc"] = "2024-02-01T11:59:59Z"
            case "backdated":
                row["inputs_available_utc"] = "2024-02-01T14:00:00Z"
            case "extra":
                row["values"]["station_pressure"] = 97000
            case "nan":
                row["values"]["u10"] = float("nan")
            case "boolean":
                row["values"]["v10"] = False
            case "bad-utc":
                row["issued_utc"] = "2024-2-1T12:00:00Z"
            case "missing-field":
                del row["values"]["msl"]
            case "dewpoint":
                row["values"]["td2m"] = 300

    change(root, "first", mutate)
    reject(root, capsys)


@pytest.mark.parametrize(
    "case", ["duplicate", "missing", "early", "at-target", "bad-level", "period", "source"]
)
def test_bad_truth(root, capsys, case):
    def mutate(data):
        row = data["rows"][0]
        match case:
            case "duplicate":
                data["rows"].append(row)
            case "missing":
                data["rows"].pop()
            case "early":
                row["available_utc"] = "2024-02-01T13:59:59Z"
            case "at-target":
                row["available_utc"] = row["target_utc"]
            case "bad-level":
                data["fields"]["msl"]["level"] = "surface"
            case "period":
                data["fields"]["t2m"]["period"] = "max"
            case "source":
                data["source_id"] = "other"

    change(root, "truth", mutate)
    reject(root, capsys)


@pytest.mark.parametrize(
    "case", ["duplicate", "schema", "target", "issue", "alias", "role", "unknown", "duplicate-key"]
)
def test_manifest(root, capsys, case):
    def mutate(m):
        match case:
            case "duplicate":
                m["grid"].append(m["grid"][0])
            case "schema":
                m["schema"] = "wrfcomp-points-v2"
            case "target":
                m["grid"][0]["cutoff_utc"] = m["grid"][0]["target_utc"]
            case "issue":
                m["grid"][0]["cutoff_utc"] = "2024-02-01T12:00:00Z"
            case "alias":
                m["evidence"][2]["id"] = m["evidence"][1]["id"]
            case "role":
                m["evidence"].reverse()
            case "unknown":
                m["grid"][0]["airport"] = "XXXX"

    change(root, "manifest", mutate)
    if case == "duplicate-key":
        path = root / "manifest.json"
        path.write_bytes(b'{"source":"offline",' + path.read_bytes()[1:])
    reject(root, capsys)


@pytest.mark.parametrize("name", ["first", "second", "reference"])
@pytest.mark.parametrize("at,expected", [("13:59:59", "matched"), ("14:00:00", "late"), ("14:00:01", "late")])
def test_common_cutoff(root, capsys, name, at, expected):
    time = f"2024-02-01T{at}Z"
    change(root, name, lambda d: d["rows"][0].update(inputs_available_utc=time, available_utc=time))
    result = slices(root, capsys)
    for (_var, lead), row in result.items():
        if lead == 6:
            assert row["cases"][0]["status"] == expected
    assert result["t2m", 12]["matched"] == 4


def test_no_matches_and_missing_component(root, capsys):
    def clear(data):
        for row in data["rows"]:
            row["values"]["u10"] = None

    change(root, "reference", clear)
    result = slices(root, capsys)
    assert result["v10", 6]["matched"] == 4
    for key in ["u10", "direction10", "speed10"]:
        row = result[key, 6]
        assert row["matched"] == 0 and row["reference_mae"] is None
        assert row["scores"] == [dict(mae=None, bias=None, skill=None, wins=0, ties=0, losses=0)] * 2


def test_wind_from_wrap_and_sign(root, capsys):
    def winds(data, angle):
        for row in data["rows"]:
            row["values"].update(
                u10=-5 * math.sin(math.radians(angle)), v10=-5 * math.cos(math.radians(angle))
            )

    for name, angle in zip(FILES, [359, 270, 1, 357], strict=True):
        change(root, name, lambda d, a=angle: winds(d, a))
    result = slices(root, capsys)
    row = result["direction10", 6]
    assert row["cases"][0]["observed"] == 359
    assert row["cases"][0]["reference"] == 270
    assert row["reference_mae"] == 89
    assert [r["bias"] for r in row["scores"]] == [2, -2]
    assert [r["mae"] for r in row["scores"]] == [2, 2]
    assert result["speed10", 6]["cases"][0]["forecasts"] == [5, 5]


@pytest.mark.parametrize("name", ["observer", "standard", "breeze-v1", "breeze-v2"])
def test_release_text_must_match_declared_digest(root, capsys, name):
    change(root, "releases", lambda descriptors: descriptors.update({name: "revised"}))
    reject(root, capsys)


def test_direction_tie_at_south_and_forecast_calm(root, capsys):
    def constant(data, v):
        for row in data["rows"]:
            row["values"].update(u10=0, v10=v)

    for name, v in zip(FILES, [-1, 1, 1, -1], strict=True):
        change(root, name, lambda data, value=v: constant(data, value))
    direction = slices(root, capsys)["direction10", 6]
    assert direction["scores"][0]["bias"] == -180
    assert direction["scores"][0]["ties"] == direction["matched"]
    change(root, "second", lambda data: constant(data, 0))
    result = slices(root, capsys)
    assert result["direction10", 6]["matched"] == 0
    assert result["direction10", 6]["cases"][0]["status"] == "calm"
    assert result["speed10", 6]["matched"] == 4


def test_held_values_and_missing_truth_never_change_reference_population(root, capsys):
    def edit(data):
        data["rows"][0]["values"]["msl"] = None
        data["rows"][-1]["values"] = data["rows"][1]["values"]

    change(root, "truth", edit)
    result = slices(root, capsys)
    assert result["msl", 6]["matched"] == 3 and result["msl", 12]["matched"] == 3
    assert result["t2m", 6]["matched"] == 4
    for row in result.values():
        assert row["cases"][-1]["status"] == "held"
        assert row["cases"][-1]["observed"] is None
