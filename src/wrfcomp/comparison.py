"""Compare two point forecast releases against a common reference on a pinned airport grid."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import sys
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, ValidationError

from wrfcomp import competition as pilot
from wrfcomp.live import metar
from wrfcomp.series import Digest

STAMP = "%Y-%m-%dT%H:%M:%SZ"
FILES = ("truth.json", "reference.json", "first.json", "second.json")
ROLES = ("truth", "reference", "method", "method")
UNITS = {
    "t2m": "K",
    "td2m": "K",
    "u10": "m/s",
    "v10": "m/s",
    "msl": "Pa",
    "speed10": "m/s",
    "direction10": "deg",
}
LEVELS = {"t2m": "2m-agl", "td2m": "2m-agl", "u10": "10m-agl", "v10": "10m-agl", "msl": "mean-sea-level"}
FIELDS = {key: dict(unit=UNITS[key], level=level, period="instant") for key, level in LEVELS.items()}
Lead = Annotated[int, Field(ge=1, le=240)]


def _time(text: str) -> datetime:
    value = datetime.strptime(text, STAMP).replace(tzinfo=UTC)
    if value.strftime(STAMP) != text:
        raise ValueError("noncanonical UTC time")
    return value


class Identity(pilot._Strict):
    id: pilot.Alias
    role: Literal["truth", "reference", "method"]
    source_id: pilot.Alias
    release_sha256: Digest


class Pin(Identity):
    sha256: Digest

    def public(self) -> dict:
        return {"id": self.id, "sha256": self.sha256}


class Case(pilot._Strict):
    airport: str
    target_utc: str
    lead_hours: Lead
    cutoff_utc: str

    @property
    def key(self) -> tuple[str, str, int]:
        return self.airport, self.target_utc, self.lead_hours


class Manifest(pilot._Strict):
    version: Literal["wrfcomp-points-v1"] = Field(alias="schema")
    source: Literal["offline", "synthetic"]
    grid: list[Case] = Field(min_length=1)
    evidence: list[Pin] = Field(min_length=4, max_length=4)

    def check(self) -> None:
        if tuple(pin.role for pin in self.evidence) != ROLES or len({pin.id for pin in self.evidence}) != 4:
            raise ValueError("expected distinct truth, reference and two method IDs")
        if len({pin.release_sha256 for pin in self.evidence[1:]}) != 3:
            raise ValueError("duplicate forecast release")
        if len({case.key for case in self.grid}) != len(self.grid):
            raise ValueError("duplicate grid case")
        with Path(metar.__file__).with_name("stations_icao.csv").open(encoding="utf-8") as stream:
            airports = {r["icao"] for r in csv.DictReader(stream)}
        for case in self.grid:
            target = _time(case.target_utc)
            issued = target - timedelta(hours=case.lead_hours)
            if case.airport not in airports or not issued < _time(case.cutoff_utc) < target:
                raise ValueError("invalid airport or cutoff")


Temperature = Annotated[float, Field(ge=193.15, le=333.15)]
Wind = Annotated[float, Field(ge=-90, le=90)]


class Values(pilot._Strict):
    t2m: Temperature | None
    td2m: Temperature | None
    u10: Wind | None
    v10: Wind | None
    msl: Annotated[float, Field(ge=85000, le=109000)] | None

    def check(self) -> None:
        if self.t2m is not None and self.td2m is not None and self.td2m > self.t2m:
            raise ValueError("dew point above temperature")
        if (
            self.u10 is not None
            and self.v10 is not None
            and math.hypot(self.u10, self.v10) > metar.MAX_WIND_MS
        ):
            raise ValueError("wind out of range")

    def point(self, variable: str) -> float | None:
        if variable in FIELDS:
            return getattr(self, variable)
        if self.u10 is None or self.v10 is None:
            return None
        if variable == "speed10":
            return math.hypot(self.u10, self.v10)
        if self.u10 == self.v10 == 0:
            return None
        return math.degrees(math.atan2(-self.u10, -self.v10)) % 360


class Observation(pilot._Strict):
    airport: str
    target_utc: str
    available_utc: str
    status: Literal["ok", "held"]
    values: Values


class Forecast(pilot._Strict):
    airport: str
    target_utc: str
    lead_hours: Lead
    issued_utc: str
    inputs_available_utc: str
    available_utc: str
    values: Values


class Artifact(Identity):
    fields: dict[str, dict[str, str]]
    rows: list[dict]


def _load(path: Path, pin: Pin, expected: set[tuple]) -> dict:
    data = Artifact.model_validate(pilot._read(path, pin.sha256))
    if data.model_dump(exclude={"rows", "fields"}) != pin.model_dump(exclude={"sha256"}):
        raise ValueError("evidence identity differs from manifest")
    if data.fields != FIELDS:
        raise ValueError("incorrect variable, level, period or unit")
    rows = {}
    for raw in data.rows:
        if pin.role == "truth":
            row = Observation.model_validate(raw)
            key = row.airport, row.target_utc
            if _time(row.available_utc) <= _time(row.target_utc):
                raise ValueError("truth must arrive after target")
        else:
            row = Forecast.model_validate(raw)
            key = row.airport, row.target_utc, row.lead_hours
            issue = _time(row.issued_utc)
            if issue + timedelta(hours=row.lead_hours) != _time(row.target_utc):
                raise ValueError("issue does not match lead")
            if not issue <= _time(row.inputs_available_utc) <= _time(row.available_utc):
                raise ValueError("inconsistent forecast availability")
        row.values.check()
        if key in rows:
            raise ValueError("duplicate evidence case")
        rows[key] = row
    if rows.keys() != expected:
        raise ValueError("incomplete or unexpected grid")
    return rows


def _status(case: Case, obs: Observation, predictions: list[Forecast], variable: str) -> str:
    if obs.status == "held":
        return "held"
    # Times were validated as fixed-width UTC. Inputs cannot arrive after their output.
    if any(row.available_utc >= case.cutoff_utc for row in predictions):
        return "late"
    values = [obs.values, *(row.values for row in predictions)]
    if variable == "direction10":
        if any(v.u10 is None or v.v10 is None for v in values):
            return "missing"
        if any(v.u10 == v.v10 == 0 for v in values):
            return "calm"
    if any(v.point(variable) is None for v in values):
        return "missing"
    return "matched"


def _round(value: float) -> float:
    return round(value, 6) or 0.0


def _score(errors: list[float], baseline: list[float]) -> dict:
    n = len(errors)
    absolute = math.fsum(map(abs, errors))
    reference = math.fsum(map(abs, baseline))
    wins = losses = 0
    for error, base in zip(errors, baseline, strict=True):
        if abs(error) < abs(base):
            wins += 1
        elif abs(error) > abs(base):
            losses += 1
    return {
        "mae": _round(absolute / n) if n else None,
        "bias": _round(math.fsum(errors) / n) if n else None,
        "skill": _round(1 - absolute / reference) if reference else None,
        "wins": wins,
        "losses": losses,
        "ties": n - wins - losses,
    }


def _slice(variable: str, grid: list[Case], truth: dict, forecasts: list[dict]) -> dict:
    cases = []
    errors = [[], [], []]
    for case in grid:
        obs = truth[case.airport, case.target_utc]
        predictions = [rows[case.key] for rows in forecasts]
        status = _status(case, obs, predictions, variable)
        points = [None] * 4
        if status == "matched":
            values = [row.values.point(variable) for row in (obs, *predictions)]
            for group, value in zip(errors, values[1:], strict=True):
                error = value - values[0]
                group.append((error + 180) % 360 - 180 if variable == "direction10" else error)
            points = [_round(v) for v in values]
            if variable == "direction10":
                points = [v % 360 for v in points]
        cases.append(
            {
                **case.model_dump(exclude={"lead_hours"}),
                "status": status,
                "observed": points[0],
                "reference": points[1],
                "forecasts": points[2:],
            }
        )
    baseline = errors[0]
    return {
        "variable": variable,
        "unit": UNITS[variable],
        "lead_hours": grid[0].lead_hours,
        "total": len(grid),
        "matched": len(baseline),
        "reference_mae": _round(math.fsum(map(abs, baseline)) / len(baseline)) if baseline else None,
        "scores": [_score(group, baseline) for group in errors[1:]],
        "cases": cases,
    }


def compare(path: Path, digest: str) -> dict:
    index = Manifest.model_validate(pilot._read(path, digest))
    index.check()
    releases = pilot._read(path.parent / "releases.json")
    if not isinstance(releases, dict) or releases.keys() != {pin.id for pin in index.evidence}:
        raise ValueError("incorrect release roster")
    for pin in index.evidence:
        text = releases[pin.id]
        if (
            not isinstance(text, str)
            or not text.strip()
            or hashlib.sha256(text.encode()).hexdigest() != pin.release_sha256
        ):
            raise ValueError("release descriptor differs from manifest")
    expected = {case.key for case in index.grid}
    truth = _load(path.parent / FILES[0], index.evidence[0], {key[:2] for key in expected})
    forecasts = [
        _load(path.parent / name, pin, expected)
        for name, pin in zip(FILES[1:], index.evidence[1:], strict=True)
    ]
    by_lead = {}
    for case in sorted(index.grid, key=lambda c: (c.lead_hours, c.target_utc, c.airport)):
        by_lead.setdefault(case.lead_hours, []).append(case)
    return {
        "schema": "wrfcomp-comparison-v1",
        "source": index.source,
        "manifest_sha256": digest,
        "truth": index.evidence[0].public(),
        "reference": index.evidence[1].public(),
        "methods": [pin.public() for pin in index.evidence[2:]],
        "slices": [_slice(var, grid, truth, forecasts) for grid in by_lead.values() for var in UNITS],
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        output = pilot._encode(compare(args.manifest, args.manifest_sha256))
    except ValidationError as exc:
        parser.error(f"invalid point evidence ({exc.errors(include_input=False)[0]['type']})")
    except (ValueError, TypeError, OSError, OverflowError, RecursionError):
        parser.error("check point evidence digests, fields, timestamps and coverage")
    sys.stdout.buffer.write(output + b"\n")


if __name__ == "__main__":
    main()
