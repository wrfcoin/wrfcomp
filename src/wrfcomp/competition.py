"""Offline six-hour temperature competition. All awards are simulated points."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sqlite3
from collections.abc import Sequence
from contextlib import closing, contextmanager
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from wrfcomp.live import metar

VERSION = "wrfcomp-temperature-pilot-v1"
POOL = 10_000
LEAD = timedelta(hours=6)
WINDOW = timedelta(minutes=15)
Alias = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,31}$")]
Temperatures = dict[str, Annotated[int, Field(ge=-800, le=600)]]


def _now() -> datetime:
    return datetime.now(UTC)


def _encode(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _digest(value: object) -> str:
    return hashlib.sha256(_encode(value)).hexdigest()


def _unique(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("duplicate JSON field")
    return dict(pairs)


def _read(path: Path, expected: str | None = None):
    raw = path.read_bytes()
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("file does not match the supplied SHA-256")
    return json.loads(raw, object_pairs_hook=_unique)


def _stamp(when: datetime) -> str:
    return when.strftime(metar.STAMP)


def _time(text: str) -> datetime:
    value = datetime.strptime(text, metar.STAMP).replace(tzinfo=UTC)
    if text != _stamp(value):
        raise ValueError("noncanonical UTC timestamp")
    return value


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Rules(_Strict):
    round_id: Alias
    target_utc: str
    observer: Alias
    collection_minute: int = Field(ge=16, le=119)
    participants: list[Alias] = Field(min_length=2, max_length=100)
    baseline_tenths_c: Temperatures = Field(min_length=1, max_length=500)

    @property
    def target(self) -> datetime:
        return datetime.strptime(self.target_utc, "%Y-%m-%dT%H:00:00Z").replace(tzinfo=UTC)

    @property
    def deadline(self) -> datetime:
        return self.target - LEAD

    @property
    def digest(self) -> str:
        return _digest([VERSION, self.model_dump()])

    def check(self) -> None:
        if self.target.strftime("%Y-%m-%dT%H:00:00Z") != self.target_utc:
            raise ValueError("target must be a full UTC hour")
        if self.observer in self.participants:
            raise ValueError("observer must be independent")
        if len(set(self.participants)) != len(self.participants):
            raise ValueError("duplicate participant")
        with Path(metar.__file__).with_name("stations_icao.csv").open(encoding="utf-8") as f:
            sites = {r["icao"] for r in csv.DictReader(f)}
        if not self.baseline_tenths_c.keys() <= sites:
            raise ValueError("unknown airport")


class Entry(_Strict):
    round_sha256: str
    participant: Alias
    forecast_tenths_c: Temperatures

    def check(self, rules: Rules, participant: str) -> None:
        if self.round_sha256 != rules.digest:
            raise ValueError("wrong round")
        if self.participant != participant or participant not in rules.participants:
            raise ValueError("wrong participant")
        if self.forecast_tenths_c.keys() != rules.baseline_tenths_c.keys():
            raise ValueError("predict every airport exactly once")


class Round(_Strict):
    version: str
    rules: Rules
    opened: str
    entries: dict[str, Entry]
    arrivals: dict[str, str]
    sealed: str | None

    def check(self) -> None:
        self.rules.check()
        start = _time(self.opened)
        if self.version != VERSION or start >= self.rules.deadline:
            raise ValueError("invalid round")
        if self.entries.keys() != self.arrivals.keys():
            raise ValueError("incomplete receipts")
        for name, entry in self.entries.items():
            entry.check(self.rules, name)
            if not start <= _time(self.arrivals[name]) < self.rules.deadline:
                raise ValueError("invalid submission time")
        if self.sealed is not None:
            if not self.rules.deadline <= _time(self.sealed) < self.rules.target - WINDOW:
                raise ValueError("seal after the deadline and before the observation window")
            if len(self.entries) < 2:
                raise ValueError("need at least two timely forecasts")


def prepare(rules_file: Path, participant: str, values: Path) -> dict:
    """Participant-side envelope. No participant timestamp is accepted."""
    rules = Rules.model_validate(_read(rules_file))
    rules.check()
    entry = Entry(round_sha256=rules.digest, participant=participant, forecast_tenths_c=_read(values))
    entry.check(rules, participant)
    return entry.model_dump()


def open_round(db: Path, rules_file: Path) -> dict:
    rules = Rules.model_validate(_read(rules_file))
    rules.check()
    record = Round(version=VERSION, rules=rules, opened=_stamp(_now()), entries={}, arrivals={}, sealed=None)
    record.check()
    try:
        db.touch(mode=0o600, exist_ok=False)
    except FileExistsError as exc:
        raise ValueError("round database already exists") from exc
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE contest (body BLOB NOT NULL)")
        conn.execute("INSERT INTO contest VALUES (?)", (_encode(record.model_dump()),))
    return {"round_sha256": rules.digest, "deadline_utc": rules.deadline.isoformat()}


@contextmanager
def _transaction(db: Path):
    # Serialize competing submissions and the seal. Read the clock only once
    # the recorder has the lock, never from a participant's file or mtime.
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=rw", uri=True)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        ((body,),) = conn.execute("SELECT body FROM contest").fetchall()
        record = Round.model_validate(json.loads(body, object_pairs_hook=_unique))
        record.check()
        yield record, conn
        record.check()
        conn.execute("UPDATE contest SET body=?", (_encode(record.model_dump()),))


def submit(db: Path, participant: str, entry_file: Path) -> dict:
    entry = Entry.model_validate(_read(entry_file))
    with _transaction(db) as (record, _):
        return _accept(record, participant, entry)


def _accept(record: Round, participant: str, entry: Entry) -> dict:
    """Apply first-entry rules inside the recorder's write transaction."""
    entry.check(record.rules, participant)
    if participant in record.entries:
        if entry != record.entries[participant]:
            raise ValueError("participant already submitted a different forecast")
    else:
        now = _now()
        if record.sealed or now >= record.rules.deadline:
            raise ValueError("submission deadline has passed")
        record.entries[participant] = entry
        record.arrivals[participant] = _stamp(now)
    return _receipt(record, participant)


def _receipt(record: Round, participant: str) -> dict:
    return {
        "participant": participant,
        "round_sha256": record.rules.digest,
        "received_utc": record.arrivals[participant],
        "entry_sha256": _digest(record.entries[participant].model_dump()),
    }


def _sealed(bundle: Path, seal_sha256: str) -> Round:
    record = Round.model_validate(_read(bundle, seal_sha256))
    record.check()
    if record.sealed is None or _time(record.sealed) > _now():
        raise ValueError("round is not sealed or the seal is in the future")
    return record


def check_entry(bundle: Path, entry_file: Path, receipt: Path, seal_sha256: str) -> dict:
    """Compare the original entry and its private recorder receipt with the public seal."""
    record = _sealed(bundle, seal_sha256)
    entry = Entry.model_validate(_read(entry_file))
    name = entry.participant
    if record.entries.get(name) != entry or _read(receipt) != _receipt(record, name):
        raise ValueError("entry or receipt does not match the sealed round")
    return {"participant": name, "inclusion": "VERIFIED", "seal_sha256": seal_sha256}


def seal(db: Path, output: Path) -> str:
    """Persist first, so re-export after an interrupted write preserves the original seal."""
    with _transaction(db) as (record, _):
        if record.sealed is None:
            record.sealed = _stamp(_now())
        body = _encode(record.model_dump())
    with output.open("xb") as f:
        f.write(body)
    return hashlib.sha256(body).hexdigest()


def _truth(rules: Rules, data: dict) -> tuple[dict[str, int], dict[str, int]]:
    if (
        not isinstance(data, dict)
        or data.get("source") != metar.API
        or not isinstance(data.get("reports"), list)
    ):
        raise ValueError("expected an archived NOAA METAR fetch")
    start, end = _time(data["started_at"]), _time(data["completed_at"])
    planned = rules.target + timedelta(minutes=rules.collection_minute)
    if not planned <= start < planned + timedelta(minutes=1):
        raise ValueError("archive outside the announced collection minute")
    if not start <= end <= min(_now(), rules.target + timedelta(hours=2)):
        raise ValueError("observation archive outside verification window")
    hours = data.get("hours")
    # Requests may be batched. Even the last request must reach the earliest
    # admissible observation, so use the completion time conservatively.
    if (
        type(hours) is not int
        or not 1 <= hours <= metar.MAX_HOURS
        or end - timedelta(hours=hours) > rules.target - WINDOW
    ):
        raise ValueError("missing or insufficient observation lookback")
    by_site = {s: {} for s in rules.baseline_tenths_c}
    for report in data["reports"]:
        if not isinstance(report, dict):
            continue
        site = report.get("icaoId")
        if not isinstance(site, str) or site not in by_site:
            continue
        stamp, raw = report.get("obsTime"), report.get("rawOb")
        if not raw or stamp is None:
            continue
        if type(stamp) is not int or not isinstance(raw, str):
            raise ValueError("invalid observation")
        offset = stamp - int(rules.target.timestamp())
        if abs(offset) > 900:
            continue
        if not re.match(rf"^(?:METAR |SPECI )?(?:COR )?{re.escape(site)} ", raw):
            raise ValueError("airport does not match raw report")
        metar.report_time(report)
        corrected = "COR" in raw.split(" RMK ", 1)[0].split()
        temp = metar.decode(raw)["t2m"]
        value = round((temp - 273.15) * 10) if math.isfinite(temp) else None
        by_site[site].setdefault(offset, {}).setdefault(corrected, set()).add(value)
    truth, offsets = {}, {}
    for site, reports in sorted(by_site.items()):
        valid = {}
        for offset, versions in reports.items():
            # A correction supersedes the original even if it withdrew the
            # temperature. Do not let archive order decide conflicting reports.
            values = versions[max(versions)]
            if len(values) != 1:
                raise ValueError(f"conflicting temperatures for {site}")
            (value,) = values
            if value is not None:
                valid[offset] = value
        if not valid:
            raise ValueError(f"no matching temperature for {site}")
        nearest = min(valid, key=lambda t: (abs(t), t))
        truth[site] = valid[nearest]
        offsets[site] = nearest
    return truth, offsets


def _board(record: Round, truth: dict[str, int]) -> dict:
    """One common grid. Compute rankings and allocations before rounding display values."""

    def error(values):
        return sum(abs(values[site] - truth[site]) for site in truth)

    base = error(record.rules.baseline_tenths_c)
    forecasts = {name: entry.forecast_tenths_c for name, entry in record.entries.items()}
    errors = {name: error(values) for name, values in forecasts.items()}
    best = min(errors.values())
    eligible = [name for name in forecasts if errors[name] < base]

    def combined(names):
        if not names:
            return base
        return error({s: Fraction(sum(forecasts[n][s] for n in names), len(names)) for s in truth})

    full = combined(eligible)
    delta = {n: combined([x for x in eligible if x != n]) - full for n in eligible}
    weights = {
        "best": {n: int(errors[n] == best) for n in eligible},
        "individual": {n: base - errors[n] for n in eligible},
        "contribution": {n: max(0, delta[n]) for n in eligible},
    }
    totals = {rule: sum(w.values()) for rule, w in weights.items()}
    rows = []
    scale = 10 * len(truth)
    for name in sorted(errors, key=lambda n: (errors[n], n)):
        points = {k: int(POOL * w.get(name, 0) // totals[k]) if totals[k] else 0 for k, w in weights.items()}
        rows.append(
            {
                "participant": name,
                "entry_sha256": _receipt(record, name)["entry_sha256"],
                "received_utc": record.arrivals[name],
                "errors_tenths_c": {site: forecasts[name][site] - truth[site] for site in truth},
                "rank": 1 + sum(e < errors[name] for e in errors.values()),
                "mae_c": errors[name] / scale,
                "skill": 1 - errors[name] / base if base else None,
                "beats_baseline": name in eligible,
                "contribution_c": float(delta[name] / scale) if name in delta else None,
                "points": points,
            }
        )
    return {
        "rows": rows,
        "missing": sorted(set(record.rules.participants) - forecasts.keys()),
        "baseline_mae_c": base / scale,
        "ensemble_mae_c": float(full / scale) if eligible else None,
        "pool_per_rule": POOL,
        "unallocated": {k: POOL - sum(r["points"][k] for r in rows) for k in weights},
    }


def score(bundle: Path, archive: Path, seal_sha256: str, truth_sha256: str, round_sha256: str) -> dict:
    record = _sealed(bundle, seal_sha256)
    if record.rules.digest != round_sha256:
        raise ValueError("round differs from witnessed rules")
    truth, offsets = _truth(record.rules, _read(archive, truth_sha256))
    return {
        "version": VERSION,
        "units": "paper points",
        "round_sha256": record.rules.digest,
        "round_id": record.rules.round_id,
        "target_utc": record.rules.target_utc,
        "observer": record.rules.observer,
        "collection_minute": record.rules.collection_minute,
        "seal_sha256": seal_sha256,
        "truth_sha256": truth_sha256,
        "truth_tenths_c": truth,
        "offset_seconds": offsets,
        **_board(record, truth),
    }


def _print_table(report: dict) -> None:
    """Display a replayed result without rounding any inputs to the allocation."""
    width = max(12, *(len(r["participant"]) for r in report["rows"]))
    print(f"VERIFIED replay | {report['round_id']} | {report['target_utc']}")
    print(f"Baseline MAE {report['baseline_mae_c']:.2f} C | {report['pool_per_rule']} paper points per rule")
    print(
        f"{'Rank':>4} {'Participant':<{width}} {'MAE C':>7} {'Skill':>10}"
        f" {'Best':>7} {'Individual':>11} {'Contribution':>13}"
    )
    for row in report["rows"]:
        skill = "n/a" if row["skill"] is None else f"{row['skill']:.2%}"
        p = row["points"]
        print(
            f"{row['rank']:>4} {row['participant']:<{width}} {row['mae_c']:>7.2f} {skill:>10} "
            f"{p['best']:>7} {p['individual']:>11} {p['contribution']:>13}"
        )
    print("Unallocated: " + ", ".join(f"{k} {v}" for k, v in report["unallocated"].items()))
    print("Missing: " + (", ".join(report["missing"]) or "none"))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, fields in {
        "open": ("db", "rules"),
        "prepare": ("rules", "participant", "values"),
        "submit": ("db", "participant", "entry"),
        "seal": ("db", "output"),
        "check-entry": ("bundle", "entry", "receipt"),
        "score": ("bundle", "archive"),
        "verify": ("bundle", "archive", "result"),
    }.items():
        command = commands.add_parser(name)
        for field in fields:
            command.add_argument(field, type=str if field == "participant" else Path)
        if name in {"score", "verify", "check-entry"}:
            command.add_argument("--seal-sha256", required=True)
        if name in {"score", "verify"}:
            command.add_argument("--truth-sha256", required=True)
            command.add_argument("--round-sha256", required=True)
        if name == "verify":
            command.add_argument(
                "--table", action="store_true", help="print verified standings instead of JSON"
            )
    args = parser.parse_args(argv)
    try:
        match args.command:
            case "open":
                answer = open_round(args.db, args.rules)
            case "prepare":
                answer = prepare(args.rules, args.participant, args.values)
            case "submit":
                answer = submit(args.db, args.participant, args.entry)
            case "seal":
                answer = {"seal_sha256": seal(args.db, args.output)}
            case "check-entry":
                answer = check_entry(args.bundle, args.entry, args.receipt, args.seal_sha256)
            case "score" | "verify":
                answer = score(
                    args.bundle, args.archive, args.seal_sha256, args.truth_sha256, args.round_sha256
                )
                if args.command == "verify":
                    if _encode(_read(args.result)) != _encode(answer):
                        raise ValueError("report differs from replay")
                    if args.table:
                        _print_table(answer)
                        return
                    answer = {
                        "replay": "VERIFIED",
                        "seal_sha256": args.seal_sha256,
                        "truth_sha256": args.truth_sha256,
                    }
    except ValidationError as exc:
        parser.error(f"invalid contest input: {exc.errors(include_input=False)[0]['type']}")
    except (ValueError, TypeError, KeyError, OverflowError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(answer, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
