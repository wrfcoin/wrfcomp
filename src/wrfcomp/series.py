"""Offline attributed intake and read-only reports for the six-hour temperature pilot."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, ValidationError

from wrfcomp import competition as pilot

Digest = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class Method(pilot._Strict):
    name: pilot.Alias
    release: str = Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
    sha256: Digest


class Declaration(pilot._Strict):
    person: pilot.Alias | None
    method: Method
    manual_edit: bool


class Receipt(pilot._Strict):
    participant: pilot.Alias
    round_sha256: Digest
    entry_sha256: Digest
    received_utc: str


class Binding(pilot._Strict):
    version: Literal["wrfcomp-attribution-v1"] = Field(alias="schema")
    receipt: Receipt
    declaration: Declaration

    @property
    def digest(self) -> str:
        return pilot._digest(self.model_dump(by_alias=True))

    def check_time(self, rules: pilot.Rules, witnessed_utc: str) -> None:
        receipt = self.receipt
        if receipt.round_sha256 != rules.digest or receipt.participant not in rules.participants:
            raise ValueError("binding does not match the invitation")
        if not pilot._time(receipt.received_utc) <= pilot._time(witnessed_utc) < rules.deadline:
            raise ValueError("witness must record the binding after receipt and before the deadline")


class Witness(pilot._Strict):
    sha256: Digest
    witnessed_utc: str


class RoundPins(pilot._Strict):
    round_id: pilot.Alias
    round_sha256: Digest
    seal_sha256: Digest
    truth_sha256: Digest | None
    reason: pilot.Alias | None
    bindings: dict[pilot.Alias, Witness]


class Manifest(pilot._Strict):
    version: Literal["wrfcomp-series-v1"] = Field(alias="schema")
    source: Literal["pilot", "synthetic"]
    rounds: list[RoundPins] = Field(min_length=1)


def submit(db: Path, participant: str, entry_file: Path, declaration_file: Path) -> dict:
    """Commit the original receipt and its attribution together, including on retry."""
    entry = pilot.Entry.model_validate(pilot._read(entry_file))
    declaration = Declaration.model_validate(pilot._read(declaration_file))
    with pilot._transaction(db) as (record, conn):
        retry = participant in record.entries
        receipt = pilot._accept(record, participant, entry)
        binding = Binding(schema="wrfcomp-attribution-v1", receipt=receipt, declaration=declaration)
        conn.execute("CREATE TABLE IF NOT EXISTS attribution (participant TEXT PRIMARY KEY, digest TEXT)")
        if retry:
            saved = conn.execute("SELECT digest FROM attribution WHERE participant=?", (participant,))
            if saved.fetchone() != (binding.digest,):
                raise ValueError("cannot add or change attribution after intake")
        else:
            conn.execute("INSERT INTO attribution VALUES (?, ?)", (participant, binding.digest))
        return binding.model_dump(by_alias=True)


def confirm(rules: pilot.Rules, binding: Binding, entry: Path, receipt: Path, declaration: Path) -> dict:
    """Participant checks retained files without sending forecast values to the witness."""
    forecast = pilot.Entry.model_validate(pilot._read(entry))
    forecast.check(rules, binding.receipt.participant)
    if (
        binding.receipt.model_dump() != pilot._read(receipt)
        or binding.receipt.entry_sha256 != pilot._digest(forecast.model_dump())
        or binding.declaration != Declaration.model_validate(pilot._read(declaration))
    ):
        raise ValueError("binding differs from retained entry, receipt or declaration")
    binding.check_time(rules, binding.receipt.received_utc)
    return {"sha256": binding.digest}


def _bindings(folder: Path, pins: RoundPins, record: pilot.Round) -> dict[str, Declaration]:
    expected = {f"binding-{name}.json" for name in pins.bindings}
    if {p.name for p in folder.glob("binding-*.json")} != expected:
        raise ValueError("binding files differ from witness index")
    people = set()
    declarations = {}
    for name, witness in pins.bindings.items():
        binding = Binding.model_validate(pilot._read(folder / f"binding-{name}.json"))
        if binding.digest != witness.sha256:
            raise ValueError("attribution differs from witness digest")
        if name not in record.entries or binding.receipt.model_dump() != pilot._receipt(record, name):
            raise ValueError("binding differs from sealed receipt")
        binding.check_time(record.rules, witness.witnessed_utc)
        person = binding.declaration.person
        if person is not None:
            if person in people:
                raise ValueError("duplicate person in round")
            people.add(person)
        declarations[name] = binding.declaration
    return declarations


@dataclass
class VerifiedRound:
    pins: RoundPins
    record: pilot.Round
    declarations: dict[str, Declaration]
    result: dict | None


def _verify(root: Path, pins: RoundPins) -> VerifiedRound:
    folder = root / pins.round_id
    seal = folder / "sealed.json"
    truth = folder / "observations.json"
    result = folder / "result.json"
    record = pilot._sealed(seal, pins.seal_sha256)
    if record.rules.round_id != pins.round_id or record.rules.digest != pins.round_sha256:
        raise ValueError("round differs from witnessed rules")
    declarations = _bindings(folder, pins, record)
    if pins.reason is not None:
        if pins.truth_sha256 is not None or result.exists() or truth.exists():
            raise ValueError("held round must omit settlement files and truth pin")
        return VerifiedRound(pins, record, declarations, None)
    if pins.truth_sha256 is None:
        raise ValueError("missing observation digest")
    replay = pilot.score(seal, truth, pins.seal_sha256, pins.truth_sha256, pins.round_sha256)
    if pilot._encode(pilot._read(result)) != pilot._encode(replay):
        raise ValueError("published result differs from replay")
    return VerifiedRound(pins, record, declarations, replay)


@dataclass
class Totals:
    scored: int = 0
    held: int = 0
    cases: int = 0
    signed: int = 0
    absolute: int = 0
    baseline: int = 0
    points: dict[str, int] = field(default_factory=lambda: dict(best=0, individual=0, contribution=0))

    def add(self, other: Totals, *, count_cases: bool = True) -> None:
        if count_cases:
            self.scored += other.scored
            self.held += other.held
            self.cases += other.cases
            self.signed += other.signed
            self.absolute += other.absolute
            self.baseline += other.baseline
        for rule in self.points:
            self.points[rule] += other.points[rule]

    def metrics(self) -> dict | None:
        if not self.cases:
            return None
        scale = 10 * self.cases
        return {
            "matched_cases": self.cases,
            "mae_c": self.absolute / scale,
            "bias_c": self.signed / scale,
            "baseline_mae_c": self.baseline / scale,
            "skill": 1 - self.absolute / self.baseline if self.baseline else None,
            "points": self.points,
        }

    def summary(self) -> dict:
        return {"scored": self.scored, "held": self.held, "metrics": self.metrics()}


def _measure(record: pilot.Round, truth: dict, row: dict) -> Totals:
    """Reconstruct the matched grid from forecasts and truth in integer tenths."""
    predicted = record.entries[row["participant"]].forecast_tenths_c
    baseline = record.rules.baseline_tenths_c
    if truth.keys() != baseline.keys() or truth.keys() != predicted.keys():
        raise ValueError("unmatched airport coverage")
    errors = {site: predicted[site] - observed for site, observed in truth.items()}
    if errors != row["errors_tenths_c"]:
        raise ValueError("unmatched signed errors")
    return Totals(
        scored=1,
        cases=len(errors),
        signed=sum(errors.values()),
        absolute=sum(map(abs, errors.values())),
        baseline=sum(abs(baseline[site] - t) for site, t in truth.items()),
        points=row["points"],
    )


def _summarize(item: VerifiedRound, people: dict[str, Totals], methods: dict[str, Totals]) -> dict:
    pins, record, result = item.pins, item.record, item.result
    status = "scored" if result else "held"
    rows = {r["participant"]: r for r in result["rows"]} if result else {}
    entries = []
    raw = {}
    for alias in sorted(record.rules.participants):
        entry = record.entries.get(alias)
        declaration = item.declarations.get(alias)
        totals = None
        if entry:
            totals = _measure(record, result["truth_tenths_c"], rows[alias]) if result else Totals(held=1)
            if declaration and declaration.person:
                people.setdefault(declaration.person, Totals()).add(totals)
            if declaration and not declaration.manual_edit:
                digest = declaration.method.sha256
                if digest in raw and raw[digest] != entry.forecast_tenths_c:
                    raise ValueError("conflicting unedited outputs for one method in a round")
                # One case per method/target/airport. Awards belong to individual entries.
                methods.setdefault(digest, Totals()).add(totals, count_cases=digest not in raw)
                raw[digest] = entry.forecast_tenths_c
        entries.append(
            {
                "alias": alias,
                "status": status if entry else "missed",
                "person": declaration.person if declaration else None,
                "method": declaration.method.model_dump() if declaration else None,
                "manual_edit": declaration.manual_edit if declaration else None,
                "metrics": totals.metrics() if totals else None,
            }
        )
    return {
        **pins.model_dump(exclude={"bindings"}),
        "target_utc": record.rules.target_utc,
        "deadline_utc": record.rules.deadline.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": status,
        "unallocated": result["unallocated"] if result else None,
        "entries": entries,
    }


def report(path: Path, digest: str) -> dict:
    manifest = Manifest.model_validate(pilot._read(path, digest))
    rounds = []
    ids, targets = set(), set()
    labels = {}
    for pins in manifest.rounds:
        if pins.round_id in ids:
            raise ValueError("duplicate round")
        ids.add(pins.round_id)
        item = _verify(path.parent, pins)
        target = item.record.rules.target_utc
        if target in targets:
            raise ValueError("duplicate target")
        targets.add(target)
        for declaration in item.declarations.values():
            method = declaration.method
            if labels.setdefault(method.sha256, method) != method:
                raise ValueError("inconsistent labels for method digest")
        rounds.append(item)

    people, methods = {}, {}
    rounds.sort(key=lambda item: item.record.rules.target_utc)
    summaries = [_summarize(item, people, methods) for item in rounds]
    ordered = sorted(methods, key=lambda d: (labels[d].name, labels[d].release, d))
    return {
        "schema": "wrfcomp-accuracy-v1",
        "source": manifest.source,
        "manifest_sha256": digest,
        "units": "simulated points",
        "rounds": summaries,
        "people": [{"person": p, **people[p].summary()} for p in sorted(people)],
        "methods": [{"method": labels[d].model_dump(), **methods[d].summary()} for d in ordered],
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, fields in {
        "submit": ("db", "participant", "entry", "declaration"),
        "confirm": ("rules", "entry", "receipt", "declaration", "binding"),
        "witness": ("rules", "binding"),
        "report": ("manifest",),
    }.items():
        command = commands.add_parser(name)
        for field_name in fields:
            command.add_argument(field_name, type=str if field_name == "participant" else Path)
        if name == "report":
            command.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "report":
            output = report(args.manifest, args.manifest_sha256)
        elif args.command == "submit":
            output = submit(args.db, args.participant, args.entry, args.declaration)
        else:
            rules = pilot.Rules.model_validate(pilot._read(args.rules))
            rules.check()
            binding = Binding.model_validate(pilot._read(args.binding))
            if args.command == "confirm":
                output = confirm(rules, binding, args.entry, args.receipt, args.declaration)
            else:
                timestamp = pilot._stamp(pilot._now())
                binding.check_time(rules, timestamp)
                output = {"sha256": binding.digest, "witnessed_utc": timestamp}
    except ValidationError as exc:
        parser.error(f"invalid series input: {exc.errors(include_input=False)[0]['type']}")
    except (ValueError, TypeError, KeyError, OverflowError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
