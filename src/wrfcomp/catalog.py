"""Export a pinned, read-only public discovery snapshot for the temperature pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import Field, ValidationError

from wrfcomp import competition as pilot
from wrfcomp.series import Digest

UTC_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


class ReportPins(pilot._Strict):
    sha256: Digest
    bytes: int = Field(gt=0)
    seal_sha256: Digest
    truth_sha256: Digest


class Listing(pilot._Strict):
    round_id: pilot.Alias
    round_sha256: Digest
    status: Literal["accepting", "held", "closed"]
    report: ReportPins | None


class Index(pilot._Strict):
    version: Literal["wrfcomp-catalog-index-v1"] = Field(alias="schema")
    source: Literal["synthetic", "pilot"]
    as_of_utc: str
    rounds: list[Listing]


class DesktopReport(pilot._Strict):
    sealed: str
    observations: str
    result: str


def _verify_report(path: Path, pins: ReportPins, rules: pilot.Rules, snapshot: datetime) -> None:
    raw = path.read_bytes()
    if len(raw) != pins.bytes or hashlib.sha256(raw).hexdigest() != pins.sha256:
        raise ValueError("report bytes differ from release record")
    wrapper = DesktopReport.model_validate(json.loads(raw.decode("utf-8"), object_pairs_hook=pilot._unique))

    # Preserve the exact embedded UTF-8 bytes for the original file-based scorer.
    with TemporaryDirectory() as scratch:
        seal = Path(scratch) / "sealed.json"
        archive = Path(scratch) / "observations.json"
        seal.write_bytes(wrapper.sealed.encode("utf-8"))
        archive.write_bytes(wrapper.observations.encode("utf-8"))
        replay = pilot.score(seal, archive, pins.seal_sha256, pins.truth_sha256, rules.digest)
        if pilot._time(pilot._read(archive)["completed_at"]) > snapshot:
            raise ValueError("observations were unavailable at snapshot time")
    result = json.loads(wrapper.result, object_pairs_hook=pilot._unique)
    if pilot._encode(result) != pilot._encode(replay):
        raise ValueError("report differs from replay")


def _project(root: Path, item: Listing, snapshot: datetime) -> dict:
    folder = root / item.round_id
    rules = pilot.Rules.model_validate(pilot._read(folder / "rules.json"))
    rules.check()
    if rules.round_id != item.round_id or rules.digest != item.round_sha256:
        raise ValueError("rules differ from independent pin")
    if rules.round_id in rules.participants or rules.round_id == rules.observer:
        raise ValueError("public label overlaps a private alias")
    if item.status == "accepting" and snapshot >= rules.deadline:
        raise ValueError("intake already closed")
    if item.status == "closed" and snapshot < rules.deadline:
        raise ValueError("round has not reached cutoff")

    # A file on disk is never authorization to list it. Only read it after these gates.
    if item.report is not None:
        if item.status != "closed" or snapshot < rules.target:
            raise ValueError("report unavailable for this round")
        _verify_report(folder / "round-report.json", item.report, rules, snapshot)

    return {
        "round_id": item.round_id,
        "round_sha256": rules.digest,
        "target_utc": rules.target_utc,
        "deadline_utc": rules.deadline.strftime(UTC_FORMAT),
        "airport_count": len(rules.baseline_tenths_c),
        "access": "invitation-only",
        "status": item.status,
        "publication": "available" if item.report else "withheld",
        "report": item.report.model_dump() if item.report else None,
    }


def export_catalog(path: Path, index_sha256: str) -> bytes:
    """Validate the complete snapshot before emitting any public bytes."""
    index = Index.model_validate(pilot._read(path, index_sha256))
    snapshot = datetime.strptime(index.as_of_utc, UTC_FORMAT).replace(tzinfo=UTC)
    if snapshot.strftime(UTC_FORMAT) != index.as_of_utc or snapshot > pilot._now():
        raise ValueError("invalid snapshot time")
    if len({item.round_id for item in index.rounds}) != len(index.rounds):
        raise ValueError("duplicate round")
    rows = [_project(path.parent, item, snapshot) for item in index.rounds]
    catalog = {
        "schema": "wrfcomp-catalog-v1",
        "source": index.source,
        "as_of_utc": index.as_of_utc,
        "rounds": sorted(rows, key=lambda row: (row["target_utc"], row["round_id"])),
    }
    return (json.dumps(catalog, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("--index-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        output = export_catalog(args.index, args.index_sha256)
    except ValidationError as exc:
        parser.error(f"invalid catalog evidence ({exc.errors(include_input=False)[0]['type']})")
    except (ValueError, TypeError, KeyError, OverflowError, OSError, RecursionError):
        # Upstream exceptions may contain private aliases, observations or local paths.
        parser.error("check the index, rules, snapshot time and report evidence")
    sys.stdout.buffer.write(output)


if __name__ == "__main__":
    main()
