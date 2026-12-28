"""Non-minting, deterministic forecast incentive pilot.

Uses verified, predeclared identities and frozen round inputs. An attestation,
wallet and independent observation system must supply those inputs. This module
has no wallet, network, authority to issue coins or access to station files.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha3_256, sha256

from wrfcomp.forecast_limits import exact_limits

SCALE = 1_000_000
BPS = 10_000
FIELDS = ("t2m", "td2m", "msl", "u10", "v10")
AIRPORTS = 500
WIDTH = len(FIELDS)
HOUR = 3600
DIGEST = re.compile("[a-f0-9]{64}")
CAP = 21_000_000 * 100_000_000
FIELD_LIMITS = ((-800, 600), (-800, 600), (8500, 10900), (-900, 900), (-900, 900))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def unsigned(value):
    return type(value) is int and 0 <= value <= 2**64 - 1


def digest(s):
    return type(s) is str and bool(DIGEST.fullmatch(s)) and s != "0" * 64


def check_row(row, *, truth=False):
    require(type(row) is tuple and len(row) == WIDTH, "expected five primitive fields")
    for x, (lo, hi) in zip(row, FIELD_LIMITS, strict=True):
        if truth and x is None:
            continue
        require(type(x) is int and lo <= x <= hi, "invalid airport value or missing forecast")
    t, dew, _, u, v = row
    if None not in (t, dew):
        require(dew <= t, "dew point above temperature")
    require((u is None) == (v is None), "unpaired wind")
    if u is not None:
        require(u * u + v * v <= 900**2, "wind vector out of range")


def grid_bytes(grid):
    require(type(grid) is tuple and len(grid) == AIRPORTS, "expected 500 airport rows")
    for row in grid:
        check_row(row)
    return b"".join(struct.pack("<5h", *row) for row in grid)


def method_slice(points: bytes, selected: int):
    """Extract one predeclared method from Desktop's packed i16 [500,3,5]."""
    require(type(selected) is int and 0 <= selected <= 2, "invalid method")
    require(type(points) is bytes and len(points) == 15000, "invalid Desktop output size")
    grid = tuple(struct.unpack_from("<5h", points, (3 * i + selected) * 10) for i in range(AIRPORTS))
    grid_bytes(grid)
    return grid


def canonical(domain, obj):
    encoded = json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False).encode("ascii")
    return sha256(domain.encode("ascii") + b"\x00" + encoded).hexdigest()


@dataclass(frozen=True)
class Round:
    # Issuer-controlled roster and method declarations are independent of the uploaded grid.
    chain: str
    genesis: str
    issue: int
    lead: int
    roster: str
    inputs: str
    baseline: str
    rules: str
    availability: int

    def __post_init__(self):
        require(self.chain in ("888", "111"), "unknown chain")
        require(
            all(digest(v) for v in (self.genesis, self.roster, self.inputs, self.baseline, self.rules)),
            "missing pin",
        )
        require(unsigned(self.issue) and self.issue % (12 * HOUR) == 0, "not a 00/12 UTC issue")
        require(type(self.lead) is int and self.lead in (12, 24, 48), "unsupported lead")
        require(
            unsigned(self.availability) and self.issue <= self.availability < self.cutoff,
            "invalid availability",
        )

    @property
    def target(self):
        return self.issue + self.lead * HOUR

    @property
    def cutoff(self):
        # Same input horizon for every lead. Miss the window if the
        # actual forecast cycle was unavailable before this deadline.
        return self.issue + 6 * HOUR

    @property
    def round_id(self):
        return canonical("airport-five-round-v1", {**vars(self), "fields": FIELDS, "count": AIRPORTS})


@dataclass(frozen=True)
class Entry:
    forecaster: str
    method: str
    run: str
    frozen: int
    selected: int
    grid: tuple

    @property
    def payout(self):
        """Core4 address derived only from the public key that committed."""
        require(digest(self.forecaster), "invalid forecaster key")
        return sha3_256(bytes.fromhex(self.forecaster)).hexdigest()[:40]

    def commitment(self, challenge: Round, salt: str):
        require(all(digest(v) for v in (self.forecaster, self.method, self.run, salt)), "missing evidence")
        require(
            unsigned(self.frozen) and challenge.availability <= self.frozen < challenge.cutoff,
            "invalid freeze",
        )
        require(type(self.selected) is int and 0 <= self.selected <= 2, "invalid method")
        return canonical(
            "airport-five-entry-v1",
            {
                "round": challenge.round_id,
                "forecaster": self.forecaster,
                "payout": self.payout,
                "method": self.method,
                "run": self.run,
                "frozen": self.frozen,
                "selected": self.selected,
                "forecast": sha256(grid_bytes(self.grid)).hexdigest(),
                "salt": salt,
            },
        )


@dataclass(frozen=True)
class Registration:
    owner: str
    method: str
    selected: int
    family: str
    jurisdiction: str

    def __post_init__(self):
        require(
            all(digest(v) for v in (self.owner, self.method, self.family, self.jurisdiction)),
            "registry group missing",
        )
        require(type(self.selected) is int and 0 <= self.selected <= 2, "invalid method")


class Intake:
    """Model a verified recorder. Authentication and finalized clocks are external."""

    def __init__(self, challenge: Round, registry: dict[str, Registration]):
        self.challenge = challenge
        require(
            all(digest(k) and isinstance(v, Registration) for k, v in registry.items()), "unverified registry"
        )
        self.registry = dict(registry)
        self.accepted = {}
        self.revealed = {}
        self.last_time = challenge.availability

    def _advance(self, now):
        # Trusted receipt timestamps may arrive out of order across owners.
        # A diagnostic high-water mark cannot change another owner's window.
        require(unsigned(now) and now >= self.challenge.availability, "before availability")
        self.last_time = max(self.last_time, now)

    def commit(self, signer, commitment, accepted):
        require(signer in self.registry and digest(commitment), "unauthorized")
        owner = self.registry[signer].owner
        if owner in self.accepted:
            old = self.accepted[owner]
            require(old[:2] == (signer, commitment), "conflicting owner intent")
            return old
        require(not self.revealed, "intake sealed")
        require(unsigned(accepted) and accepted < self.challenge.cutoff, "late receipt")
        self._advance(accepted)
        self.accepted[owner] = (signer, commitment, accepted)
        return self.accepted[owner]

    def reveal(self, entry: Entry, salt, revealed):
        require(
            unsigned(revealed) and self.challenge.cutoff <= revealed < self.challenge.target,
            "outside reveal window",
        )
        signer = entry.forecaster
        require(signer in self.registry, "unknown signer")
        reg = self.registry[signer]
        require((entry.method, entry.selected) == (reg.method, reg.selected), "changed method")
        ticket = self.accepted.get(reg.owner)
        require(ticket and ticket[:2] == (signer, entry.commitment(self.challenge, salt)), "unbound reveal")
        require(entry.frozen <= ticket[2] <= revealed, "invalid freeze or reveal order")
        self._advance(revealed)
        self.revealed.setdefault(reg.owner, entry)


class VoidRound(ValueError):
    """One verified common outcome with no comparative score for anyone."""


def errors(predicted, baseline, observed, minimum=450):
    """Paired absolute errors on a common observation mask in canonical units."""
    grid_bytes(predicted)
    grid_bytes(baseline)
    require(type(observed) is tuple and len(observed) == AIRPORTS, "wrong truth roster")
    require(type(minimum) is int and 1 <= minimum <= AIRPORTS, "invalid coverage")
    for row in observed:
        check_row(row, truth=True)
    out = []
    for j in range(WIDTH):
        valid = [i for i, row in enumerate(observed) if row[j] is not None]
        if len(valid) < minimum:
            raise VoidRound("incomplete_truth")

        def mae_sum(values, indexes=valid, field=j):
            return sum(abs(values[i][field] - observed[i][field]) for i in indexes)

        out.append((len(valid), mae_sum(predicted), mae_sum(baseline)))
    if any(c[2] == 0 for c in out):
        raise VoidRound("zero_reference_error")
    return tuple(out)


def pooled_skill(history):
    """Return signed skill in millionths, not the single-station track score."""
    require(history, "empty window")
    require(all(len(row) == WIDTH for row in history), "incomplete window")
    out = []
    for j in range(WIDTH):
        cells = [row[j] for row in history]
        require(
            all(
                len(cell) == 3
                and all(unsigned(n) for n in cell)
                and 450 <= cell[0] <= AIRPORTS
                and cell[2] > 0
                for cell in cells
            ),
            "invalid loss evidence",
        )
        loss = sum(c[1] for c in cells)
        ref = sum(c[2] for c in cells)
        require(ref > 0, "zero benchmark denominator")
        out.append(SCALE - min(2 * SCALE, SCALE * loss // ref))
    return tuple(out)


def airport_qualified(history, window=30, margin=20_000):
    """Pilot setting only. A missing accountable reveal makes this window ineligible."""
    require(
        type(window) is int and window in (30, 60) and unsigned(margin) and margin <= SCALE, "bad threshold"
    )
    if len(history) < window or any(item is None for item in history[-window:]):
        return False
    skills = pooled_skill(history[-window:])
    return min(skills) >= -50_000 and sum(skills) > WIDTH * margin


def near_clone(one, two):
    """Provisional output-equivalence screen, evaluated over all 2,500 values."""
    grid_bytes(one)
    grid_bytes(two)
    return (
        sum(abs(a - b) <= 1 for r, s in zip(one, two, strict=True) for a, b in zip(r, s, strict=True)) >= 2475
    )


def forecast_bps(previous_skill, groups, coverage):
    """Pilot controller. Inputs must be from independently closed PREVIOUS periods."""
    require(
        unsigned(groups)
        and unsigned(coverage)
        and coverage <= BPS
        and type(previous_skill) is int
        and -SCALE <= previous_skill <= SCALE,
        "invalid history",
    )
    improvement = min(200_000, max(0, previous_skill))
    return 500 + 5500 * improvement * min(groups, 10) * coverage // (200_000 * 10 * BPS)


def partition(total, forecast_share):
    require(
        unsigned(total) and total <= CAP and type(forecast_share) is int and 500 <= forecast_share <= 6000,
        "invalid split",
    )
    weights = (70, 15, 10, 5)
    amounts = [total * w // 100 for w in weights]
    order = sorted(range(4), key=lambda j: (-(total * weights[j] % 100), j))
    for j in order[: total - sum(amounts)]:
        amounts[j] += 1
    contribution, attester, producer, node = amounts
    forecast = min(contribution, total * forecast_share // BPS)
    return contribution - forecast, forecast, attester, producer, node


def settlement(total, forecast_share, station_paid, node_held, eligible_votes, winners):
    """Model one block. Each winner has one verified group and a positive score weight.
    No future obligation, unallocated units remain free. No dependence on wallet count.
    """
    station, forecast, attester, producer, node = partition(total, forecast_share)
    require(
        unsigned(station_paid)
        and station_paid <= station
        and unsigned(node_held)
        and node_held <= node
        and unsigned(eligible_votes),
        "over budget",
    )
    require(
        all(isinstance(r, Registration) and unsigned(w) and 0 < w <= SCALE for r, w in winners),
        "invalid winner",
    )
    require(len({r.owner for r, _ in winners}) == len(winners), "multiple awards for one owner")
    weight = sum(w for _, w in winners)
    gross = {r.owner: Fraction(forecast * w, weight) for r, w in winners}
    for group, bps in (("owner", 1000), ("family", 2000), ("jurisdiction", 2500)):
        buckets = {}
        for r, _ in winners:
            buckets.setdefault(getattr(r, group), []).append(r.owner)
        for members in buckets.values():
            subtotal = sum(gross[m] for m in members)
            ceiling = forecast * bps // BPS
            if subtotal > ceiling:
                for m in members:
                    gross[m] *= Fraction(ceiling, subtotal)
    awards = {owner: int(v) for owner, v in sorted(gross.items())}
    # Keep the original apportioned 70 percent denominator. A larger
    # forecast allocation must never inflate pay for the same station work.
    reference = station + forecast
    a = attester * station_paid // reference if reference and eligible_votes else 0
    p = producer * station_paid // reference if reference else 0
    free = total - station_paid - node_held - a - p - sum(awards.values())
    require(free >= 0, "conservation")
    return dict(
        stations=station_paid, forecast=awards, attesters=a, producers=p, node_hold=node_held, unissued=free
    )


def truth_mask(observed):
    """Apply the same field mask to every prediction after pinning raw truth."""
    require(type(observed) is tuple and len(observed) == AIRPORTS, "wrong truth roster")
    valid = []
    for row in observed:
        require(type(row) is tuple and len(row) == WIDTH, "wrong truth shape")
        cells = [
            v if type(v) is int and low <= v <= high else None
            for v, (low, high) in zip(row, FIELD_LIMITS, strict=True)
        ]
        t, dew, _, u, v = cells
        if t is not None and dew is not None and dew > t:
            cells[0] = cells[1] = None
        if u is None or v is None or u * u + v * v > 900**2:
            cells[3] = cells[4] = None
        valid.append(tuple(cells))
    return tuple(valid)


def score_airport_round(book, baseline, observed, actual_truth, expected_truth, observed_at):
    """Frozen aggregate evaluator. Expected truth comes from an external verifier.
    A real caller must authenticate it before using any score. No consensus action.
    """
    q = book.challenge
    require(unsigned(observed_at) and observed_at >= q.target + 1800, "truth before the collection window")
    require(sha256(grid_bytes(baseline)).hexdigest() == q.baseline, "wrong reference")
    require(
        digest(actual_truth)
        and actual_truth == expected_truth
        and canonical("airport-five-truth-v1", {"round": q.round_id, "values": observed}) == actual_truth,
        "wrong truth",
    )
    observed = truth_mask(observed)
    errors(baseline, baseline, observed)
    return {
        owner: errors(book.revealed[owner].grid, baseline, observed) if owner in book.revealed else None
        for owner in sorted({reg.owner for reg in book.registry.values()})
    }


def unique_forecasters(book, baseline, histories, window=30, margin=20000):
    """Proposed eligibility for comparison only. Family caps apply at settlement.
    Suppress subsequent near-identical outputs among otherwise eligible entries.
    The first finalized commitment wins, never its number of aliases.
    """
    require(sha256(grid_bytes(baseline)).hexdigest() == book.challenge.baseline, "wrong reference")
    entries = []
    for owner, entry in book.revealed.items():
        history = histories.get(owner, [])
        if not airport_qualified(history, window, margin) or near_clone(entry.grid, baseline):
            continue
        reg = book.registry[entry.forecaster]
        try:
            current = sum(pooled_skill(history[-1:])) // WIDTH
        except ValueError:
            continue
        skill = min(current, sum(pooled_skill(history[-window:])) // WIDTH)
        if skill <= 0:
            continue
        entries.append((book.accepted[owner][2], book.accepted[owner][1], reg, skill, entry.grid))
    kept = []
    for _, _, reg, skill, grid in sorted(entries):
        if any(near_clone(grid, previous) for _, _, previous in kept):
            continue
        kept.append((reg, skill, grid))
    return [(reg, skill) for reg, skill, _ in kept]


def producer_shortlist(candidates, total_current_seats, outside_count, *, seats=0):
    """Model invitations only. Never assigns a key, vote, reward or producer turn.

    Each input has a reviewed identity, track score in millionths, 90-day
    attester record, uptime in bps, hardware proof, bond multiple and review.
    Deployment eligibility and operator identities must be verified externally.
    """
    require(
        all(unsigned(n) for n in (total_current_seats, outside_count, seats))
        and outside_count <= total_current_seats,
        "invalid seats",
    )
    unique = {}
    for reg, skill, days, uptime, hardware, bond, cleared in candidates:
        require(
            isinstance(reg, Registration)
            and type(skill) is int
            and -SCALE <= skill <= SCALE
            and unsigned(days)
            and unsigned(uptime)
            and uptime <= BPS
            and unsigned(bond),
            "invalid history",
        )
        require(reg.owner not in unique, "duplicate beneficial owner")
        unique[reg.owner] = (reg, skill, days, uptime, hardware, bond, cleared)
    selected = []
    for reg, skill, days, uptime, hardware, bond, cleared in sorted(
        unique.values(), key=lambda record: (-record[1], -record[3], record[0].owner)
    ):
        new = len(selected) + 1
        if new > seats or (outside_count + new) * 3 >= total_current_seats + new:
            break
        if (
            days < 90
            or uptime < 9950
            or hardware is not True
            or bond < 10
            or cleared is not True
            or skill <= 0
        ):
            continue
        if any(reg.family == r.family or reg.jurisdiction == r.jurisdiction for r in selected):
            continue
        selected.append(reg)
    return [reg.owner for reg in selected]


def distributed_limits(entries, awards, *, verified, owner=1000, family=2000, jurisdiction=2500):
    """Stricter sensitivity, in bps of distributed units. Never redistributes.

    Unknown group assignments and infeasible caps withhold the award.
    'verified' records the outcome of independent external verification.
    This is an offline experiment, never a configured consensus allocation.
    """
    persons = {r.owner: r for r, _ in entries}
    require(len(persons) == len(entries) and set(awards) == set(persons), "invalid cohort")
    require(
        all(unsigned(v) for v in awards.values()) and sum(awards.values()) <= CAP, "invalid initial award"
    )
    limits = (("owner", owner), ("family", family), ("jurisdiction", jurisdiction))
    require(all(unsigned(cap) and 0 < cap < BPS for _, cap in limits), "invalid limit")
    zero = {key: 0 for key in sorted(persons)}
    if verified is not True:
        return zero
    groups = []
    for label, limit in limits:
        buckets = {}
        for who in sorted(persons):
            buckets.setdefault(getattr(persons[who], label), []).append(who)
        groups.append((limit, tuple(buckets.values())))
    result = {key: awards[key] for key in sorted(persons)}
    positive = {key for key, amount in awards.items() if amount}
    if len(positive) * owner < BPS:
        return zero
    if len(positive) * owner == BPS:
        # At the exact owner minimum every positive payment must be
        # identical. If one controller gets less, another must exceed the
        # cap. Pick the largest amount that increases no individual award.
        # Iterating proportional group cuts here loses feasible payments,
        # sometimes all of them at large base-unit scales.
        for limit, buckets in groups:
            if any(len(positive.intersection(ids)) * BPS > limit * len(positive) for ids in buckets):
                return zero
        equal = min(awards[key] for key in positive)
        return {key: equal if key in positive else 0 for key in result}
    if any(len(buckets) * limit < BPS for limit, buckets in groups):
        return zero
    amount = sum(result.values())

    def allowed(values, total):
        return all(
            sum(values[k] for k in ids) * BPS <= limit * total for limit, buckets in groups for ids in buckets
        )

    if allowed(result, amount):
        return result
    exact = exact_limits(persons, result, owner, family, jurisdiction)
    require(
        set(exact) == set(result)
        and all(unsigned(v) and v <= result[k] for k, v in exact.items())
        and allowed(exact, sum(exact.values())),
        "allocation check failed",
    )
    return {key: exact[key] for key in sorted(exact)}
