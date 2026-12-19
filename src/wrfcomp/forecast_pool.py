"""Offline deterministic comparison of TWO forecast products sharing ONE budget.

Paper only. Inputs are the results of previously closed and independently
verified competitions. This code neither authenticates those results nor
signs transactions. No state here can affect node balances or voting rights.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha3_256

from wrfcomp.forecast_pilot import (
    BPS,
    CAP,
    SCALE,
    Registration,
    canonical,
    digest,
    distributed_limits,
    partition,
    require,
    unsigned,
)

TIERS = (
    (0, 14400),
    (1000, 7200),
    (5000, 3600),
    (25000, 600),
    (100000, 120),
    (500000, 30),
    (1000000, 15),
    (5000000, 5),
    (10000000, 1),
)
PRODUCTS = ("station", "airports")


def payee(key):
    require(digest(key), "missing signing identity")
    return sha3_256(bytes.fromhex(key)).hexdigest()[:40]


@dataclass(frozen=True)
class Participant:
    group: Registration
    key: str

    def __post_init__(self):
        require(isinstance(self.group, Registration) and digest(self.key), "missing registration")


@dataclass(frozen=True)
class Candidate:
    # A sealed aggregate per controller and product. Station target exclusions
    # and earlier copied forecasts must already have been removed by the scorer.
    # The scoring key and groups are part of the closed result, even for
    # the very first block. The current registry can only remove eligibility.
    participant: Participant
    lane: str
    evidence: str
    weight: int
    # Optional ceiling in base units for this result over the ENTIRE period.
    # None retains the uncapped sensitivity, not approval to exceed native terms.
    limit: int | None = None

    def __post_init__(self):
        require(
            isinstance(self.participant, Participant)
            and digest(self.evidence)
            and self.lane in PRODUCTS
            and unsigned(self.weight)
            and 0 < self.weight <= SCALE
            and (self.limit is None or (unsigned(self.limit) and 0 < self.limit <= CAP)),
            "bad score",
        )

    @property
    def owner(self):
        return self.participant.group.owner


@dataclass(frozen=True)
class ClosedPeriod:
    genesis: str
    rules: str
    seal: str
    closed: int
    first: int
    last: int
    candidates: tuple[Candidate, ...]

    def __post_init__(self):
        require(all(digest(x) for x in (self.genesis, self.rules, self.seal)), "missing pins")
        require(
            all(unsigned(x) for x in (self.closed, self.first, self.last))
            and 0 < self.closed < self.first <= self.last,
            "invalid lifetime",
        )
        require(
            type(self.candidates) is tuple and all(isinstance(c, Candidate) for c in self.candidates),
            "invalid cohort",
        )
        require(
            len(self.candidates)
            == len({(c.owner, c.lane) for c in self.candidates})
            == len({c.evidence for c in self.candidates}),
            "reused evidence or owner entry",
        )


@dataclass(frozen=True)
class Terms:
    share: int  # basis points of total block capacity
    airport_part: int  # basis points of the forecast capacity
    mode: str
    groups_verified: bool = False
    only_at_close: bool = True

    def __post_init__(self):
        require(
            unsigned(self.share)
            and 500 <= self.share <= 6000
            and unsigned(self.airport_part)
            and 0 < self.airport_part < BPS,
            "bad allocation",
        )
        require(
            self.mode in ("distributed", "capacity")
            and type(self.groups_verified) is bool
            and type(self.only_at_close) is bool,
            "bad comparison",
        )


@dataclass(frozen=True)
class Economy:
    # Snapshot AFTER this height. The initial state stands for an empty block one.
    tip: int = 1
    minted: int = 0
    burned: int = 0
    held: int = 0
    reissued: int = 0
    held_tail: int = 0
    last_period: int = 0
    policy: str | None = None
    event: str | None = None
    season: tuple[str, str] | None = None
    used: frozenset[str] = frozenset()
    snapshot: tuple[Participant, ...] = ()
    paid: tuple[tuple[str, str, int], ...] = ()
    action: str | None = None

    def free(self):
        require(
            all(
                unsigned(v)
                for v in (
                    self.tip,
                    self.minted,
                    self.burned,
                    self.reissued,
                    self.held,
                    self.held_tail,
                    self.last_period,
                )
            ),
            "negative or oversized counters",
        )
        first = CAP - (self.minted - self.reissued) - (self.held - self.held_tail)
        reserve = self.burned - self.reissued - self.held_tail
        require(
            self.reissued <= self.burned <= self.minted
            and self.held_tail <= self.held
            and first >= 0
            and reserve >= 0,
            "inconsistent supply",
        )
        return first, reserve

    def budget(self, height):
        require(unsigned(height) and height == self.tip + 1, "replayed or skipped block")
        seconds = next(t for start, t in reversed(TIERS) if start <= height)
        first, tail = self.free()

        def rate(n):
            return n * 1_753_200 * seconds // (21_000_000 * 31_557_600)

        # Separate floors match the existing allowance calculation.
        return rate(first), rate(tail)


@dataclass(frozen=True)
class Result:
    capacity: int
    stations: int  # observation payments, excludes both forecast products
    producer: int
    attesters: int
    held: int  # new node hold only
    payments: tuple[tuple[str, str, int], ...]
    unused: int
    digest: str
    blocked: tuple[str, ...] = ()

    def paid(self, lane):
        require(lane in PRODUCTS, "unknown product")
        return sum(v for _, label, v in self.payments if label == lane)

    @property
    def minted(self):
        return self.stations + self.producer + self.attesters + sum(v for _, _, v in self.payments)

    def by_wallet(self):
        out = {}
        for account, _, amount in self.payments:
            out[account] = out.get(account, 0) + amount
        return out


def _allocation(candidates, registry, pool, terms, blocked, prior):
    """Split once, cap common control globally, and never redirect unused units."""
    if not terms.groups_verified or not pool:
        return ()
    airport = pool * terms.airport_part // BPS
    budgets = {"station": pool - airport, "airports": airport}
    totals = {kind: sum(c.weight for c in candidates if c.lane == kind) for kind in PRODUCTS}
    weights = {(c.owner, c.lane): Fraction(budgets[c.lane] * c.weight, totals[c.lane]) for c in candidates}
    paid = {(account, lane): n for account, lane, n in prior}
    for c in candidates:
        if c.limit is not None:
            remaining = c.limit - paid.get((payee(c.participant.key), c.lane), 0)
            require(remaining >= 0, "credit exceeds sealed limit")
            weights[c.owner, c.lane] = min(weights[c.owner, c.lane], Fraction(remaining))
    owners = sorted({c.owner for c in candidates})
    raw = {who: sum(weights.get((who, k), Fraction(0)) for k in PRODUCTS) for who in owners}
    gross = raw.copy()
    for field, bps in [("owner", 1000), ("family", 2000), ("jurisdiction", 2500)]:
        groups = {}
        for who in owners:
            groups.setdefault(getattr(registry[who].group, field), []).append(who)
        limit = pool * bps // BPS
        for ids in groups.values():
            subtotal = sum(gross[who] for who in ids)
            if subtotal > limit:
                for who in ids:
                    gross[who] *= Fraction(limit, subtotal)
    # Round down per product. No reallocation from a disallowed account.
    lanes = {}
    for (who, k), value in weights.items():
        lanes[who, k] = int(value * gross[who] / raw[who]) if raw[who] and who not in blocked else 0
    combined = {who: sum(lanes.get((who, k), 0) for k in PRODUCTS) for who in owners}
    if terms.mode == "distributed":
        combined = distributed_limits(
            [(registry[who].group, 1) for who in owners], combined, verified=terms.groups_verified
        )
    payments = []
    for who, award in sorted(combined.items()):
        if not award:
            continue
        forecast = lanes.get((who, "station"), 0)
        grid = lanes.get((who, "airports"), 0)
        # Decreases only. Largest-remainder ties go to the station product.
        a = (2 * forecast * award + forecast + grid) // (2 * (forecast + grid))
        require(0 <= a <= forecast and 0 <= award - a <= grid, "cross-product credit")
        for kind, v in zip(PRODUCTS, (a, award - a), strict=True):
            if v:
                payments.append((payee(registry[who].key), kind, v))
    for kind, n in budgets.items():
        require(sum(v for _, k, v in payments if k == kind) <= n, "product exceeded its allocation")
    return tuple(payments)


def credit(
    before: Economy,
    height: int,
    period: ClosedPeriod,
    registry: Mapping[str, Participant],
    terms: Terms,
    *,
    station_paid=0,
    eligible_votes=0,
    new_hold=0,
    redeem=0,
    release=0,
    burn=0,
    blocked=frozenset(),
):
    """One deterministic transition, including expiration and mixed-lane caps.

    Compare one settlement block against a fixed, non-overlapping schedule
    using the last closed period. A later block never receives earlier unused
    authorization. The second comparison is an unapproved scenario only.
    """
    require(isinstance(period, ClosedPeriod) and isinstance(terms, Terms), "missing policy")
    _check_snapshot(before)
    require(
        all(unsigned(v) for v in (station_paid, eligible_votes, new_hold, redeem, release, burn))
        and redeem + release <= before.held
        and burn <= before.minted - before.burned,
        "invalid hold or burn",
    )
    require(
        all(isinstance(p, Participant) and p.group.owner == who for who, p in registry.items())
        and len({payee(p.key) for p in registry.values()}) == len(registry),
        "ambiguous owner or account",
    )
    cohort = tuple(sorted(period.candidates, key=lambda c: (c.owner, c.lane)))
    frozen = {}
    for candidate in cohort:
        require(
            frozen.setdefault(candidate.owner, candidate.participant) == candidate.participant,
            "conflicting scoring identities across products",
        )
    snapshot = tuple(frozen.values())
    require(len({payee(p.key) for p in snapshot}) == len(snapshot), "ambiguous scoring account")
    same_period = before.policy is not None and before.last_period == period.last
    if same_period:
        require(before.snapshot == snapshot, "changed candidate cohort")
    active = period.first <= height <= period.last and (not terms.only_at_close or height == period.first)
    # A period may have been recorded before its first payable block.
    # Resolve membership at every payment. A missing snapshot is not
    # evidence of individual disqualifications. The caller must resolve
    # missing inputs before recording this offline comparison.
    if frozen and (not same_period or active):
        require(bool(registry), "missing current registry")
    require(
        type(blocked) is frozenset and blocked <= registry.keys() | frozen.keys(), "unknown blocked owner"
    )
    # Late registration must not affect a settled roster. A removed or
    # rotated member must neither redirect a credit nor retain the old one.
    blocked = (blocked & frozen.keys()) | {who for who, p in frozen.items() if registry.get(who) != p}
    season = (period.genesis, period.rules)
    require(before.season in (None, season) and period.closed < height, "wrong season or future result")
    policy = canonical(
        "forecast-products-v1",
        dict(
            season=season,
            seal=period.seal,
            closed=period.closed,
            first=period.first,
            last=period.last,
            terms=vars(terms),
            scores=[
                dict(owner=c.owner, lane=c.lane, weight=c.weight, evidence=c.evidence, limit=c.limit)
                for c in cohort
            ],
            registry={k: [p.key, vars(p.group)] for k, p in frozen.items()},
        ),
    )
    used = before.used
    if policy != before.policy:
        pins = {period.seal, *(c.evidence for c in cohort)}
        require(
            period.first > before.last_period
            and period.closed >= before.last_period
            and len(pins) == len(cohort) + 1
            and pins.isdisjoint(used),
            "overlap, edited or reused evidence",
        )
        used = used.union(pins)
    first, tail = before.budget(height)
    total = first + tail
    station, forecast, attester, producer, node = partition(total, terms.share)
    require(station_paid <= station and new_hold <= node, "role budget exceeded")
    denominator = station + forecast
    a = attester * station_paid // denominator if denominator and eligible_votes else 0
    p = producer * station_paid // denominator if denominator else 0
    prior = before.paid if before.policy == policy else ()
    payments = _allocation(cohort, frozen, forecast, terms, blocked, prior) if active else ()
    paid = _accumulate(prior, payments)
    limits = {(payee(c.participant.key), c.lane): c.limit for c in cohort}
    for account, lane, amount in paid:
        limit = limits[account, lane]
        require(limit is None or amount <= limit, "excess cumulative payment")
    minted = station_paid + a + p + sum(n for _, _, n in payments)
    unused = total - minted - new_hold
    require(unused >= 0, "excess allocation")
    draft = Result(total, station_paid, p, a, new_hold, payments, unused, "", tuple(sorted(blocked)))
    action = _receipt(before, policy, height, draft, redeem, release, burn)
    outstanding = before.held + new_hold - redeem - release
    redeemed_tail = min(before.held_tail, redeem)
    spent_tail = min(minted, tail)
    held_tail = min(outstanding, before.held_tail - redeemed_tail + min(new_hold, tail - spent_tail))
    after = Economy(
        height,
        before.minted + minted + redeem,
        before.burned + burn,
        outstanding,
        before.reissued + spent_tail + redeemed_tail,
        held_tail,
        period.last,
        policy,
        None,
        season,
        used,
        snapshot,
        paid,
        action,
    )
    event = _event(after)
    after = replace(after, event=event)
    row = replace(draft, digest=event)
    verify_transition(before, after, row, new_hold=new_hold, redeem=redeem, release=release, burn=burn)
    return after, row


def _accumulate(prior, payments):
    totals = {(wallet, lane): n for wallet, lane, n in prior}
    for wallet, lane, n in payments:
        require(lane in PRODUCTS and unsigned(n) and n > 0, "invalid award")
        totals[wallet, lane] = totals.get((wallet, lane), 0) + n
    return tuple((wallet, lane, amount) for (wallet, lane), amount in sorted(totals.items()))


def _event(state):
    """Tie the result to every carried eligibility and accounting field.

    Use a separately retained event digest when comparing independent replays.
    Recomputing a digest cannot establish authenticity on its own.
    """
    return canonical(
        "forecast-distribution-state-v2",
        dict(
            action=state.action,
            tip=state.tip,
            supply=[state.minted, state.burned, state.held, state.reissued, state.held_tail],
            policy=state.policy,
            season=state.season,
            end=state.last_period,
            used=sorted(state.used),
            cohort=[(p.key, vars(p.group)) for p in state.snapshot],
            paid=state.paid,
        ),
    )


def _check_snapshot(state):
    if state.policy is None:
        require(
            state.event is None
            and state.action is None
            and state.season is None
            and state.last_period == 0
            and not state.snapshot
            and not state.paid
            and not state.used,
            "missing settlement commitment",
        )
    else:
        require(
            digest(state.policy) and digest(state.action) and state.event == _event(state),
            "changed settlement state",
        )


def _receipt(before, policy, height, row, redeem, release, burn):
    first, tail = before.budget(height)
    return canonical(
        "forecast-distribution-comparison-v1",
        dict(
            policy=policy,
            previous=before.event,
            height=height,
            opening=[before.minted, before.burned, before.held, before.reissued, before.held_tail],
            source=[first, tail],
            stations=row.stations,
            producer=row.producer,
            attesters=row.attesters,
            held=row.held,
            redeem=redeem,
            release=release,
            burn=burn,
            blocked=row.blocked,
            payments=row.payments,
            unused=row.unused,
        ),
    )


def verify_transition(before, after, row, *, new_hold=0, redeem=0, release=0, burn=0):
    """Reconcile two supply snapshots against the event, without deriving one from the other.

    Redeem the earlier tail holds first. New holds consume remaining tail
    allowance first. Then release outstanding first-funded holds first. A
    release may consume part of a new first-funded hold in the same batch,
    consistent with the native aggregate clamp. Neither a release nor a
    burn increases this block's spending capacity.
    """
    _check_snapshot(before)
    _check_snapshot(after)
    opening = before.free()
    closing = after.free()
    base, tail = before.budget(after.tip)
    require(
        all(
            unsigned(v)
            for v in (
                burn,
                redeem,
                release,
                new_hold,
                row.capacity,
                row.unused,
                row.stations,
                row.producer,
                row.attesters,
                row.held,
            )
        )
        and burn <= before.minted - before.burned
        and redeem + release <= before.held,
        "invalid event",
    )
    require(
        digest(after.policy)
        and after.event == row.digest
        and after.action == _receipt(before, after.policy, after.tip, row, redeem, release, burn)
        and after.paid == _accumulate(before.paid if before.policy == after.policy else (), row.payments)
        and row.capacity == base + tail
        and row.unused + row.minted + row.held == row.capacity
        and row.held == new_hold,
        "event mismatch",
    )
    require(
        after.minted - before.minted == row.minted + redeem
        and after.burned - before.burned == burn
        and after.held - before.held == new_hold - redeem - release,
        "supply delta",
    )
    redeemed_tail = min(before.held_tail, redeem)
    tail_paid = min(row.minted, tail)
    tail_hold = min(new_hold, tail - tail_paid)
    first_hold = before.held - before.held_tail - (redeem - redeemed_tail) + new_hold - tail_hold
    first_release = min(first_hold, release)
    tail_release = release - first_release
    require(
        after.reissued - before.reissued == redeemed_tail + tail_paid
        and after.held_tail - before.held_tail == tail_hold - tail_release - redeemed_tail,
        "recycling delta",
    )
    require(
        closing[0] - opening[0] == first_release - (row.minted - tail_paid) - (new_hold - tail_hold)
        and closing[1] - opening[1] == burn + tail_release - tail_paid - tail_hold,
        "headroom delta",
    )
