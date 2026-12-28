"""Offline 111 comparison after independently verified forecast grading.

No network, transaction, or authority to mint. Inputs are sealed scorer outputs,
including a stable pre-expiry intent, signed skill in millionths and the station
award ceiling if applicable. Their authenticity is an external prerequisite.
"""

from dataclasses import asdict, dataclass, replace

from .forecast_pilot import SCALE, canonical, digest, pooled_skill, require, unsigned
from .forecast_pool import TIERS, Candidate, ClosedPeriod, Economy, Terms, _event, credit, verify_transition


class Clock(Economy):
    """Offline comparison with a fixed consensus parameter, never a host timer."""

    def budget(self, height):
        require(unsigned(height) and height == self.tip + 1, "replayed or skipped block")
        seconds = min(77, next(s for start, s in reversed(TIERS) if height >= start))
        return tuple(n * seconds // 378_000_000 for n in self.free())


@dataclass(frozen=True)
class Grade:
    candidate: Candidate
    intent: str  # unique pre-registered opportunity, stable across all truth revisions
    frozen: int
    cutoff: int
    target: int
    observed: int
    graded: int
    truth: str
    skill: int  # signed result for THIS forecast, separate from prior qualification
    disputed: bool = False


def windows(history, issue_hour):
    """One preselected airport model, lead and benchmark. Never pass station results.

    Each verified issue supplies five (matched count, forecast absolute error sum,
    rolling-control absolute error sum) triples on the identical observation mask.
    Record missed opportunities and voids separately. A score never grants payment.
    """
    require(type(issue_hour) is int and issue_hour in (0, 12), "wrong airport cycle")
    last, valid = -1, []
    for issue, losses in history:
        require(
            unsigned(issue) and issue > last and issue % 86400 == issue_hour * 3600, "mixed or repeated issue"
        )
        pooled_skill([losses])
        valid.append(losses)
        last = issue
    return {n: pooled_skill(valid[-n:]) if len(valid) >= n else None for n in (30, 60)}


def settle(state, now, genesis, rules, grades, registry, terms):
    """Compare a single batch in the first modeled block following verified closure.

    The verifier supplies the complete cohort and canonical block time. Missing
    observations, disputes and unresolved control withhold settlement. Replay
    consumes every intent, even losses, so a later grade cannot turn it into a win.
    """
    require(
        type(state) is Clock and unsigned(now) and grades and digest(genesis) and digest(rules),
        "missing clock or grades",
    )
    require(type(terms) is Terms and terms.only_at_close and terms.groups_verified, "unverified or recurring")
    require(type(grades) is tuple and all(type(g) is Grade for g in grades), "bad grades")
    ordered = sorted(grades, key=lambda g: g.intent if digest(g.intent) else "")
    used, candidates, submitted = set(), [], set()
    for g in ordered:
        c = g.candidate
        require(type(c) is Candidate and registry.get(c.owner) == c.participant, "owner changed")
        require(digest(g.intent) and digest(g.truth) and g.disputed is False, "unresolved observation")
        require(
            all(unsigned(t) for t in (g.frozen, g.cutoff, g.target, g.observed, g.graded))
            and g.frozen < g.cutoff < g.target <= g.observed <= g.graded <= now,
            "early or invalid grade",
        )
        if c.lane == "airports":
            require(g.observed >= g.target + 1800, "airport truth before collection window")
        require(type(g.skill) is int and -SCALE <= g.skill <= SCALE, "bad accuracy")
        require(g.intent not in used and (c.owner, c.lane) not in submitted, "duplicate submission")
        require(c.evidence != g.intent and c.evidence not in used, "reused score evidence")
        used.update((c.evidence, g.intent))
        submitted.add((c.owner, c.lane))
        if g.skill > 0:
            candidates.append(replace(c, weight=g.skill, evidence=g.intent))
    # A single station bucket in this comparison. The scorer fixes the per-winner
    # ceilings before combining the two products for concentration checks.
    station = [c.limit for c in candidates if c.lane == "station"]
    require(None not in station and sum(station) <= 200_000_000, "missing or excessive station limits")
    require(used.isdisjoint(state.used), "expired forecast already settled")
    policy = canonical("111-expiry-77-v1", [rules, 77])
    seal = canonical("verified-closure-v1", [genesis, policy, now, [asdict(g) for g in ordered]])
    height = state.tip + 1
    period = ClosedPeriod(genesis, policy, seal, state.tip, height, height, tuple(candidates))
    after, row = credit(state, height, period, registry, terms)
    updated = replace(Clock(**vars(after)), used=after.used.union(used))
    event = _event(updated)
    updated, row = replace(updated, event=event), replace(row, digest=event)
    verify_transition(state, updated, row)
    return updated, row
