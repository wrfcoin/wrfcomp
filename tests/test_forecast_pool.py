"""Paper-only settlement, independent of devices, chains, clock and wallet."""

from dataclasses import replace
from hashlib import sha256
from random import Random

import pytest

from wrfcomp.forecast_pilot import CAP, Registration, partition
from wrfcomp.forecast_pool import Candidate, ClosedPeriod, Economy, Participant, Terms, credit, payee

COIN = 100_000_000


def pin(v):
    return sha256(str(v).encode()).hexdigest()


def setup(n=10, family=None, jurisdiction=None):
    registry = {}
    candidates = []
    for i in range(n):
        reg = Registration(
            pin(("owner", i)),
            pin(("method", i)),
            1,
            pin(("family", family if family is not None else i // 2)),
            pin(("region", jurisdiction if jurisdiction is not None else i // 2)),
        )
        person = Participant(reg, pin(("key", i)))
        registry[reg.owner] = person
        for lane in ("station", "airports"):
            candidates.append(Candidate(person, lane, pin((lane, i)), 43000))
    return registry, tuple(candidates)


def period(awards, **kwargs):
    original = ClosedPeriod(pin(1), pin(2), pin(3), 1, 2, 1121, awards)
    return replace(original, **kwargs)


def terms(**kwargs):
    return replace(Terms(500, 5000, "capacity", True, False), **kwargs)


def pay(awards, reg, *, config=None, state=None, height=2, **kwargs):
    return credit(state or Economy(), height, period(awards), reg, config or terms(), **kwargs)


def test_base_headroom_and_mixed_results():
    reg, awards = setup()
    before = Economy()
    assert before.free() == (CAP, 0)
    next_state, result = pay(awards, reg)
    assert result.capacity == 800 * COIN
    assert result.stations == result.producer == result.attesters == 0
    assert result.paid("station") == result.paid("airports") == 20 * COIN
    assert next_state.minted == 40 * COIN
    assert result.unused == 760 * COIN
    assert result.by_wallet()[payee(next(iter(reg.values())).key)] == 4 * COIN
    assert sum(next_state.free()) == CAP - 40 * COIN
    assert before.minted == 0


def test_one_payment_per_owner_across_both_products_and_unknown_accounts():
    reg, awards = setup(1)
    _, result = pay(awards, reg)
    assert result.paid("station") + result.paid("airports") == 4 * COIN
    assert len(result.by_wallet()) == 1
    assert not pay(awards, reg, config=terms(mode="distributed"))[1].by_wallet()
    assert not pay(awards, reg, config=terms(groups_verified=False))[1].by_wallet()
    assert not pay(awards, reg, config=terms(), blocked=frozenset(reg))[1].by_wallet()
    with pytest.raises(ValueError):
        pay(awards, {})
    with pytest.raises(ValueError):
        pay(awards + (awards[0],), reg)
    with pytest.raises(ValueError):
        pay(awards + (replace(awards[0], evidence=pin("other")),), reg)
    with pytest.raises(ValueError):
        pay((awards[0], replace(awards[1], evidence=awards[0].evidence)), reg)
    with pytest.raises(ValueError):
        pay(awards, reg, config=terms(share=499))
    with pytest.raises(ValueError):
        pay(awards, reg, config=terms(share=6001))


def test_groups_and_registry_cross_products():
    for label, limit in [("family", 8), ("jurisdiction", 10)]:
        reg, awards = setup(**{label: 1})
        _, row = pay(awards, reg)
        assert sum(row.by_wallet().values()) == limit * COIN
        assert not pay(awards, reg, config=terms(mode="distributed"))[1].by_wallet()
    reg, awards = setup()
    first, second = list(reg)[:2]
    reg[first] = replace(reg[first], key=reg[second].key)
    with pytest.raises(ValueError):
        pay(awards, reg)


def test_inactive_periods_do_not_carry_over_and_replaying_one_height_is_refused():
    reg, awards = setup()
    state, paid = pay(awards, reg)
    with pytest.raises(ValueError):
        pay(awards, reg, state=state)
    with pytest.raises(ValueError):
        pay(awards, reg, state=state, height=4)
    with pytest.raises(ValueError):
        credit(state, 3, period(awards, seal=pin(77)), reg, terms())
    with pytest.raises(ValueError):
        pay(awards, reg, config=terms(share=600), state=state, height=3)
    later, row = credit(state, 3, period(awards), reg, terms())
    assert 0 < sum(row.by_wallet().values()) <= 40 * COIN
    assert paid.digest != row.digest
    assert not pay(
        awards,
        reg,
        config=terms(only_at_close=True),
        height=3,
        state=pay(awards, reg, config=terms(only_at_close=True))[0],
    )[1].by_wallet()
    empty = ClosedPeriod(pin(1), pin(2), pin(3), 1, 2, 2, awards)
    done, _ = credit(Economy(), 2, empty, reg, terms())
    assert not credit(done, 3, empty, reg, terms())[1].by_wallet()
    assert later.free()[1] == 0


def test_idle_lane_does_not_take_other_lane_capacity_or_scale_producer_pay():
    reg, awards = setup()
    airports = tuple(row for row in awards if row.lane == "airports")
    for share in (500, 6000):
        _, row = pay(airports, reg, config=terms(share=share), station_paid=56 * COIN, eligible_votes=1)
        assert row.paid("airports") == 800 * COIN * share // 20000
        assert row.paid("station") == 0
        assert row.producer == 8 * COIN and row.attesters == 12 * COIN
        assert row.minted + row.held + row.unused == row.capacity
    with pytest.raises(ValueError):
        pay(awards, reg, config=terms(share=6000), station_paid=80 * COIN + 1)


def test_supply_rounding_tail_holds_and_past_burn_are_conserved():
    reg, awards = setup()
    initial = Economy(minted=CAP - 26249, burned=26249)
    assert initial.budget(2) == (0, 0)
    prior = Economy(minted=CAP, burned=21_000 * COIN)
    state, row = pay(awards, reg, state=prior, new_hold=1_000_000)
    assert 0 < row.minted and state.reissued == row.minted and state.held_tail == row.held
    assert state.minted - state.burned + state.held + sum(state.free()) == CAP
    after, release = credit(state, 3, period(awards), reg, terms(), redeem=700_000, release=300_000)
    assert after.held == 0 and after.held_tail == 0
    assert after.reissued == state.reissued + release.minted + 700_000
    assert after.minted - after.burned + sum(after.free()) == CAP
    with pytest.raises(ValueError):
        pay(awards, reg, redeem=1)
    with pytest.raises(ValueError):
        pay(awards, reg, new_hold=41 * COIN)


def test_permutation_and_randomized_conservation():
    rng = Random(888)
    for _ in range(80):
        reg, awards = setup(rng.randint(1, 25))
        awards = tuple(replace(v, weight=rng.randrange(1, 1000001)) for v in awards)
        share = rng.randint(500, 6000)
        budget = 800 * COIN
        station, fcst, _, _, node = partition(budget, share)
        config = terms(
            share=share, airport_part=rng.randint(1, 9999), mode=rng.choice(["capacity", "distributed"])
        )
        options = dict(
            config=config,
            station_paid=rng.randint(0, station),
            new_hold=rng.randint(0, node),
            eligible_votes=rng.randint(0, 3),
        )
        result = pay(awards, reg, **options)
        assert result == pay(tuple(reversed(awards)), dict(reversed(list(reg.items()))), **options)
        nxt, row = result
        assert row.minted + row.held + row.unused == budget
        assert sum(nxt.free()) + nxt.minted + nxt.held == CAP
        paid = sum(row.by_wallet().values())
        assert paid <= fcst
        denominator = paid if config.mode == "distributed" else fcst
        assert all(a * 10 <= denominator for a in row.by_wallet().values())


@pytest.mark.parametrize("limit", [500, 6000])
def test_exact_owner_cap_preserves_maximum_feasible_equal_share_at_both_scales(limit):
    reg, awards = setup()
    # Three winners in the station pilot and ten in airports. Exactly ten
    # independent controllers at 10% each leaves a single feasible ratio.
    allowed = list(reg)[:3]
    subset = tuple(c for c in awards if c.lane == "airports" or c.owner in allowed)
    start = Economy(tip=24999)
    rules = terms(share=limit)
    active = period(subset, closed=24999, first=25000, last=25559)
    _, gross = credit(start, 25000, active, reg, rules)
    _, strict = credit(start, 25000, active, reg, replace(rules, mode="distributed"))
    assert len(gross.by_wallet()) == 10 and min(gross.by_wallet().values()) > 0
    assert len(strict.by_wallet()) == 10
    assert set(strict.by_wallet().values()) == {min(gross.by_wallet().values())}


def test_ten_independent_controllers_in_conflicting_groups_cannot_meet_all_caps():
    reg, awards = setup()
    owner = list(reg)[-1]
    same_family = reg[next(iter(reg))].group.family
    reg[owner] = replace(reg[owner], group=replace(reg[owner].group, family=same_family))
    assert not pay(awards, reg, config=terms(mode="distributed"))[1].by_wallet()


def test_unrelated_registry_growth_never_interrupts_a_closed_competition():
    reg, awards = setup()
    active = period(awards)
    extended, _ = setup(11)
    for close in [True, False]:
        cfg = terms(only_at_close=close)
        first, _ = credit(Economy(), 2, active, reg, cfg)
        basic = credit(first, 3, active, reg, cfg)
        assert credit(first, 3, active, extended, cfg) == basic
        assert bool(basic[1].payments) is (not close)


def test_rotation_or_removal_holds_the_affected_credit_without_redirecting_it():
    reg, awards = setup()
    first, _ = pay(awards, reg)
    owner = next(iter(reg))
    current = dict(reg)
    old = payee(reg[owner].key)
    current[owner] = replace(reg[owner], key=pin("new"))
    next_key = payee(current[owner].key)
    for changed in [current, {k: p for k, p in reg.items() if k != owner}]:
        after, row = pay(awards, changed, height=3, state=first)
        assert len(row.by_wallet()) == 9
        assert old not in row.by_wallet() and next_key not in row.by_wallet()
        assert after.tip == 3
        assert row.unused > 0


def test_independent_deltas_and_order_of_mixed_hold_redemption():
    from wrfcomp.forecast_pool import verify_transition

    reg, awards = setup()
    initial = Economy(minted=CAP // 2, burned=CAP // 4, held=15000, held_tail=7000)
    draws = dict(new_hold=3000, redeem=5000, release=6000, burn=2000)
    after, row = pay(awards, reg, state=initial, **draws)
    # Redeem tail first, add new authorization, then release first-funded
    # capacity first. One simultaneous transition, not two reorderable ones.
    assert after.held == 7000 and after.held_tail == 5000
    verify_transition(initial, after, row, **draws)
    for name in ["held", "held_tail", "burned", "minted", "reissued", "tip"]:
        altered = replace(after, **{name: getattr(after, name) + 1})
        with pytest.raises(ValueError):
            verify_transition(initial, altered, row, **draws)
    for name in ["producer", "stations", "held", "capacity", "unused"]:
        with pytest.raises(ValueError):
            verify_transition(initial, after, replace(row, **{name: getattr(row, name) + 1}), **draws)


def test_feasible_overlapping_groups_dont_vanish_at_large_scales():
    from wrfcomp.forecast_pilot import distributed_limits

    # Each group has two owners apart from one three-owner group. Ten
    # controllers can share equally even without the eleventh.
    reg, _ = setup(11)
    owners = list(reg)
    members = [
        (replace(reg[who].group, family=pin(("new", min(i // 2, 4)))), 1) for i, who in enumerate(owners)
    ]
    offers = {who: (10**12 if i < 7 else 10**8) for i, who in enumerate(owners)}
    result = distributed_limits(members, offers, verified=True)
    assert sum(result.values()) >= 10 * 10**8
    assert result == distributed_limits(members[::-1], dict(reversed(list(offers.items()))), verified=True)


def test_against_brute_force_permitted_cohorts_including_indivisible_remainders():
    from itertools import product

    from wrfcomp.forecast_pilot import distributed_limits

    rng = Random(1105)
    nonempty = 0
    for _ in range(250):
        n = rng.randint(3, 6)
        groups, _ = setup(n)
        rows = [
            (
                replace(
                    p.group, family=pin(("m", rng.randrange(4))), jurisdiction=pin(("j", rng.randrange(4)))
                ),
                1,
            )
            for p in groups.values()
        ]
        values = [rng.randrange(4) for _ in rows]
        offers = {group.owner: v for (group, _), v in zip(rows, values, strict=True)}
        caps = {
            key: rng.choice([2500, 3000, 3333, 3334, 4000, 5000, 6000, 7500])
            for key in ("owner", "family", "jurisdiction")
        }
        actual = distributed_limits(rows, offers, verified=True, **caps)

        def valid(candidate, rows=rows, caps=caps):
            total = sum(candidate)
            for attribute, cap in caps.items():
                sums = {}
                for (reg, _), value in zip(rows, candidate, strict=True):
                    key = getattr(reg, attribute)
                    sums[key] = sums.get(key, 0) + value
                if max(sums.values()) * 10000 > cap * total:
                    return False
            return True

        best = max(sum(c) for c in product(*(range(x + 1) for x in values)) if valid(c))
        nonempty += best > 0
        assert sum(actual.values()) == best
        assert valid([actual[reg.owner] for reg, _ in rows])
    assert nonempty > 25


def test_feasible_at_currency_scale_and_no_award_on_unverified_inputs():
    from wrfcomp.forecast_pilot import distributed_limits

    rng = Random(3458)
    for _ in range(100):
        reg, _ = setup(rng.randint(11, 36))
        members = [(person.group, 1) for person in reg.values()]
        offers = {r.owner: rng.randrange(1000, 10**12) for r, _ in members}
        result = distributed_limits(members, offers, verified=True)
        # A constant equal payment to every member is always feasible here.
        assert sum(result.values()) >= len(members) * min(offers.values())
        assert all(result[k] <= offers[k] for k in result)
        assert not sum(distributed_limits(members, offers, verified=False).values())
    with pytest.raises(ValueError):
        distributed_limits(members, dict.fromkeys(offers, CAP), verified=True)


@pytest.mark.parametrize("change", ["key", "family", "jurisdiction", "method"])
def test_first_payment_uses_the_competition_snapshot_even_before_any_credit(change):
    registered, offers = setup()
    original = period(offers)
    owner = next(iter(registered))
    person = registered[owner]
    if change == "key":
        rotated = replace(person, key=pin("replacement"))
    else:
        rotated = replace(person, group=replace(person.group, **{change: pin("replacement")}))
    changed = dict(registered)
    changed[owner] = rotated
    paid = credit(Economy(), 2, original, changed, terms())[1].by_wallet()
    assert payee(person.key) not in paid and payee(rotated.key) not in paid
    unaffected = credit(Economy(), 2, original, registered, terms())[1].by_wallet()
    del unaffected[payee(person.key)]
    assert paid == unaffected


@pytest.mark.parametrize("change", ["recipient", "product", "role", "policy", "parent", "order"])
def test_transition_rechecks_the_exact_recipient_and_event(change):
    from wrfcomp.forecast_pool import verify_transition

    registered, offers = setup()
    before = Economy()
    after, row = pay(offers, registered, station_paid=COIN, eligible_votes=2)
    (who, lane, amount), *rest = row.payments
    if change == "recipient":
        row = replace(row, payments=((pin("other")[:40], lane, amount), *rest))
    elif change == "product":
        row = replace(row, payments=((who, "airports", amount), *rest))
    elif change == "role":
        row = replace(row, producer=row.producer + 1, stations=row.stations - 1)
    elif change == "policy":
        after = replace(after, policy=pin("changed"))
    elif change == "parent":
        before = replace(before, event=pin("different prior event"))
    elif change == "order":
        row = replace(row, payments=tuple(reversed(row.payments)))
    with pytest.raises(ValueError):
        verify_transition(before, after, row)


def test_competing_scoring_accounts_for_one_owner_or_reused_accounts_are_refused():
    registered, offers = setup()
    first = offers[0].participant
    for offset, target in ((1, pin("different")), (2, first.key)):
        rows = list(offers)
        rows[offset] = replace(rows[offset], participant=replace(rows[offset].participant, key=target))
        if offset == 2:
            rows[3] = replace(rows[3], participant=rows[2].participant)
        with pytest.raises(ValueError):
            pay(tuple(rows), registered)
    with pytest.raises(ValueError):
        Candidate(first.group.owner, "station", pin(101), 1000)


def test_removing_one_participant_before_first_credit_does_not_freeze_the_others():
    registered, offers = setup()
    dropped = next(iter(registered))
    eligible = pay(offers, registered)[1].by_wallet()
    del eligible[payee(registered.pop(dropped).key)]
    assert pay(offers, registered)[1].by_wallet() == eligible


def test_capped_station_amount_is_an_entire_period_limit_even_with_airport_income():
    reg, rows = setup()
    offers = tuple(replace(c, limit=1001 if c.lane == "station" else None) for c in rows)
    period_a = period(offers, last=3)
    first, row1 = credit(Economy(), 2, period_a, reg, terms())
    assert row1.paid("station") == 10010
    assert row1.paid("airports") == 20 * COIN
    second, row2 = credit(first, 3, period_a, reg, terms())
    assert row2.paid("station") == 0 and row2.paid("airports") > 0
    assert second.minted < first.minted + row1.minted
    assert credit(first, 3, period_a, reg, terms()) == (second, row2)
    assert credit(second, 4, period_a, reg, terms())[1].payments == ()
    with pytest.raises(ValueError):
        credit(first, 3, period(tuple(replace(c, limit=None) for c in offers), last=3), reg, terms())
    with pytest.raises(ValueError):
        credit(second, 4, period(offers, closed=3, first=4, last=5, seal=pin("new")), reg, terms())
    fresh = tuple(replace(c, evidence=pin(("new", c.evidence))) for c in offers)
    q = period(fresh, closed=3, first=4, last=5, seal=pin("new"))
    assert credit(second, 4, q, reg, terms())[1].paid("station") == 10010


@pytest.mark.parametrize("bad", [0, -1, True, 0.5, CAP + 1])
def test_trial_limits_require_integer_base_units(bad):
    _, offers = setup()
    with pytest.raises(ValueError):
        replace(offers[0], limit=bad)


def test_mixed_capped_cohort_obeys_actual_distribution_limits_and_receipt():
    from wrfcomp.forecast_pool import verify_transition

    reg, offers = setup()
    shortened = tuple(replace(c, limit=50000) if c.owner == offers[0].owner else c for c in offers)
    cfg = terms(mode="distributed")
    first, row = pay(shortened, reg, config=cfg)
    assert set(row.by_wallet().values()) == {100000}
    assert len(row.by_wallet()) == 10
    # No other wallet may take the missing tenth on the next block.
    assert pay(shortened, reg, config=cfg, state=first, height=3)[1].payments == ()
    with pytest.raises(ValueError):
        verify_transition(Economy(), replace(first, paid=()), row)
    with pytest.raises(ValueError):
        pay(shortened, reg, config=cfg, state=replace(first, paid=()), height=3)


def test_station_cap_spans_many_blocks_without_a_second_entitlement():
    reg, offers = setup()
    cases = tuple(replace(c, limit=2 * COIN + 23) for c in offers)
    first, row = pay(cases, reg)
    assert row.paid("station") == 20 * COIN
    assert row.paid("airports") == 20 * COIN
    second, row = pay(cases, reg, state=first, height=3)
    assert row.paid("station") == row.paid("airports") == 230
    assert not pay(cases, reg, state=second, height=4)[1].payments


def test_independent_digest_detects_partial_restore_of_scoring_history():
    registry, offers = setup()
    first, _ = pay(offers, registry)
    for change in [
        dict(used=frozenset()),
        dict(policy=None),
        dict(last_period=0),
        dict(season=None),
        dict(event=pin("other")),
        dict(snapshot=first.snapshot[:-1]),
        dict(paid=first.paid[1:]),
        dict(action=pin("event from another branch")),
        dict(burned=10),
    ]:
        with pytest.raises(ValueError):
            pay(offers, registry, state=replace(first, **change), height=3)
    assert pay(offers, registry, state=first, height=3)[1].paid("station") > 0


def test_several_random_periods_never_pay_above_skilled_limits():
    rng = Random(20261219)
    for _ in range(25):
        reg, rows = setup(rng.randrange(8, 16))
        offers = tuple(replace(c, limit=rng.randint(1, 9 * COIN)) for c in rows)
        cfg = terms(share=rng.randint(500, 6000), mode=rng.choice(["capacity", "distributed"]))
        now = Economy()
        ledger = {}
        for height in range(2, 11):
            prev = now
            now, row = pay(offers, reg, config=cfg, state=prev, height=height)
            for account, lane, amount in row.payments:
                ledger[account, lane] = ledger.get((account, lane), 0) + amount
            assert now.minted == sum(ledger.values())
            assert now.paid == tuple((a, lane, x) for (a, lane), x in sorted(ledger.items()))
            if cfg.mode == "distributed":
                assert all(10 * v <= row.minted for v in row.by_wallet().values())
            assert all(ledger.get((payee(c.participant.key), c.lane), 0) <= c.limit for c in offers)


@pytest.mark.parametrize("one_time", [False, True])
def test_unavailable_registry_must_not_burn_the_first_paying_opportunity(one_time):
    current, rows = setup()
    rules = terms(only_at_close=one_time)
    future = period(rows, first=3, last=5)
    before, quiet = credit(Economy(), 2, future, current, rules)
    assert not quiet.payments
    with pytest.raises(ValueError, match="missing current registry"):
        credit(before, 3, future, {}, rules)
    after, paid = credit(before, 3, future, current, rules)
    assert len(paid.by_wallet()) == 10 and paid.minted > 0
    if not one_time:
        with pytest.raises(ValueError, match="missing current registry"):
            credit(after, 4, future, {}, rules)
        assert credit(after, 4, future, current, rules)[1].minted > 0


def test_one_blocked_controller_does_not_bypass_distribution_floor():
    reg, scores = setup()
    blocked = frozenset([next(iter(reg))])
    _, bounded = pay(scores, reg, config=terms(mode="capacity"), blocked=blocked)
    _, strict = pay(scores, reg, config=terms(mode="distributed"), blocked=blocked)
    assert len(bounded.by_wallet()) == 9 and bounded.paid("airports") > 0
    assert not strict.payments and strict.minted == 0 and strict.unused == strict.capacity
