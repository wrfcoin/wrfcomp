import struct
from dataclasses import replace
from hashlib import sha256

import pytest

from wrfcomp.forecast_pilot import (
    CAP,
    HOUR,
    Entry,
    Intake,
    Registration,
    Round,
    airport_qualified,
    errors,
    forecast_bps,
    grid_bytes,
    method_slice,
    near_clone,
    partition,
    pooled_skill,
    settlement,
)


def pin(n):
    return sha256(str(n).encode()).hexdigest()


def group(i):
    return Registration(pin(i), pin(i + 100), 2, pin(i + 200), pin(i + 300))


ISSUE = 12 * HOUR * 40000
ROW = (125, 83, 10132, -24, 31)
GRID = (ROW,) * 500
BASE = tuple((t + 5, d + 5, p + 5, u + 5, v + 5) for t, d, p, u, v in GRID)
RULES = Round(
    "888", pin(1), ISSUE, 12, pin(2), pin(3), sha256(grid_bytes(BASE)).hexdigest(), pin(4), ISSUE + HOUR
)
ONE = Entry(pin(50), group(1).method, pin(60), ISSUE + 2 * HOUR, 2, GRID)


def test_packed_method_and_coverage():
    data = b"".join(struct.pack("<15h", *BASE[0], *ROW, *ROW) for _ in range(500))
    assert method_slice(data, 2) == GRID
    assert method_slice(data, 0) == BASE
    assert len(grid_bytes(GRID)) == 5000
    with pytest.raises(ValueError):
        method_slice(data[:-1], 0)
    for bad in [
        GRID[:-1],
        ((125, 200, 10132, 0, 0),) + GRID[1:],
        ((125, 83, 10132, 0, None),) + GRID[1:],
        ((125, 83, 10132, 900, 900),) + GRID[1:],
        ((True, 0, 10132, 0, 0),) + GRID[1:],
    ]:
        with pytest.raises(ValueError):
            grid_bytes(bad)


def test_frozen_receipt_deadline_identity_and_duplicate():
    reg = {pin(50): group(1), pin(51): group(1)}
    q = Intake(RULES, reg)
    salt = pin(10)
    value = ONE.commitment(RULES, salt)
    assert ONE.commitment(replace(RULES, chain="111"), salt) != value
    assert ONE.commitment(replace(RULES, genesis=pin(80)), salt) != value
    assert ONE.commitment(replace(RULES, roster=pin(80)), salt) != value
    receipt = q.commit(ONE.forecaster, value, ONE.frozen)
    assert q.commit(ONE.forecaster, value, ONE.frozen + 1) == receipt
    with pytest.raises(ValueError):
        q.commit(pin(51), value, ONE.frozen + 2)
    with pytest.raises(ValueError):
        q.commit(ONE.forecaster, pin(77), ONE.frozen + 2)
    with pytest.raises(ValueError):
        Intake(RULES, reg).commit(ONE.forecaster, value, RULES.cutoff)
    with pytest.raises(ValueError):
        q.reveal(ONE, salt, RULES.cutoff - 1)
    for entry in [
        replace(ONE, grid=BASE),
        replace(ONE, selected=1),
        replace(ONE, run=pin(21)),
        replace(ONE, forecaster=pin(51)),
    ]:
        with pytest.raises(ValueError):
            q.reveal(entry, salt, RULES.cutoff)
    q.reveal(ONE, salt, RULES.cutoff)
    q.reveal(ONE, salt, RULES.cutoff)
    assert len(q.revealed) == 1
    with pytest.raises(ValueError):
        q.reveal(ONE, salt, RULES.target)


def test_comparable_errors_and_no_cherry_picking():
    missing = (None,) * 5
    obs = GRID[:450] + (missing,) * 50
    clean = errors(GRID, BASE, obs)
    assert clean == ((450, 0, 2250),) * 5
    assert pooled_skill([clean] * 20) == (1000000,) * 5
    assert airport_qualified([clean] * 30)
    assert not airport_qualified([clean] * 29)
    assert not airport_qualified([clean] * 29 + [None])
    assert not airport_qualified([errors(BASE, BASE, obs)] * 30)
    assert not airport_qualified([clean[:4] + ((450, 2500, 2250),)] * 30)
    with pytest.raises(ValueError):
        errors(GRID, BASE, (missing,) + obs[1:])
    with pytest.raises(ValueError):
        pooled_skill([errors(GRID, GRID, GRID)])
    assert near_clone(GRID, GRID)
    assert near_clone(GRID, ((126, 84, 10131, -23, 32),) * 500)
    assert not near_clone(GRID, BASE)


def test_funding_boundary_and_effect_on_station_roles():
    assert forecast_bps(-50, 10, 10000) == 500
    assert forecast_bps(200000, 20, 10000) == 6000
    assert forecast_bps(200000, 1, 10000) == 1050
    assert forecast_bps(0, 0, 0) == 500
    for total in [0, 1, 2, 3, 4, 7, 10, 11, 80000000000, CAP]:
        for share in [500, 2300, 6000]:
            station, forecast, a, p, n = partition(total, share)
            assert station + forecast + a + p + n == total
            assert forecast <= total * share // 10000
            for used in [0, station // 2, station]:
                result = settlement(total, share, used, n, 3, [(group(i), 10000) for i in range(10)])
                assert result["producers"] == (p * used // (station + forecast) if station + forecast else 0)
                assert result["attesters"] == (a * used // (station + forecast) if station + forecast else 0)
                assert sum(result["forecast"].values()) <= forecast
                assert result["unissued"] >= 0
    assert settlement(10000, 500, 0, 0, 0, [])["unissued"] == 10000
    with pytest.raises(ValueError):
        settlement(10000, 6001, 0, 0, 0, [])
    with pytest.raises(ValueError):
        settlement(10000, 6000, 1001, 0, 0, [])


def test_correlated_operator_caps_and_no_redistribution():
    full = [(group(i), 1) for i in range(10)]

    def paid(entries):
        return settlement(100000, 6000, 0, 0, 0, entries)["forecast"]

    assert sum(paid(full).values()) == 60000
    single_family = [(replace(r, family=pin(1001)), w) for r, w in full]
    one_region = [(replace(r, jurisdiction=pin(1002)), w) for r, w in full]
    assert sum(paid(single_family).values()) == 12000
    assert sum(paid(one_region).values()) == 15000
    assert paid([(group(1), 1000000)])[group(1).owner] == 6000
    assert paid(full) == paid(list(reversed(full)))
    with pytest.raises(ValueError):
        paid(full + [full[0]])


def test_score_round_bindings_and_first_commit_only():
    from wrfcomp.forecast_pilot import canonical, score_airport_round, unique_forecasters

    reg = {pin(50): group(1), pin(51): group(2), pin(52): group(3)}
    q = Intake(RULES, reg)
    salt = pin(11)
    for w, rg in reg.items():
        entry = replace(ONE, forecaster=w, method=rg.method)
        q.commit(w, entry.commitment(RULES, salt), ONE.frozen + (w != pin(50)))
    for w in [pin(51), pin(50)]:
        q.reveal(replace(ONE, forecaster=w, method=reg[w].method), salt, RULES.cutoff)
    h = canonical("airport-five-truth-v1", {"round": RULES.round_id, "values": GRID})
    t = RULES.target + 1800
    for ref, truth, when in [(GRID, h, t), (BASE, pin(3), t), (BASE, h, t - 1)]:
        with pytest.raises(ValueError):
            score_airport_round(q, ref, GRID, h, truth, when)
    scores = score_airport_round(q, BASE, GRID, h, h, t)
    assert scores[group(3).owner] is None
    eligible = unique_forecasters(q, BASE, {who: [r] * 30 for who, r in scores.items()})
    assert eligible == [(group(1), 1000000)]


def test_shortlist_never_grants_rights_and_keeps_outsiders_below_one_third():
    from wrfcomp.forecast_pilot import producer_shortlist

    qualified = (group(1), 50000, 90, 9970, True, 10, True)
    others = [(group(i), 1000000, 90, 10000, True, 10, True) for i in range(2, 20)]
    assert producer_shortlist([qualified], 3, 0) == []
    assert len(producer_shortlist(others, 3, 0, seats=100)) == 1
    assert producer_shortlist(others, 4, 1, seats=100) == []
    for i, bad in [(1, 0), (2, 89), (3, 9949), (4, False), (5, 9), (6, False)]:
        row = list(qualified)
        row[i] = bad
        assert producer_shortlist([row], 3, 0, seats=1) == []
    same = [(replace(group(i), family=pin(1001)), 10000, 90, 10000, True, 10, True) for i in range(10)]
    assert len(producer_shortlist(same, 20, 0, seats=10)) == 1


def test_cutoffs_are_issue_relative_and_failures_do_not_advance_clock():
    for h in (12, 24, 48):
        book = Intake(replace(RULES, lead=h), {pin(50): group(1)})
        stamp = book.last_time
        with pytest.raises(ValueError):
            book.commit(ONE.forecaster, pin(56), ISSUE + 6 * HOUR)
        assert book.last_time == stamp
        with pytest.raises(ValueError):
            book.reveal(ONE, pin(10), book.challenge.target + HOUR)
        assert book.last_time == stamp
        assert book.commit(ONE.forecaster, pin(56), ISSUE + 3 * HOUR)


def test_forecast_allocation_does_not_change_rewards_for_identical_station_work():
    for bps in (500, 1250, 6000):
        result = settlement(1000000, bps, 65000, 0, 2, [(group(1), 1000)])
        assert result["producers"] == 9285
        assert result["attesters"] == 13928


def test_bad_current_forecast_cannot_earn_on_a_reputation():
    from wrfcomp.forecast_pilot import unique_forecasters

    q = Intake(RULES, {ONE.forecaster: group(1)})
    q.commit(ONE.forecaster, ONE.commitment(RULES, pin(42)), ONE.frozen)
    q.reveal(ONE, pin(42), RULES.cutoff)
    history = [errors(GRID, BASE, GRID)] * 29 + [errors(BASE, BASE, GRID)]
    assert airport_qualified(history)
    assert not unique_forecasters(q, BASE, {group(1).owner: history})


def test_random_accounting_properties():
    import random

    rng = random.Random(888)
    for _ in range(250):
        total = rng.randrange(CAP + 1)
        fraction = rng.randrange(500, 6001)
        population = rng.randrange(51)
        station, pool, _, _, node = partition(total, fraction)
        entries = [
            (
                replace(group(i), jurisdiction=pin(1001 + i % 6), family=pin(2001 + i % 8)),
                rng.randrange(1, 1000001),
            )
            for i in range(population)
        ]
        result = settlement(
            total, fraction, rng.randrange(station + 1), rng.randrange(node + 1), rng.randrange(3), entries
        )
        amounts = result["forecast"]
        assert sum(amounts.values()) + sum(v for k, v in result.items() if k != "forecast") == total
        for label, pct in [("owner", 10), ("family", 20), ("jurisdiction", 25)]:
            totals = {}
            for r, _ in entries:
                key = getattr(r, label)
                totals[key] = totals.get(key, 0) + amounts[r.owner]
            assert all(value * 100 <= pct * pool for value in totals.values())


def test_truth_qc_is_shared_with_unmatched_wind_and_dew_removed():
    from wrfcomp.forecast_pilot import truth_mask

    observed = ((100, 101, 10000, 15, None),) + GRID[1:]
    assert truth_mask(observed)[0] == (None, None, 10000, None, None)
    assert truth_mask(observed)[1:] == GRID[1:]


def test_ordering_is_per_owner_not_global():
    q = Intake(RULES, {pin(50): group(1), pin(51): group(2)})
    second = replace(ONE, forecaster=pin(51), method=group(2).method)
    salt = pin(10)
    q.commit(ONE.forecaster, ONE.commitment(RULES, salt), ONE.frozen + 100)
    q.commit(second.forecaster, second.commitment(RULES, salt), second.frozen)
    q.reveal(ONE, salt, RULES.cutoff + 100)
    q.reveal(second, salt, RULES.cutoff + 10)
    assert set(q.revealed) == {group(1).owner, group(2).owner}


def test_forecast_commit_binds_payout_address():
    import hashlib

    assert ONE.payout == hashlib.sha3_256(bytes.fromhex(ONE.forecaster)).hexdigest()[:40]
    changed = replace(ONE, forecaster=pin(52))
    assert ONE.payout != changed.payout
    assert ONE.commitment(RULES, pin(1)) != changed.commitment(RULES, pin(1))


def test_no_new_owner_can_enter_after_disclosure():
    q = Intake(RULES, {ONE.forecaster: group(1), pin(51): group(2)})
    salt = pin(41)
    q.commit(ONE.forecaster, ONE.commitment(RULES, salt), ONE.frozen)
    q.reveal(ONE, salt, RULES.cutoff)
    with pytest.raises(ValueError, match="intake sealed"):
        q.commit(pin(51), pin(72), ONE.frozen - 1)


def test_distributed_caps_count_only_claimed_units_and_verified_groups():
    from wrfcomp.forecast_pilot import distributed_limits

    entries = [(group(i), 1000000 if i == 0 else 1000) for i in range(10)]
    awards = settlement(100000000, 6000, 0, 0, 0, entries)["forecast"]
    strict = distributed_limits(entries, awards, verified=True)
    assert sum(awards.values()) > sum(strict.values()) > 0
    assert max(strict.values()) * 10 == sum(strict.values())
    assert distributed_limits(entries[::-1], awards, verified=True) == strict
    assert not any(distributed_limits(entries, awards, verified=False).values())
    assert not any(distributed_limits(entries[:1], {entries[0][0].owner: 1}, verified=True).values())
    combined = [(replace(r, family=pin(901)), w) for r, w in entries]
    assert not any(distributed_limits(combined, awards, verified=True).values())


def test_overlapping_caps_are_not_evaded_by_second_clip():
    import random

    from wrfcomp.forecast_pilot import distributed_limits

    rng = random.Random(111)
    paid = 0
    for _ in range(200):
        entries = [
            (
                replace(group(i), family=pin(100 + i % 7), jurisdiction=pin(200 + i % 5)),
                rng.randrange(1, 1_000_001),
            )
            for i in range(40)
        ]
        awards = settlement(10000000, 6000, 0, 0, 0, entries)["forecast"]
        outcome = distributed_limits(entries, awards, verified=True)
        assert all(outcome[k] <= v for k, v in awards.items())
        total = sum(outcome.values())
        paid += total > 0
        for role, cap in [("owner", 10), ("family", 20), ("jurisdiction", 25)]:
            groups = {}
            for r, _ in entries:
                k = getattr(r, role)
                groups[k] = groups.get(k, 0) + outcome[r.owner]
            assert all(x * 100 <= total * cap for x in groups.values())
    assert paid > 190


def test_one_perfect_reference_field_voids_the_round_for_all_and_never_enters_history():
    from wrfcomp.forecast_pilot import canonical, score_airport_round

    truth = tuple((r[0], *g[1:]) for r, g in zip(BASE, GRID, strict=True))
    actual = canonical("airport-five-truth-v1", {"round": RULES.round_id, "values": truth})
    book = Intake(RULES, {pin(50): group(1)})
    with pytest.raises(ValueError, match="zero_reference_error"):
        score_airport_round(book, BASE, truth, actual, actual, RULES.target + 1800)
    good = errors(GRID, BASE, GRID)
    for n in (30, 60):
        assert airport_qualified([good] * n, n)
        with pytest.raises(ValueError):
            airport_qualified([good] * (n - 1) + [((500, 1, 0),) * 5], n)
    for n in (1, 20, 29, 31, 61):
        with pytest.raises(ValueError):
            airport_qualified([good] * 61, n)
