"""Synthetic, non-paying qualification cases for expired forecasts."""

from dataclasses import replace

import pytest

from test_forecast_pool import pin, setup
from wrfcomp.forecast_expiry import Clock, Grade, settle, windows
from wrfcomp.forecast_pool import Terms, TIERS

T = 12 * 3600
CLOSE = T + 1800


def examples(n=10, lane="airports"):
    registry, candidates = setup(n)
    entries = tuple(
        Grade(
            replace(c, limit=10_000_000) if lane == "station" else c,
            pin(("intent", i)),
            20,
            100,
            T,
            CLOSE,
            CLOSE,
            pin("truth"),
            20000,
        )
        for i, c in enumerate(candidates)
        if c.lane == lane
    )
    return registry, entries


def run(registry, entries, time=CLOSE, state=Clock(), share=500, style="capacity", verified=True):
    return settle(
        state,
        time,
        pin("genesis"),
        pin("rules"),
        entries,
        registry,
        Terms(share, 5000, style, verified, True),
    )


@pytest.mark.parametrize("share", [500, 6000])
@pytest.mark.parametrize("style", ["capacity", "distributed"])
@pytest.mark.parametrize("lane", ["airports", "station"])
def test_expiry_then_grade_then_pay_once(share, style, lane):
    reg, entries = examples(lane=lane)
    for tick in (T - 1, T, CLOSE - 1):
        with pytest.raises(ValueError):
            run(reg, entries, time=tick, share=share, style=style)
    after, row = run(reg, entries, share=share, style=style)
    assert 0 < row.paid(lane) <= row.capacity * share // 10000
    assert row.paid("airports" if lane == "station" else "station") == 0
    assert run(reg, tuple(reversed(entries)), share=share, style=style) == (after, row)
    for revised in (entries, tuple(replace(g, truth=pin("new truth")) for g in entries)):
        with pytest.raises(ValueError):
            run(reg, revised, time=CLOSE + 100, state=after, share=share, style=style)


def test_missing_disputed_and_independent_control():
    reg, entries = examples()
    for patch in (
        dict(truth=None),
        dict(disputed=True),
        dict(disputed=0),
        dict(frozen=100),
        dict(cutoff=T),
        dict(observed=T - 1),
        dict(graded=CLOSE + 1),
        dict(graded=T),
        dict(target=True),
        dict(target=CLOSE),
        dict(skill=True),
        dict(skill=1000001),
    ):
        with pytest.raises(ValueError):
            run(reg, (replace(entries[0], **patch), *entries[1:]))
    with pytest.raises(ValueError):
        run(reg, entries, verified=False)
    with pytest.raises(ValueError):
        run(reg, entries + entries[:1])


def test_expired_work_must_itself_beat_the_control_even_with_history():
    registry, entries = examples()
    after, row = run(registry, tuple(replace(e, skill=-1) for e in entries))
    assert not row.payments
    with pytest.raises(ValueError):
        run(registry, entries, state=after)
    _, row = run(registry, (replace(entries[0], skill=0), *entries[1:]))
    assert len(row.payments) == 9


def test_few_winners_diverge_and_share_one_budget():
    reg, entries = examples(1)
    assert run(reg, entries, style="capacity")[1].paid("airports") > 0
    assert not run(reg, entries, style="distributed")[1].payments
    reg, a = examples()
    _, b = examples(lane="station")
    _, row = run(reg, a + b)
    assert 0 < row.paid("airports") + row.paid("station") <= row.capacity * 500 // 10000


def test_all_tiers_limit_both_fresh_and_recycled_units():
    for start, seconds in TIERS:
        for h in [max(2, start), max(2, start + 1)]:
            state = Clock(tip=h - 1, minted=7 * 10**14, burned=2 * 10**14)
            assert state.budget(h) == tuple(x * min(seconds, 77) // 378000000 for x in state.free())


def test_windows_use_only_verified_complete_rounds_of_one_airport_series():
    row = tuple((490, 80, 100) for _ in range(5))
    history = [(j * 86400, row) for j in range(60)]
    assert windows(history[:29], 0) == {30: None, 60: None}
    assert windows(history[:30], 0) == {30: (200000,) * 5, 60: None}
    assert windows(history, 0) == {30: (200000,) * 5, 60: (200000,) * 5}
    for bad in (
        history[::-1],
        history + history[:1],
        [(43200, row)],
        [(0, row[:-1])],
        [(0, ((449, 1, 2),) * 5)],
    ):
        with pytest.raises(ValueError):
            windows(bad, 0)


def test_identity_cannot_be_relabelled_or_a_station_budget_bypassed():
    reg, rows = examples(lane="station")
    state, _ = run(reg, rows)
    with pytest.raises(ValueError):
        run(reg, tuple(replace(g, intent=pin(g.intent)) for g in rows), state=state)
    for cap in (None, 200_000_001):
        altered = replace(rows[0], candidate=replace(rows[0].candidate, limit=cap))
        with pytest.raises(ValueError):
            run(reg, (altered, *rows[1:]))
    with pytest.raises(ValueError):
        run(reg, (replace(rows[0], intent=rows[1].candidate.evidence), *rows[1:]))


def test_new_target_can_be_paid_and_a_dispute_can_be_resolved():
    reg, rows = examples()
    after, _ = run(reg, rows)
    later = tuple(
        replace(
            g,
            intent=pin(g.intent),
            frozen=T + 1,
            cutoff=T + 100,
            target=2 * T,
            observed=T + CLOSE,
            graded=T + CLOSE,
            truth=pin("next"),
            candidate=replace(g.candidate, evidence=pin(g.candidate.evidence)),
        )
        for g in rows
    )
    with pytest.raises(ValueError):
        run(reg, (replace(later[0], disputed=True), *later[1:]), state=after, time=T + CLOSE)
    final, row = run(reg, later, state=after, time=T + CLOSE)
    assert final.tip == 3 and row.paid("airports") > 0
    with pytest.raises(ValueError):
        run(reg, rows, state=final, time=T + CLOSE)
