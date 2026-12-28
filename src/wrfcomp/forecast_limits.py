"""Exact, bounded integer distribution control for the offline paper pilot.

One controller has a single independently assigned family and jurisdiction.
For a proposed total T the two sets form a bipartite network. Capacity on a
family and jurisdiction is its cap times T, floored. Each controller is an
edge between them with a ceiling equal to the smaller of its offer and its
cap. Integral flow of size T is equivalent to a feasible allocation.
"""

from collections import deque
from math import gcd

BPS = 10_000
PRECISION = 1_000_000


def _maximum(nodes, links, source, sink, bound):
    """Deterministic integer shortest-augmenting-path flow on a small graph."""
    adjacency = [[] for _ in range(nodes)]
    residual = []
    for left, right, limit in links:
        index = len(residual)
        adjacency[left].append((right, index))
        adjacency[right].append((left, index + 1))
        residual.extend([limit, 0])
    assigned = 0
    while assigned < bound:
        prev = [None] * nodes
        prev[source] = (source, -1)
        frontier = deque([source])
        while frontier and prev[sink] is None:
            parent = frontier.popleft()
            for child, index in adjacency[parent]:
                if residual[index] and prev[child] is None:
                    prev[child] = (parent, index)
                    if child == sink:
                        break
                    frontier.append(child)
        if prev[sink] is None:
            break
        delta = bound - assigned
        node = sink
        path = []
        while node != source:
            node, edge = prev[node]
            path.append(edge)
            delta = min(delta, residual[edge])
        for edge in path:
            residual[edge] -= delta
            residual[edge ^ 1] += delta
        assigned += delta
    return assigned, residual[1::2]


def exact_limits(persons, awards, owner, family, jurisdiction):
    """Maximize paid units under all ceilings, then the common retained fraction.

    The secondary floor uses millionths. The order for indivisible residuals
    is higher original award first, then the frozen registration digest.
    These tie-breaks and the non-cryptographic group assumptions need review.
    """
    members = sorted(persons, key=lambda k: (-awards[k], k))
    families = sorted({persons[k].family for k in members})
    places = sorted({persons[k].jurisdiction for k in members})
    left = {f: 1 + i for i, f in enumerate(families)}
    right = {r: 1 + len(left) + i for i, r in enumerate(places)}
    sink = 1 + len(left) + len(right)
    routes = [(left[persons[k].family], right[persons[k].jurisdiction], awards[k]) for k in members]

    def serve(total, retained=0):
        floor = [n * retained // PRECISION for _, _, n in routes]
        need = total - sum(floor)
        if need < 0:
            return -1, None
        room = total * owner // BPS
        family_space = dict.fromkeys(left.values(), total * family // BPS)
        place_space = dict.fromkeys(right.values(), total * jurisdiction // BPS)
        arcs = []
        for (a, b, offer), least in zip(routes, floor, strict=True):
            family_space[a] -= least
            place_space[b] -= least
            if min(family_space[a], place_space[b], room - least) < 0:
                return -1, None
            arcs.append((a, b, min(room, offer) - least))
        links = [(0, a, n) for a, n in family_space.items()]
        links.extend(arcs)
        links.extend((b, sink, n) for b, n in place_space.items())
        pushed, flows = _maximum(sink + 1, links, 0, sink, need)
        if pushed < need:
            return total - need + pushed, None
        return total, {k: floor[i] + flows[len(left) + i] for i, k in enumerate(members)}

    # Every cap is integral at multiples of step. A feasible larger allocation
    # can be scaled continuously to any smaller such total, and the resulting
    # integral-capacity flow problem has an integral solution. Hence binary
    # search on these multiples is exact. Between them, feasibility hops when
    # a floored cap increments, and we must not rely on that monotonicity.
    step = BPS // gcd(BPS, owner, family, jurisdiction)
    bound = sum(awards.values())
    low, high = 0, bound // step
    while low < high:
        mid = (low + high + 1) // 2
        delivered, _ = serve(mid * step)
        if delivered == mid * step:
            low = mid
        else:
            high = mid - 1
    candidate = min(bound, (low + 1) * step - 1)
    while True:
        delivered, answer = serve(candidate)
        if answer is not None:
            break
        # For all smaller amounts every capacity can only fall. No total
        # above this measured maximum can work before the next exact multiple.
        if not low * step <= delivered < candidate:
            raise ValueError("inconsistent flow bound")
        candidate = delivered
    if not candidate:
        return answer

    # At a fixed total each lower bound grows monotonically with retention.
    low, high = 0, PRECISION
    while low < high:
        mid = (low + high + 1) // 2
        _, result = serve(candidate, mid)
        if result is None:
            high = mid - 1
        else:
            answer = result
            low = mid
    return answer
