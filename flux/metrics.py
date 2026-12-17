"""Communication metrics in Eqs. (1) and (2)."""
from dataclasses import dataclass
from math import isfinite, log
from .controller import END


@dataclass(frozen=True)
class Packet:
    time: int
    source: str
    target: str
    delivered: bool
    consumed: bool
    provenance: tuple[str, ...] = ()
    in_final_context: bool = False


def concentration(loads):
    xs = tuple(loads)
    if any(x < 0 or not isfinite(x) for x in xs):
        raise ValueError("Invalid load")
    total = sum(xs)
    if len(xs) < 2 or total == 0:
        return 0.
    h = -sum((x / total) * log(x / total) for x in xs if x)
    return max(0., 1 - h / log(len(xs)))


def communication(graph, packets, final_round):
    """Provenance lists actual originating sources, not forwarding intermediaries."""
    degree = dict.fromkeys(graph.nodes, 0)
    load = dict.fromkeys(graph.nodes, 0)
    reached = set()
    for source, target in graph.edges:
        degree[source] += 1
        degree[target] += 1
    for m in packets:
        if m.time > final_round or not m.delivered:
            continue
        if m.time >= final_round - 1:
            if m.source in load:
                load[m.source] += 1
            if m.consumed and m.target in load:
                load[m.target] += 1
        if m.target == END and m.consumed and m.in_final_context:
            reached.update(m.provenance or (m.source,))
    return {"CCI-g": concentration(degree.values()), "CCI-r": concentration(load.values()),
            "SPR-r": len(graph.nodes & reached) / max(1, len(graph.nodes))}
