"""WebShop controller. All inputs are public, pre-outcome observations."""
from __future__ import annotations

from dataclasses import dataclass, replace
from graphlib import TopologicalSorter, CycleError
from math import isfinite
from typing import Callable, Iterable

from . import scoring as sc
from .protocol import BREADTH, CAPACITY

ROOT, END, HUB = "TaskArchitect", "DecisionNode", "EvidenceConsolidator"
P = sc.WEBSHOP
LIMITS = BREADTH["WebShop"]


def reachable(edges, start):
    seen, todo = {start}, [start]
    while todo:
        current = todo.pop()
        for source, target in edges:
            if source == current and target not in seen:
                seen.add(target)
                todo.append(target)
    return seen


@dataclass(frozen=True)
class Graph:
    nodes: frozenset[str]
    edges: frozenset[tuple[str, str]]
    candidates: frozenset[str]

    @classmethod
    def start(cls, role="Solver"):
        if not role or role in {ROOT, END, HUB}:
            raise ValueError("Expected an independent initial branch")
        return cls(frozenset({ROOT, role, END}), frozenset({(ROOT, role), (role, END)}),
                   frozenset({role}))

    @property
    def direct(self):
        return frozenset(a for a, b in self.edges if b == END)

    def valid(self):
        if not {ROOT, END} <= self.nodes or not self.candidates:
            return False
        if not self.candidates <= self.nodes - {ROOT, END, HUB}:
            return False
        order = TopologicalSorter()
        for a, b in self.edges:
            if a not in self.nodes or b not in self.nodes or a == END or b == ROOT:
                return False
            order.add(b, a)
        try:
            tuple(order.static_order())
        except CycleError:
            return False
        # A newly added consolidator can await inputs until the next edit.
        reverse = {(b, a) for a, b in self.edges}
        return (self.nodes <= reachable(reverse, END)
                and self.candidates <= reachable(self.edges, ROOT))


@dataclass(frozen=True)
class Cost:
    tokens: int
    calls: int

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in (self.tokens, self.calls)):
            raise ValueError("Resource counts must be nonnegative integers")


@dataclass(frozen=True)
class State:
    graph: Graph
    used: Cost
    reserve: Cost
    difficulty: float
    conflict: float = 0
    diagnostic_gap: float = 0
    stalled: int = 0
    summaries: tuple[str, ...] = ()
    edits: int = 0
    round_number: int = 1
    steps_used: int = 0
    sufficient: bool = False
    output_valid: bool = True
    protected: frozenset[str] = frozenset()

    def __post_init__(self):
        if not self.graph.valid() or not self.protected <= self.graph.nodes:
            raise ValueError("Invalid DAG or protected source")
        if not isfinite(self.difficulty) or not all(0 <= x <= 1 for x in
                                                    (self.conflict, self.diagnostic_gap)):
            raise ValueError("Invalid diagnostic")
        counts = (self.stalled, self.edits, self.round_number, self.steps_used)
        if any(type(x) is not int or x < 0 for x in counts) or self.round_number < 1:
            raise ValueError("Invalid counters")

    def pressures(self, arm):
        h = max(self.conflict, self.diagnostic_gap, min(1, self.stalled / 2))
        if arm == "No-collapse":
            return h, 0., 0.
        n = len(self.graph.nodes)
        s = max(0., len(self.graph.direct) / (n - 1) - .55) / .45 if n > 3 else 0.
        recent = self.summaries[-2 * len(self.graph.candidates):]
        return h, min(1., s), h * sc.mean_pairwise_token_similarity(recent)


@dataclass(frozen=True)
class Proposal:
    # widen, add and consolidate are three specializations of AddNode.
    kind: str
    role: str
    projected: Cost
    gap: float
    parents: tuple[str, ...] = (ROOT,)
    provenance_ok: bool = True
    verification_ok: bool = True
    contract_ok: bool = True
    delivery_ok: bool = True

    def __post_init__(self):
        if self.kind not in ("widen", "add", "consolidate", "rewire", "remove"):
            raise ValueError("Unknown proposal")
        if not self.role or not 0 <= self.gap <= 1:
            raise ValueError("Invalid role or action gap")


@dataclass(frozen=True)
class Decision:
    action: str
    graph: Graph
    reason: str
    proposal: Proposal | None = None
    score: sc.HybridControlDecision | None = None
    affected: frozenset[str] = frozenset()


def _edit(state, proposal):
    g, role, kind = state.graph, proposal.role, proposal.kind
    if kind == "rewire":
        if role != HUB or HUB not in g.direct:
            return None
        # Keep one independent direct source and the consolidator.
        others = sorted(g.direct - {HUB})
        if len(others) < 2:
            return None
        moved = others[1:]
        edges = (g.edges - {(x, END) for x in moved}) | {(x, HUB) for x in moved}
        return replace(g, edges=edges) if len(edges) == len(g.edges) else None
    if kind == "remove":
        if role not in g.candidates or role in state.protected or proposal.gap <= 0:
            return None
        edges = frozenset(edge for edge in g.edges if role not in edge)
        return Graph(g.nodes - {role}, edges, g.candidates - {role})
    if role in g.nodes or (kind == "consolidate") != (role == HUB):
        return None
    parents = () if kind == "consolidate" else proposal.parents
    if kind != "consolidate" and (not parents or not set(parents) <= g.nodes):
        return None
    edges = g.edges | {(x, role) for x in parents} | {(role, END)}
    candidates = g.candidates | {role} if kind == "widen" else g.candidates
    return Graph(g.nodes | {role}, edges, candidates)


def evaluate(state: State, proposal: Proposal, arm="Full") -> Decision | None:
    """None means hard rejection. A scored proposal may still fail policy gates."""
    cap = CAPACITY[arm]
    g, a = state.graph, proposal
    if (len(g.nodes) > cap or state.edits >= LIMITS.edits
            or state.round_number > LIMITS.rounds or state.steps_used >= LIMITS.steps):
        return None
    if not all((a.provenance_ok, a.verification_ok, a.contract_ok, a.delivery_ok)):
        return None
    h, s, r = state.pressures(arm)
    if a.kind in {"remove", "consolidate", "rewire"} and arm == "No-collapse":
        return None
    if a.kind in {"consolidate", "rewire"} and s < P.collapse_repair_threshold:
        return None
    if a.kind in {"widen", "add"} and max(h, a.gap) == 0:
        return None
    costs = (state.used, state.reserve, a.projected)
    if sum(x.tokens for x in costs) > LIMITS.tokens or sum(x.calls for x in costs) > LIMITS.calls:
        return None
    graph = _edit(state, a)
    if (graph is None or len(graph.nodes) > cap or not graph.valid()
            or not state.protected <= graph.nodes):
        return None
    signals = sc.HybridControlSignals(
        difficulty=state.difficulty / 6, unresolved=max(h, a.gap),
        candidate_count=len(g.candidates), active_nodes=len(g.nodes), graph_edits=state.edits,
        max_candidates=cap-2, max_nodes=cap, max_graph_edits=LIMITS.edits,
        tokens_used=state.used.tokens, token_limit=LIMITS.tokens,
        calls_used=state.used.calls, call_limit=LIMITS.calls,
        reserve_tokens=state.reserve.tokens, reserve_calls=state.reserve.calls,
        projected_incremental_tokens=a.projected.tokens, projected_incremental_calls=a.projected.calls,
        structural_collapse=s, semantic_collapse=r)
    if a.kind == "widen":
        score = sc.decide_candidate_widening(P, signals)
    elif a.kind == "rewire":
        score = sc.decide_graph_rewire(P, signals, gap_strength=a.gap)
    elif a.kind == "remove":
        score = sc.decide_graph_removal(P, signals, gap_strength=a.gap)
    else:
        score = sc.decide_graph_expansion(P, signals, gap_strength=a.gap,
                                          repair=a.kind == "consolidate")
    action = {"remove": "RemoveNode", "rewire": "RewireEdge"}.get(a.kind, "AddNode")
    changed = reachable(g.edges | graph.edges, a.role) & graph.nodes
    return Decision(action, graph, score.reason, a, score, frozenset(changed))


def choose(state: State, proposals: Iterable[Proposal], repair_cost: Cost, arm="Full") -> Decision:
    """Choose among task-local edits, including automatic fan-in repair."""
    if arm not in CAPACITY or len(state.graph.nodes) > CAPACITY[arm]:
        raise ValueError("Unknown arm or inconsistent starting capacity")
    if (state.edits > LIMITS.edits or state.round_number > LIMITS.rounds
            or state.steps_used > LIMITS.steps or state.used.tokens > LIMITS.tokens
            or state.used.calls > LIMITS.calls):
        raise ValueError("Execution exceeded a hard limit")
    if state.sufficient and state.output_valid:
        return Decision("Stop", state.graph, "evidence_sufficient")
    actions = list(proposals)
    if state.pressures(arm)[1] >= P.collapse_repair_threshold:
        kind = "rewire" if HUB in state.graph.nodes else "consolidate"
        if not any(p.kind == kind for p in actions):
            actions.append(Proposal(kind, HUB, repair_cost, gap=1.0))
    options = (evaluate(state, a, arm) for a in actions)
    best = max((x for x in options if x and x.score.eligible),
               key=lambda x: x.score.net_value, default=None)
    if best:
        return best
    if not state.output_valid:
        raise ValueError("No feasible edit and no valid public output; record a failure")
    return Decision("Stop", state.graph, "no_eligible_edit")


def run(initial: State, propose: Callable, execute: Callable, arm="Full"):
    """An adapter supplies visible proposals, then executes and accounts for each edit."""
    state = initial
    history = []
    while True:
        proposals, repair_cost = propose(state)
        decision = choose(state, proposals, repair_cost, arm)
        history.append(decision)
        if decision.action == "Stop":
            return state, tuple(history)
        after = execute(state, decision)
        if (after.graph != decision.graph or after.edits != state.edits + 1
                or after.used.calls < state.used.calls or after.used.tokens < state.used.tokens
                or after.steps_used < state.steps_used or after.round_number < state.round_number):
            raise ValueError("Adapter did not commit the selected edit or invalid accounting")
        state = after
