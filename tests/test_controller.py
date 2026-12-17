"""FLUX scoring and graph tests."""
import unittest
from dataclasses import replace
from flux import Graph, State, Cost, Proposal, choose, run
from flux.controller import evaluate, ROOT, END, HUB
from flux.metrics import Packet, communication, concentration
from flux.protocol import BREADTH, GENERATION, BREADTH_SEEDS
from flux.roles import RoleSpec, select_role
from flux.role_forge import parse_role_forge_plan

Z = Cost(0, 0)
C = Cost(900, 1)
ADD = Proposal("add", "Checker", C, .8)
BASE = State(Graph.start("A"), Z, C, difficulty=6)
NODES = frozenset("ABC")
FAN = Graph(NODES | {ROOT, END}, frozenset({(ROOT, x) for x in NODES}
            | {(x, END) for x in NODES}), NODES)


class RuntimeTests(unittest.TestCase):
    def test_protocol(self):
        self.assertEqual(len(BREADTH), 11)
        self.assertEqual(BREADTH_SEEDS, tuple(range(8)))
        self.assertEqual(GENERATION["temperature"], .2)
        self.assertEqual(GENERATION["max_completion_tokens"], 1000)
        w = BREADTH["WebShop"]
        self.assertEqual((w.tokens, w.calls, w.edits, w.rounds, w.steps),
                         (140000, 100, 18, 20, 20))
        self.assertEqual(len(BASE.graph.candidates), 1)

    def test_maximum(self):
        weak = replace(ADD, gap=.1, role="Other")
        decision = choose(BASE, [weak, ADD], C)
        self.assertEqual(decision.proposal, ADD)
        self.assertEqual(decision.score.threshold, .18)
        self.assertEqual(decision.affected, {"Checker", END})
        self.assertEqual(choose(replace(BASE, sufficient=True), [ADD], C).action, "Stop")

    def test_pressure(self):
        state = replace(BASE, summaries=("same check", "same check"))
        self.assertEqual(state.pressures("Full"), (0, 0, 0))
        state = replace(state, stalled=1)
        self.assertEqual(state.pressures("Full"), (.5, 0, .5))
        wide = evaluate(state, replace(ADD, kind="widen")).score
        self.assertTrue(wide.semantic_repair)
        self.assertEqual(wide.threshold, .22)
        self.assertAlmostEqual(wide.benefit, .52 + .48 * .8 + .55 * .5)
        self.assertAlmostEqual(wide.penalty, .5 * .02**2 * 1.04 + .34 * .04 + .18 / 64)

    def test_repair_and_ablation(self):
        below = replace(BASE, graph=FAN, conflict=1, summaries=("same", "same"))
        self.assertAlmostEqual(below.pressures("Full")[1], 4/9)
        self.assertFalse(evaluate(below, ADD).score.recommends_repair)
        state = replace(below, graph=replace(FAN, edges=FAN.edges | {(ROOT, END)}))
        self.assertTrue(evaluate(state, ADD).score.recommends_repair)
        self.assertEqual(state.pressures("No-collapse"), (1, 0, 0))
        self.assertEqual(choose(state, [ADD], C, "No-collapse").proposal, ADD)
        self.assertIsNone(evaluate(state, Proposal("remove", "C", C, 1), "No-collapse"))
        a = choose(state, [ADD], C)
        self.assertEqual(a.proposal.role, HUB)
        b = choose(replace(state, graph=a.graph, edits=1), [ADD], C)
        self.assertEqual(b.action, "RewireEdge")
        self.assertEqual(len(b.graph.direct), 2)
        self.assertEqual(len(b.graph.edges), len(a.graph.edges))
        self.assertEqual(b.graph.nodes, a.graph.nodes)
        self.assertTrue(b.graph.valid())
        self.assertIsNone(evaluate(replace(state, graph=a.graph), b.proposal, "No-collapse"))

    def test_limits(self):
        for state in (replace(BASE, used=Cost(139000, 0)), replace(BASE, used=Cost(0, 99)),
                      replace(BASE, steps_used=20), replace(BASE, edits=18)):
            self.assertEqual(choose(state, [ADD], C).action, "Stop")
        self.assertEqual(choose(replace(BASE, graph=FAN), [ADD], C, "Fixed-5").action, "Stop")
        self.assertEqual(evaluate(replace(BASE, used=Cost(0, 98)), ADD).score.budget_pressure, 1.)
        with self.assertRaises(ValueError):
            choose(replace(BASE, output_valid=False), [], C)

    def test_guards(self):
        for guard in ("provenance_ok", "contract_ok", "verification_ok", "delivery_ok"):
            self.assertIsNone(evaluate(BASE, replace(ADD, **{guard: False})))
        self.assertIsNone(evaluate(BASE, replace(ADD, parents=(END,))))
        remove = Proposal("remove", "A", C, 1)
        self.assertIsNone(evaluate(BASE, remove))
        self.assertIsNone(evaluate(replace(BASE, graph=FAN, protected={"A"}), remove))
        self.assertIsNone(evaluate(replace(BASE, graph=FAN, edits=18), remove))
        self.assertEqual(evaluate(replace(BASE, graph=FAN), remove).action, "RemoveNode")

    def test_loop(self):
        def execute(state, decision):
            return replace(state, graph=decision.graph, edits=state.edits+1, used=C, sufficient=True)
        end, history = run(BASE, lambda s: ([ADD], C), execute)
        self.assertEqual([x.action for x in history], ["AddNode", "Stop"])
        self.assertEqual(end.used, C)

    def test_messages(self):
        packets = [Packet(1, "A", END, True, False), Packet(2, "B", END, True, False),
                   Packet(3, HUB, END, True, True, ("B", "C"), True),
                   Packet(3, "A", END, False, False)]
        result = communication(FAN, packets, 3)
        self.assertAlmostEqual(result["CCI-r"], concentration([1, 1, 0, 0, 0]))
        self.assertEqual(result["SPR-r"], 2 / 5)
        self.assertEqual(concentration([0, 0]), 0)
        self.assertEqual(concentration([1]), 0)

    def test_roles(self):
        self.assertFalse(parse_role_forge_plan("not a plan").valid)
        role = RoleSpec("Checker", frozenset({"verify"}), "Check evidence.")
        self.assertEqual(select_role([role], {"verify": 1}, []), role)
