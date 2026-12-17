"""In-memory mathematical checks only."""
import unittest
from flux import State, Graph, Cost
from flux.audit import (Audit, Outcome, compare_window, joint_audit, sensitivity,
                        single_audit)
from flux.analysis import paired_breadth, paired_audit, rho
from flux.mechanism import hidden_pair, effects
from flux.protocol import AUDIT, MECHANISM, BREADTH, BREADTH_SEEDS


def result(role, value):
    return Outcome(value, frozenset({role}))


class AuditTests(unittest.TestCase):
    def test_strict_boundaries(self):
        singles = {r: result(r, v) for r, v in zip("abcd", (.45, .55, .44, .56))}
        singles["e"] = Outcome(None, frozenset(), False)
        singles["f"] = Outcome(0., frozenset())
        a = Audit(.5, 8, tuple("abcdef"), singles)
        m = a.metrics()
        self.assertEqual((m["N_f"], m["N_t"], m["V_T"]), (6, 4, 8))
        self.assertEqual((m["C_eff_plus"], m["C_harm"]), (1, 1))
        self.assertEqual(m["positive_final"], 1/6)
        self.assertEqual(m["positive_tested"], 1/4)
        self.assertEqual(m["harmful_tested"], 1/4)
        self.assertEqual(m["DIG"], 7/8)
        self.assertEqual(a.metrics(0)["C_eff_plus"], 2)
        self.assertEqual(len(sensitivity([a])), 5)

    def test_joint(self):
        seen = []
        def reset(task, seed, arm, muted):
            seen.append((task, seed, arm, muted))
            return Outcome(int(len(muted) < 2), muted), 4, ("a", "b")
        a = single_audit(reset, "synthetic", 0, "Full")
        self.assertEqual(len(seen), 3)
        j = joint_audit(a, lambda muted: reset("synthetic", 0, "Full", muted)[0])
        self.assertEqual((j["attempts"], j["valid"], j["positive"]), (1, 1, 1))
        self.assertEqual(len({row[:3] for row in seen}), 1)
        self.assertEqual(joint_audit(a, lambda muted: result("a", 0))["valid"], 0)
        b = Audit(1, 4, ("a", "b"), {"a": result("a", 0), "b": result("b", 1)})
        delta = compare_window(a, b)["change"]
        self.assertEqual((delta["mean_DI"], delta["DIG"]), (.5, -.25))

    def test_rank(self):
        self.assertAlmostEqual(rho([(1, 1), (2, 2), (2, 2)]), 1.)
        self.assertIsNone(rho([(1, 2), (1, 3)]))

    def test_hidden_interface(self):
        def perturb(env):
            env["private"] = "not visible"
            return env
        def visible(env):
            return State(Graph.start(), Cost(0, 0), Cost(1, 1), difficulty=0)
        def propose(state):
            self.assertFalse(hasattr(state, "private"))
            return [], Cost(1, 1)
        def finish(env, edit):
            return env.pop("private")
        out = hidden_pair({}, perturb, visible, propose, finish)
        self.assertEqual(out["selected"], out["no_edit"])

    def test_clustered_audit(self):
        rows = [dict(task=str(i), seed=s, arm=a, reference=1, v_total=3, final_roles=["x"],
                     attempts=[dict(role="x", valid=True, exposed=True, utility=int(a != "Full"))])
                for i in range(AUDIT["tasks"]) for s in range(AUDIT["seed_count"])
                for a in AUDIT["arms"]]
        result = paired_audit(rows, rng_seed=1, draws=12)
        contrast = result["full_minus"]["No-collapse"]
        self.assertEqual(contrast["delta"]["positive_final"]["ci95"], [1., 1.])
        self.assertIsNone(contrast["spearman"])
        with self.assertRaises(ValueError):
            paired_audit(rows[:-1], rng_seed=1, draws=12)

    def test_breadth(self):
        n = BREADTH["WebShop"].tasks
        rows = [dict(benchmark="WebShop", task=str(i), category=str(i == 0), seed=s,
                     arm=a, utility=int(i == 0 and a == "Full"), tokens=2, calls=1)
                for i in range(n) for s in BREADTH_SEEDS for a in ("Full", "RADAR")]
        out = paired_breadth(rows, rng_seed=1)
        self.assertAlmostEqual(out["delta_points"], 50.)
        self.assertAlmostEqual(out["micro_delta_points"], 100/n)
        self.assertEqual(out["draws"], 20000)
        with self.assertRaises(ValueError):
            paired_breadth(rows + rows[:1], rng_seed=1)

    def test_dose(self):
        setting = dict(forced={q: 1-q for q in MECHANISM["severity"]},
                       sham={q: 1 for q in MECHANISM["severity"]},
                       restored=1, matched=True, fidelity=True)
        units = {d: [dict(task=i, seed=s, **dict.fromkeys(MECHANISM["defects"], setting))
                     for i in range(n) for s in range(MECHANISM["seed_count"])]
                 for d, n in MECHANISM["tasks"].items()}
        pool = effects(units)["equal_domain"]
        self.assertAlmostEqual(pool["slope"], -1.)
        self.assertAlmostEqual(pool["fraction_restored"], 1.)
