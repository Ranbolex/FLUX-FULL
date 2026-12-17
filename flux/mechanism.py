"""Offline mechanism endpoints and optional hidden-intervention adapter."""
from copy import deepcopy
from statistics import fmean
from .audit import difference
from .controller import State, choose
from .protocol import MECHANISM


def effects(units):
    """Tables 1-2. Each unit supplies matched forced, sham and restored utility."""
    levels = MECHANISM["severity"]
    defects = MECHANISM["defects"]
    center = fmean(levels)
    denom = sum((q-center)**2 for q in levels)
    results = {}
    for domain, count in MECHANISM["tasks"].items():
        rows = list(units[domain])
        keys = {(r["task"], r["seed"]) for r in rows}
        if (len(keys) != len(rows) or len({t for t, _ in keys}) != count
                or len({s for _, s in keys}) != MECHANISM["seed_count"]
                or len(keys) != count * MECHANISM["seed_count"]):
            raise ValueError("Incomplete or duplicated task-seed units")
        per_defect = {}
        for defect in defects:
            matched = [r[defect] for r in rows]
            if not all(m["matched"] is True and m["fidelity"] is True for m in matched):
                raise ValueError("Verify matching and manipulation fidelity before scoring")
            delta = {q: fmean(difference(m["forced"][q], m["sham"][q]) for m in matched)
                     for q in levels}
            per_defect[defect] = dict(
                damage=delta[1.0], slope=sum((q-center)*delta[q] for q in levels)/denom,
                recovery=fmean(difference(m["restored"], m["forced"][1.0]) for m in matched))
        results[domain] = {k: fmean(v[k] for v in per_defect.values())
                           for k in ("damage", "slope", "recovery")}
        results[domain]["by_defect"] = per_defect
    pooled = {k: fmean(v[k] for v in results.values()) for k in ("damage", "slope", "recovery")}
    pooled["fraction_restored"] = (-pooled["recovery"]/pooled["damage"]
                                   if pooled["damage"] < 0 else None)
    return {"domains": results, "equal_domain": pooled}


def hidden_pair(snapshot, inject, observe, propose, finish):
    """Optional matched comparison: state-based edit vs no edit on one perturbed prefix.

    The adapter owns the frozen simulator state, defect selection and location.
    observe returns only visible State fields; finish resumes each copy with
    identical remaining resources. None denotes no edit at this window.
    """
    perturbed = inject(deepcopy(snapshot))
    exposed = observe(deepcopy(perturbed))
    if type(exposed) is not State:
        raise TypeError("Expected public State only")
    proposals, repair_cost = propose(exposed)
    decision = choose(exposed, proposals, repair_cost, arm="Full")
    edit = None if decision.action == "Stop" else decision
    return dict(action=decision.action, selected=finish(deepcopy(perturbed), edit),
                no_edit=finish(deepcopy(perturbed), None))
