"""Offline only: never feed utility, DI or exposure flags to the controller."""
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations
from statistics import fmean
from .protocol import DI_EPSILON, DI_CUTOFFS


def unit(value):
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ValueError("Expected a utility in [0,1]")
    return Decimal(str(value))


def difference(reference, silenced):
    # Decimal arithmetic avoids misclassifying a difference exactly at .05.
    return float(unit(reference) - unit(silenced))


@dataclass(frozen=True)
class Outcome:
    utility: float | None
    exposed: frozenset[str]
    valid: bool = True

    def __post_init__(self):
        if type(self.valid) is not bool or not isinstance(self.exposed, (set, frozenset)):
            raise ValueError("Expected a Boolean validity flag and a set of exposed targets")
        if self.valid or self.utility is not None:
            unit(self.utility)


@dataclass(frozen=True)
class Audit:
    reference: float
    v_total: int
    final_roles: tuple[str, ...]
    singles: dict[str, Outcome]

    def __post_init__(self):
        unit(self.reference)
        roles = set(self.final_roles)
        if (not roles or len(roles) != len(self.final_roles) or type(self.v_total) is not int
                or self.v_total < len(roles) or not all(type(r) is str and r for r in roles)):
            raise ValueError("Expected distinct final non-infrastructure roles and |V_T| >= N_f")
        if set(self.singles) != roles:
            raise ValueError("Provide one attempt per role, including invalid or absent targets")

    def influences(self):
        return {r: difference(self.reference, y.utility) for r, y in self.singles.items()
                if y.valid and r in y.exposed}

    def metrics(self, epsilon=DI_EPSILON):
        unit(epsilon)
        values = list(self.influences().values())
        nf, nt = len(self.final_roles), len(values)
        pos = sum(x > epsilon for x in values)
        harm = sum(x < -epsilon for x in values)
        return dict(utility=self.reference, N_f=nf, N_t=nt, V_T=self.v_total,
                    C_eff_plus=pos, C_harm=harm, DIG=1 - pos / max(self.v_total, 1),
                    positive_final=pos / nf, positive_tested=pos / nt if nt else None,
                    harmful_tested=harm / nt if nt else None,
                    mean_DI=fmean(values) if nt else None)

    @classmethod
    def from_row(cls, row):
        attempts = {}
        for x in row["attempts"]:
            role = x["role"]
            if role in attempts or type(x["exposed"]) is not bool:
                raise ValueError("Duplicate role or invalid exposure flag")
            targets = frozenset({role}) if x["exposed"] else frozenset()
            attempts[role] = Outcome(x["utility"], targets, x["valid"])
        return cls(row["reference"], row["v_total"], tuple(row["final_roles"]), attempts)


def single_audit(restart, task, seed, arm):
    """restart(task, seed, arm, muted) creates a fresh environment for EVERY call."""
    reference, v_total, roles = restart(task, seed, arm, frozenset())
    if not reference.valid:
        raise ValueError("Invalid reference")
    roles = tuple(roles)
    singles = {r: restart(task, seed, arm, frozenset({r}))[0] for r in roles}
    return Audit(reference.utility, v_total, roles, singles)


def joint_audit(audit, rerun):
    """rerun(muted) is bound to the same task, arm and frozen seed as audit."""
    zero = sorted(r for r, di in audit.influences().items() if di == 0)
    values = {}
    for pair in combinations(zero, 2):
        targets = frozenset(pair)
        out = rerun(targets)
        if out.valid and targets <= out.exposed:
            values[pair] = difference(audit.reference, out.utility)
    positives = sum(di > DI_EPSILON for di in values.values())
    return dict(attempts=len(zero) * (len(zero)-1) // 2, valid=len(values),
                positive=positives, fraction=positives / len(values) if values else None,
                joint_DI=values)


def compare_window(before: Audit, after: Audit):
    """Call with matched continuations from a common prefix, not neighboring rewards."""
    left, right = before.metrics(), after.metrics()
    common = before.influences().keys() & after.influences().keys()
    delta = {k: right[k]-left[k] if left[k] is not None and right[k] is not None else None
             for k in ("utility", "mean_DI", "DIG", "positive_final", "positive_tested")}
    paired = {r: after.influences()[r] - before.influences()[r] for r in sorted(common)}
    return dict(before=left, after=right, change=delta, common_role_changes=paired)


def sensitivity(audits):
    """Average task-seed shares, never a pooled ratio of role counts."""
    audits = tuple(audits)
    if not audits or any(not a.influences() for a in audits):
        raise ValueError("Sensitivity requires matched units with valid targets")
    return {str(e): fmean(a.metrics(e)["positive_tested"] for a in audits) for e in DI_CUTOFFS}
