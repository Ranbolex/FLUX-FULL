"""Task-clustered analyses for paired evaluation; takes external measurements only."""
from collections import defaultdict
import math
from random import Random
from statistics import fmean, stdev, correlation

from .audit import Audit, sensitivity, unit
from .protocol import AUDIT, BREADTH, BREADTH_SEEDS, BOOTSTRAP_DRAWS, PAIRED_BREADTH


def interval(values):
    xs = sorted(values)
    if not xs:
        raise ValueError("No valid resamples")
    def q(p):
        x = (len(xs)-1) * p
        lo = int(x)
        return xs[lo] + (x-lo) * (xs[math.ceil(x)]-xs[lo])
    return [q(.025), q(.975)]


def ranks(values):
    groups = defaultdict(list)
    for i, x in enumerate(values):
        groups[round(x, 12)].append(i)
    output = [0.] * len(values)
    i = 1
    for key in sorted(groups):
        indices = groups[key]
        for j in indices:
            output[j] = i + (len(indices)-1)/2
        i += len(indices)
    return output


def rho(points):
    x, y = (ranks(values) for values in zip(*points))
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None
    return correlation(x, y)


def check_keys(rows, arms):
    grouped = defaultdict(dict)
    for row in rows:
        task, seed, arm = row["task"], row["seed"], row["arm"]
        if not isinstance(task, str) or not task or type(seed) is not int or arm not in arms:
            raise ValueError("Invalid task, seed or arm")
        if arm in grouped[task, seed]:
            raise ValueError("Duplicate task-seed-arm")
        grouped[task, seed][arm] = row
    if not grouped or any(set(g) != set(arms) for g in grouped.values()):
        raise ValueError("Complete paired arms required")
    tasks = sorted({t for t, _ in grouped})
    seeds = sorted({s for _, s in grouped})
    if len(grouped) != len(tasks) * len(seeds):
        raise ValueError("Every task must have the same seed set")
    return grouped, tasks, seeds


def paired_audit(rows, *, rng_seed, draws):
    groups, tasks, seeds = check_keys(rows, AUDIT["arms"])
    if len(tasks) != AUDIT["tasks"] or len(seeds) != AUDIT["seed_count"] or draws < 2:
        raise ValueError("Expected the complete three-arm audit and at least two draws")
    measures, arms = {}, {}
    keys = ("positive_final", "utility", "positive_tested", "harmful_tested", "mean_DI", "DIG")
    for arm in AUDIT["arms"]:
        audits = {(t, s): Audit.from_row(groups[t, s][arm]) for t in tasks for s in seeds}
        if any(not a.influences() for a in audits.values()):
            raise ValueError("Undefined tested-role fraction; check exposure coverage")
        measures[arm] = {t: {k: fmean(audits[t, s].metrics()[k] for s in seeds)
                             for k in keys} for t in tasks}
        arms[arm] = dict(means={k: fmean(v[k] for v in measures[arm].values()) for k in keys},
                         cutoffs=sensitivity(audits.values()),
                         valid=sum(len(a.influences()) for a in audits.values()),
                         attempts=sum(len(a.singles) for a in audits.values()))
    contrasts = {}
    for baseline in AUDIT["arms"][1:]:
        diffs = [{k: measures["Full"][t][k] - measures[baseline][t][k] for k in keys}
                 for t in tasks]
        points = [(d["positive_final"], d["utility"]) for d in diffs]
        rng = Random(rng_seed)
        boot = defaultdict(list)
        for _ in range(draws):
            sample = rng.choices(range(len(tasks)), k=len(tasks))
            for k in keys:
                boot[k].append(fmean(diffs[i][k] for i in sample))
            r = rho([points[i] for i in sample])
            if r is not None:
                boot["rho"].append(r)
        contrasts[baseline] = dict(
            delta={k: dict(mean=fmean(d[k] for d in diffs), ci95=interval(boot[k])) for k in keys},
            spearman=rho(points), valid_rho_draws=len(boot["rho"]),
            rho_ci95=interval(boot["rho"]) if boot["rho"] else None)
    return dict(arms=arms, full_minus=contrasts, tasks=len(tasks), seed_count=len(seeds),
                rng_seed=rng_seed, draws=draws)


def paired_breadth(rows, *, rng_seed):
    rows = list(rows)
    names = {row["benchmark"] for row in rows}
    if len(names) != 1 or not names <= set(PAIRED_BREADTH):
        raise ValueError("Supply one independently evaluated benchmark per file")
    name = names.pop()
    arms = ("Full", "RADAR")
    groups, tasks, seeds = check_keys(rows, arms)
    if len(tasks) != BREADTH[name].tasks or tuple(seeds) != BREADTH_SEEDS:
        raise ValueError("Incomplete breadth manifest")
    strata = defaultdict(list)
    for task in tasks:
        labels = {groups[task, s][a]["category"] for s in seeds for a in arms}
        if len(labels) != 1 or not all(isinstance(x, str) and x for x in labels):
            raise ValueError("Category must be fixed across arms and seeds")
        strata[labels.pop()].append(task)
    for row in rows:
        unit(row["utility"])
        if name != "WebShop" and row["utility"] not in (0, 1):
            raise ValueError("Expected a binary utility")
        if any(type(row[k]) is not int or row[k] < 0 for k in ("calls", "tokens")):
            raise ValueError("Invalid consumption")
    def mean_at(t, a, k):
        return fmean(groups[t, s][a][k] for s in seeds)
    def macro(seed, arm):
        return 100 * fmean(fmean(groups[t, seed][arm]["utility"] for t in ts)
                           for ts in strata.values())
    means = {}
    for a in arms:
        scores = [macro(s, a) for s in seeds]
        means[a] = dict(mean=fmean(scores), sample_sd=stdev(scores),
                        tokens=fmean(mean_at(t, a, "tokens") for t in tasks),
                        calls=fmean(mean_at(t, a, "calls") for t in tasks))
    def delta(t, k):
        return mean_at(t, "Full", k) - mean_at(t, "RADAR", k)
    gains = {t: 100 * delta(t, "utility") for t in tasks}
    pools = [[gains[t] for t in strata[c]] for c in sorted(strata)]
    observed = fmean(map(fmean, pools))
    rng = Random(rng_seed)
    boot = [fmean(fmean(rng.choices(pool, k=len(pool))) for pool in pools)
            for _ in range(BOOTSTRAP_DRAWS)]
    tail = sum(abs(x - observed) >= abs(observed) - 1e-12 for x in boot)
    return dict(benchmark=name, arms=means, delta_points=observed, ci95=interval(boot),
                nominal_two_sided_p=tail/len(boot), micro_delta_points=fmean(gains.values()),
                lower_both=sum(delta(t, "tokens") < 0 and delta(t, "calls") < 0 for t in tasks),
                higher=sum(x > 1e-10 for x in gains.values()),
                equal=sum(abs(x) <= 1e-10 for x in gains.values()),
                lower=sum(x < -1e-10 for x in gains.values()),
                savings={k: 1-means["Full"][k]/means["RADAR"][k] if means["RADAR"][k] else None
                         for k in ("tokens", "calls")}, rng_seed=rng_seed, draws=len(boot))
