# FLUX

FLUX adapts an LLM agent team's communication graph as a task unfolds.
It recruits a verifier when a claim needs checking, reroutes evidence when
too many reports reach the decision node directly, and stops when the
team has enough evidence or no feasible edit clears its threshold.

## Quick start

Use Python 3.11 or later. FLUX uses the Python standard library.

```python
from flux import Cost, Graph, Proposal, State, choose

state = State(
    graph=Graph.start(),
    used=Cost(tokens=800, calls=1),
    reserve=Cost(tokens=1500, calls=1),
    difficulty=4,
    diagnostic_gap=1,
)
verifier = Proposal("add", "Verifier", projected=Cost(1000, 1), gap=1)
decision = choose(state, [verifier], repair_cost=Cost(1200, 1))
print(decision.action, decision.proposal.role)  # AddNode Verifier
```

For a full control loop, call `run(initial, propose, execute, arm="Full")`.
The `propose` callback returns candidate edits and the projected repair cost.
The `execute` callback applies the selected edit and returns a new state
with updated evidence, edit count and actual resource use.

## Graph control

FLUX starts with one candidate branch. At each step it selects the
highest-scoring eligible action:

| Action | Effect |
| --- | --- |
| `AddNode` | Add a candidate, verifier or evidence consolidator. |
| `RemoveNode` | Remove a redundant role while preserving protected evidence and a complete decision path. |
| `RewireEdge` | Route reports through a consolidator and keep one independent source connected directly to the decision node. |
| `Stop` | End deliberation and return the current valid output. |

Each edit must preserve an acyclic graph, evidence provenance, verification
and the output contract. For both tokens and model calls, FLUX requires
`used + projected + reserve <= limit`.

## WebShop scoring

For `n` active nodes, `f` direct inputs to the decision node and `k` candidate
branches, FLUX computes:

```text
s = max(0, f/(n-1) - .55) / .45  if n > 3, else 0
h = max(conflict, diagnostic_gap, min(1, stalled_rounds/2))
r = h * mean_pairwise_jaccard(recent_summaries)
c = max(s, r)
d = clip(difficulty/6, 0, 1)
u = max(h, action_gap)
p = max(projected_token_utilization, projected_call_utilization)
```

Jaccard similarity uses token sets from the latest `2k` summaries.
Projected utilization includes reserves. Primes indicate post-edit counts;
`e'` counts edits including the proposal.

```text
Rewire:     .52d + .48u + .55c - .50p^2 - .18(e'/8)^2
Expansion:  .52d + .48u - .50p^2(1+q) - wq - .18(e'/8)^2 - .32c(1+.5q)
Widen:      q = ((k'-1)/5)^2, w = .34
Add role:   q = ((n'-3)/7)^2, w = .30
```

The score threshold is .22 for widening and .18 for other node and edge
edits. When `r >= .45`, widening earns an additional `.55r` and uses `s`
in the collapse penalty. When `s >= .45`, routing repair takes priority
over expansion.

`Full` allows up to 32 active nodes. `Fixed-5` caps the same controller at
five. `No-collapse` sets both pressures to zero and disables collapse-driven
consolidation, rewiring and duplicate removal. It retains expansion,
verification, budget checks and stopping.

## Measuring decision influence

FLUX measures a role's influence offline by silencing its messages and
rerunning the task from the same seed. `DI = reference utility - silenced
utility`. A valid test requires the target role to appear.

| Metric | Definition |
| --- | --- |
| `C_eff+` | Count of roles with DI above .05 |
| `C_harm` | Count of roles with DI below -.05 |
| `C_eff+ / N_f` | Positive roles as a share of final non-infrastructure roles |
| `C_eff+ / N_t` | Positive roles as a share of valid, exposed tests |
| `C_harm / N_t` | Harmful roles as a share of valid, exposed tests |
| `DIG` | One minus `C_eff+` divided by the final active node count, with a minimum denominator of one |

`flux.audit.joint_audit` tests pairs of roles whose individual DI is zero.
`flux.audit.compare_window` compares role influence and DIG across matched
continuations.

## Commands

Run these commands from the directory containing this README:

```sh
python -B -m flux settings
python -B -m unittest discover -s tests -v
```

The `breadth` and `audit` commands take UTF-8 JSON Lines, one record per
task, seed and method. Set `SEED` to the bootstrap seed and `COUNT` to the
number of audit resamples.

```sh
python -B -m flux breadth observations.jsonl --rng-seed SEED
python -B -m flux audit roles.jsonl --rng-seed SEED --draws COUNT
```

- `breadth`: supply `benchmark`, `task`, `seed`, `category`, `arm`, `utility`,
  `tokens` and `calls`. FLUX pairs tasks across seeds 0-7, weights categories
  equally and resamples tasks within category 20,000 times.
- `audit`: supply `task`, `seed`, `arm`, `reference`, `v_total`, `final_roles`
  and `attempts`. Each attempt contains `role`, `valid`, `exposed` and
  `utility`. FLUX pairs runs by task and seed, then resamples whole tasks.
