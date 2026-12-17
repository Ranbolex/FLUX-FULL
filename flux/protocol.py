"""FLUX evaluation settings and resource limits."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Caps:
    tasks: int
    metric: str
    edits: int
    rounds: int
    steps: int | None
    calls: int
    tokens: int


# Table 12: per-task safety maxima for breadth evaluation only.
BREADTH = {
    "MMLU":      Caps(153,  "A", 31, 1,  None, 32, 32000),
    "MMLU-Pro":  Caps(144,  "A", 14, 12, None, 28, 48000),
    "GSM8K":     Caps(1319, "A", 31, 1,  None, 32, 32000),
    "MultiArith":Caps(600,  "A", 31, 1,  None, 32, 32000),
    "SVAMP":     Caps(1000, "A", 31, 1,  None, 32, 32000),
    "AQuA":      Caps(254,  "A", 31, 1,  None, 32, 32000),
    "HumanEval": Caps(164,  "P", 31, 1,  None, 32, 32000),
    "MBPP":      Caps(257,  "P", 5,  1,  None, 12, 12000),
    "WebShop":   Caps(50,   "S", 18, 20, 20,  100, 140000),
    "ALFWorld":  Caps(50,   "R", 8,  30, 30,   50, 50000),
    "M3Tool":    Caps(50,   "R", 7,  10, 10,   30, 30000),
}
GENERATION = dict(model="gpt-4o-mini", temperature=0.2, max_completion_tokens=1000,
                  max_retries=12, max_workers=6)
BREADTH_SEEDS = tuple(range(8))
INITIAL_BRANCHES = 1
CAPACITY = {"Full": 32, "Fixed-5": 5, "No-collapse": 32}
PAIRED_BREADTH = ("MMLU-Pro", "MBPP", "WebShop", "ALFWorld", "M3Tool")
BOOTSTRAP_DRAWS = 20000  # paired breadth comparisons
DI_EPSILON = 0.05
DI_CUTOFFS = (0, 0.025, DI_EPSILON, 0.075, 0.10)
AUDIT = dict(tasks=20, seed_count=3, arms=("Full", "No-collapse", "Oracle-static"),
             references_per_unit=1, reruns_per_role=1, oracle_nodes=4)
MECHANISM = dict(tasks={"MMLU-Pro": 100, "MultiArith": 100, "HumanEval": 100, "WebShop": 50},
                 seed_count=3, severity=(0.25, 0.5, 1.0),
                 defects=("bottleneck", "withholding", "duplication"), recovery_severity=1.0)
TOPOLOGY = dict(tasks={"MMLU": 100, "MultiArith": 100, "HumanEval": 100, "WebShop": 50},
                sizes=(4, 8, 16, 32))
