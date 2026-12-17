"""Print settings or analyze an external JSON Lines file."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from . import protocol as p
from .analysis import paired_breadth, paired_audit
from .scoring import WEBSHOP


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    commands.add_parser("settings")
    for name in ("breadth", "audit"):
        cmd = commands.add_parser(name)
        cmd.add_argument("input", type=Path)
        cmd.add_argument("--rng-seed", type=int, required=True)
        if name == "audit":
            cmd.add_argument("--draws", type=int, required=True)
    args = parser.parse_args()
    if args.mode == "settings":
        result = dict(generation=p.GENERATION, breadth={k: asdict(v) for k, v in p.BREADTH.items()},
                      seeds=p.BREADTH_SEEDS, capacity=p.CAPACITY, initial_branches=p.INITIAL_BRANCHES,
                      webshop=asdict(WEBSHOP), audit=p.AUDIT, epsilon=p.DI_EPSILON,
                      cutoffs=p.DI_CUTOFFS, mechanism=p.MECHANISM, topology=p.TOPOLOGY,
                      breadth_bootstrap_draws=p.BOOTSTRAP_DRAWS)
    else:
        with args.input.open(encoding="utf-8-sig") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if args.mode == "breadth":
            result = paired_breadth(rows, rng_seed=args.rng_seed)
        else:
            result = paired_audit(rows, rng_seed=args.rng_seed, draws=args.draws)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
