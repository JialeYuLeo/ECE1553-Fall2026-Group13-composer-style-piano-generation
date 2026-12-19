"""Train the whole hierarchy in order. Each step builds on the frozen earlier ones.

python -m hierarchical_diffusion.train --run my_run
python -m hierarchical_diffusion.train --run my_run --only planner
"""

import argparse

import torch

from hierarchical_diffusion.settings import RUNS
from hierarchical_diffusion.training import (
    adapters,
    phrases,
    planner,
    polyphony,
    prompts,
    residual,
    stages,
)

STEPS = {
    "stages": stages.train,
    "phrases": phrases.train,
    "residual": residual.train_neutral,
    "prompts": prompts.train,
    "residual-composer": residual.train_composer,
    "planner": planner.train,
    "adapters": adapters.train,
    "polyphony": polyphony.train,
}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", required=True, help="folder name under runs/")
    parser.add_argument("--only", choices=STEPS, help="run a single step")
    parser.add_argument("--steps", type=int, help="shorten every step, for a quick test")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run = RUNS / args.run
    run.mkdir(parents=True, exist_ok=True)
    # A step is listed here once it finishes. An interrupted step starts over.
    finished = run / "finished.txt"
    done = finished.read_text().split() if finished.exists() else []
    options = {"steps": args.steps} if args.steps else {}
    for name in [args.only] if args.only else STEPS:
        if name in done:
            print(f"== {name}: already finished, skipping")
            continue
        print(f"== {name}", flush=True)
        STEPS[name](run, **options)
        with finished.open("a") as file:
            print(name, file=file)
    print("Generate with: python -m hierarchical_diffusion.generate --weights", run)


if __name__ == "__main__":
    main()
