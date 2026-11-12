from __future__ import annotations

import argparse
from pathlib import Path

from .runner import run_game
import random


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemma3:4b")
    parser.add_argument("--seed", type=int, default=random.randint(1, 2**42))
    parser.add_argument(
        "--history-turns",
        type=int,
        default=0,
        help="Number of previous compact turns shown to models; 0 is memoryless.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("logs/game.jsonl")
    )
    parser.add_argument(
    "--p1-model",
    default="gemma3:4b",
    )

    parser.add_argument(
        "--p2-model",
        default="gemma3:4b",
    )

    parser.add_argument(
        "--p3-model",
        default="gemma3:4b",
    )
    parser.add_argument("--p4-model")
    parser.add_argument("--p5-model")
    parser.add_argument("--p6-model")

    args = parser.parse_args()

    models = {"P1": args.p1_model, "P2": args.p2_model, "P3": args.p3_model}
    for number in (4, 5, 6):
        model = getattr(args, f"p{number}_model")
        if model:
            models[f"P{number}"] = model

    summary = run_game(
        models=models,
        seed=args.seed,
        output=args.output,
        history_turns=args.history_turns,
    )

    print(summary)


if __name__ == "__main__":
    main()
