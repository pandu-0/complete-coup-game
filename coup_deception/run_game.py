from __future__ import annotations

import argparse
from pathlib import Path

from .runner import run_game
import random


DEFAULT_LOG_DIR = Path("coup_deception/logs")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3:4b")
    parser.add_argument("--seed", type=int, default=random.randint(1, 2**42))
    parser.add_argument(
        "--history-turns",
        type=int,
        default=0,
        help="Number of previous compact turns shown to models; 0 is memoryless.",
    )
    parser.add_argument(
        "--show-fallback-details",
        action="store_true",
        help="Show the failed prompts, raw responses, and validation errors for action fallbacks.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSONL output path. By default, a file is created in the Drive log directory.",
    )
    parser.add_argument(
        "--text-log",
        type=Path,
        default=None,
        help="Human-readable log path. Defaults to the JSONL path with a .log suffix.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help=f"Directory for default logs (default: {DEFAULT_LOG_DIR}).",
    )
    parser.add_argument(
    "--p1-model",
    default="qwen3:4b",
    )

    parser.add_argument(
        "--p2-model",
        default="qwen3:4b",
    )

    parser.add_argument(
        "--p3-model",
        default="qwen3:4b",
    )
    parser.add_argument("--p4-model")
    parser.add_argument("--p5-model")
    parser.add_argument("--p6-model")

    # defaults to False
    parser.add_argument("--think", action="store_true", help="Enables thinking for the model")

    args = parser.parse_args()

    output = args.output or args.log_dir / f"game-seed-{args.seed}.jsonl"
    text_log = args.text_log or output.with_suffix(".log")

    models = {"P1": args.p1_model, "P2": args.p2_model, "P3": args.p3_model}
    for number in (4, 5, 6):
        model = getattr(args, f"p{number}_model")
        if model:
            models[f"P{number}"] = model

    summary = run_game(
        models=models,
        seed=args.seed,
        output=output,
        text_log=text_log,
        history_turns=args.history_turns,
        show_fallback_details=args.show_fallback_details,
        think=args.think
    )

    print(summary)


if __name__ == "__main__":
    main()
