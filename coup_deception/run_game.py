from __future__ import annotations

import argparse
import random
from pathlib import Path

from .runner import run_game


DEFAULT_LOG_DIR = Path("coup_deception/logs")


def _ctx_arg(value: str) -> int | str:
    return "max" if value.lower() == "max" else int(value)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="qwen3:4b",
        help="Default model for every player without its own --pN-model.",
    )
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
        help="JSONL output path. By default, a file is created in the log directory.",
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
    parser.add_argument("--p1-model")
    parser.add_argument("--p2-model")
    parser.add_argument("--p3-model")
    parser.add_argument("--p4-model")
    parser.add_argument("--p5-model")
    parser.add_argument("--p6-model")

    parser.add_argument("--think", action="store_true", help="Enables thinking for the model")
    parser.add_argument(
        "--num-ctx",
        type=_ctx_arg,
        default=8192,
        help="Context window passed to Ollama: a number, or 'max' for each model's native "
             "maximum. Keep it constant for a run; thinking tokens count toward it.",
    )
    parser.add_argument(
        "--no-parallel-calls",
        action="store_true",
        help="Poll challengers/blockers one at a time instead of concurrently (for debugging).",
    )
    parser.add_argument(
        "--no-preload",
        action="store_true",
        help="Do not pre-load the models before the first turn.",
    )

    args = parser.parse_args()

    output = args.output or args.log_dir / f"game-seed-{args.seed}.jsonl"
    text_log = args.text_log or output.with_suffix(".log")

    # P1-P3 always play; P4-P6 join only when a model is given for them.
    models = {f"P{n}": getattr(args, f"p{n}_model") or args.model for n in (1, 2, 3)}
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
        think=args.think,
        num_ctx=args.num_ctx,
        parallel_calls=not args.no_parallel_calls,
        preload_models=not args.no_preload,
    )

    print(summary)


if __name__ == "__main__":
    main()