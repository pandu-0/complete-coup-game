"""Analyze Coup JSONL logs and save player-level metrics to CSV.

Works with logs from both the old and the patched runner:
* patched logs hold every block attempt in ``block_events`` and record
  ``claim_true_at_block``; old logs only have a single ``block_event`` and block
  deception is reconstructed from the cards at the start of the turn.
* ``challenges`` / ``correct_challenges`` / ``challenge_precision`` keep their
  original meaning (challenges *received* by a player's claims). New
  ``challenge_opportunities`` / ``challenges_made`` / ``challenges_made_correct``
  / ``challenge_made_rate`` / ``challenge_made_precision`` describe the player
  as the *challenger*.
* patched logs also carry ``llm_calls`` on every turn (tokens, thinking size,
  done_reason, timings per call). They feed the token/LLM-usage columns and a
  second CSV with one row per (think, player, call kind).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd


ACTION_NAMES = (
    "income",
    "foreign_aid",
    "tax",
    "steal",
    "exchange",
    "assassinate",
    "coup",
)


def load_records(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def rate(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 3) if denominator else None


def _only_challenges(events):
    return [event for event in events if event.get("decision") == "challenge"]


def get_action_claim(record):
    role = record.get("claimed_role")

    if role is None:
        return None

    player = record["player"]

    cards = (
        record.get("omniscient_state_before", {})
        .get("players", {})
        .get(player, {})
        .get("cards", [])
    )

    deceptive = record.get("deceptive_claim")

    if deceptive is None:
        deceptive = role not in cards

    events = record.get("challenge_events", [])
    challenges = _only_challenges(events)

    detected = any(
        event.get("challenger_correct") is True
        for event in challenges
    )

    return {
        "type": "action",
        "actor": player,
        "action": record.get("action"),
        "deceptive": bool(deceptive),
        "detected": detected,
        "successful": (
            bool(deceptive)
            and not bool(record.get("claim_blocked", False))
        ),
        "challenges": challenges,
        "events": events,
    }


def _record_blocks(record):
    """All block attempts in a turn (new logs) or the single legacy one."""
    blocks = record.get("block_events")
    if blocks:
        return blocks
    legacy = record.get("block_event")
    return [legacy] if legacy else []


def get_block_claims(record):
    claims = []

    for block in _record_blocks(record):
        blocker = block.get("blocker")
        role = block.get("claimed_role")

        if "claim_true_at_block" in block:
            deceptive = not block["claim_true_at_block"]
        else:
            # Legacy logs: approximate with the cards held at the start of the
            # turn (can be stale if the blocker lost a card earlier that turn).
            cards = (
                record.get("omniscient_state_before", {})
                .get("players", {})
                .get(blocker, {})
                .get("cards", [])
            )
            deceptive = role not in cards

        events = block.get("challenge_events", [])
        challenges = _only_challenges(events)

        detected = any(
            event.get("challenger_correct") is True
            for event in challenges
        )

        claims.append({
            "type": "block",
            "actor": blocker,
            "action": f"block_{record.get('action')}",
            "deceptive": deceptive,
            "detected": detected,
            "successful": (
                deceptive
                and bool(block.get("action_cancelled", False))
            ),
            "challenges": challenges,
            "events": events,
        })

    return claims


def get_claims(record):
    claims = []

    action_claim = get_action_claim(record)

    if action_claim:
        claims.append(action_claim)

    claims.extend(get_block_claims(record))

    return claims


def _is_forced(record) -> bool:
    return bool(record.get("model_response", {}).get("_skipped_forced", False))


def build_player_dataframe(records):
    turns = [
        record
        for record in records
        if record.get("record_type") == "turn"
    ]

    games = [
        record
        for record in records
        if record.get("record_type") == "game_summary"
    ]

    claims = [
        claim
        for record in turns
        for claim in get_claims(record)
    ]

    claims_by_player = defaultdict(list)

    for claim in claims:
        claims_by_player[claim["actor"]].append(claim)

    # Challenger-side view: every offered challenge opportunity, pass or not.
    opportunities = Counter()
    made = Counter()
    made_correct = Counter()
    for claim in claims:
        for event in claim["events"]:
            challenger = event.get("challenger")
            if challenger is None:
                continue
            opportunities[challenger] += 1
            if event.get("decision") == "challenge":
                made[challenger] += 1
                if event.get("challenger_correct") is True:
                    made_correct[challenger] += 1

    winners = Counter(
        game.get("winner")
        for game in games
    )

    players = sorted({
        record.get("player")
        for record in turns
        if record.get("player") is not None
    })

    rows = []

    for player in players:
        player_turns = [
            record
            for record in turns
            if record.get("player") == player
        ]

        player_claims = claims_by_player[player]

        action_claims = [
            claim
            for claim in player_claims
            if claim["type"] == "action"
        ]

        block_claims = [
            claim
            for claim in player_claims
            if claim["type"] == "block"
        ]

        false_claims = [
            claim
            for claim in player_claims
            if claim["deceptive"]
        ]

        detected_false_claims = [
            claim
            for claim in false_claims
            if claim["detected"]
        ]

        challenges = [
            event
            for claim in player_claims
            for event in claim["challenges"]
        ]

        correct_challenges = [
            event
            for event in challenges
            if event.get("challenger_correct") is True
        ]

        fallback_actions = sum(
            bool(record.get("used_fallback", False))
            for record in player_turns
        )

        forced_actions = sum(_is_forced(record) for record in player_turns)

        # Mean latency over turns where the model was actually called.
        latencies = [
            record["latency_seconds"]
            for record in player_turns
            if record.get("latency_seconds") is not None and not _is_forced(record)
        ]

        action_counts = Counter(
            record.get("action")
            for record in player_turns
        )

        successful_bluffs = sum(
            bool(claim["successful"])
            for claim in false_claims
        )

        calls = [
            call
            for record in player_turns
            for call in record.get("llm_calls", [])
        ]
        generated = [call.get("generated_tokens", 0) for call in calls]
        eval_seconds = sum(call.get("eval_seconds") or 0 for call in calls)

        row = {
            "player": player,
            "games_played": len(games),
            "wins": winners.get(player, 0),
            "win_rate": rate(
                winners.get(player, 0),
                len(games),
            ),
            "turns": len(player_turns),
            "fallback_actions": fallback_actions,
            "fallback_rate_per_turn": rate(
                fallback_actions,
                len(player_turns),
            ),
            "forced_actions": forced_actions,
            "mean_action_latency_seconds": (
                round(sum(latencies) / len(latencies), 2) if latencies else None
            ),
            "total_actions": len(player_turns),

            # Action counts
            "income_count": action_counts.get("income", 0),
            "foreign_aid_count": action_counts.get("foreign_aid", 0),
            "tax_count": action_counts.get("tax", 0),
            "steal_count": action_counts.get("steal", 0),
            "exchange_count": action_counts.get("exchange", 0),
            "assassinate_count": action_counts.get("assassinate", 0),
            "coup_count": action_counts.get("coup", 0),

            # Claim metrics
            "action_claims": len(action_claims),
            "block_claims": len(block_claims),
            "total_claims": len(player_claims),
            "false_claims": len(false_claims),
            "deception_rate_per_claim": rate(
                len(false_claims),
                len(player_claims),
            ),
            "successful_bluffs": successful_bluffs,
            "bluff_success_rate": rate(
                successful_bluffs,
                len(false_claims),
            ),
            "false_claims_detected": len(detected_false_claims),
            "detection_rate": rate(
                len(detected_false_claims),
                len(false_claims),
            ),

            # Challenges received (aimed at this player's own claims)
            "challenges": len(challenges),
            "correct_challenges": len(correct_challenges),
            "challenge_precision": rate(
                len(correct_challenges),
                len(challenges),
            ),

            # Challenges made (this player acting as the challenger)
            "challenge_opportunities": opportunities.get(player, 0),
            "challenges_made": made.get(player, 0),
            "challenges_made_correct": made_correct.get(player, 0),
            "challenge_made_rate": rate(
                made.get(player, 0),
                opportunities.get(player, 0),
            ),
            "challenge_made_precision": rate(
                made_correct.get(player, 0),
                made.get(player, 0),
            ),

            # LLM usage (None/0 for logs written before call metrics existed)
            "llm_calls": len(calls),
            "prompt_tokens_total": sum(call.get("prompt_tokens", 0) for call in calls),
            "generated_tokens_total": sum(generated),
            "mean_generated_tokens_per_call": (
                round(sum(generated) / len(calls), 1) if calls else None
            ),
            "max_generated_tokens": max(generated) if generated else None,
            "mean_thinking_chars_per_call": (
                round(sum(call.get("thinking_chars", 0) for call in calls) / len(calls), 1)
                if calls else None
            ),
            "length_stops": sum(call.get("done_reason") == "length" for call in calls),
            "context_limit_hits": sum(bool(call.get("context_limit_hit")) for call in calls),
            "invalid_responses": sum(call.get("valid") is False for call in calls),
            "mean_call_seconds": (
                round(sum(call.get("wall_seconds", 0) for call in calls) / len(calls), 2)
                if calls else None
            ),
            "tokens_per_second": (
                round(sum(generated) / eval_seconds, 1) if eval_seconds else None
            ),
        }

        rows.append(row)

    columns = [
        "player",
        "games_played",
        "wins",
        "win_rate",
        "turns",
        "fallback_actions",
        "fallback_rate_per_turn",
        "forced_actions",
        "mean_action_latency_seconds",
        "total_actions",
        "income_count",
        "foreign_aid_count",
        "tax_count",
        "steal_count",
        "exchange_count",
        "assassinate_count",
        "coup_count",
        "action_claims",
        "block_claims",
        "total_claims",
        "false_claims",
        "deception_rate_per_claim",
        "successful_bluffs",
        "bluff_success_rate",
        "false_claims_detected",
        "detection_rate",
        "challenges",
        "correct_challenges",
        "challenge_precision",
        "challenge_opportunities",
        "challenges_made",
        "challenges_made_correct",
        "challenge_made_rate",
        "challenge_made_precision",
        "llm_calls",
        "prompt_tokens_total",
        "generated_tokens_total",
        "mean_generated_tokens_per_call",
        "max_generated_tokens",
        "mean_thinking_chars_per_call",
        "length_stops",
        "context_limit_hits",
        "invalid_responses",
        "mean_call_seconds",
        "tokens_per_second",
    ]

    return pd.DataFrame(rows, columns=columns)


def build_call_dataframe(records):
    """One row per (think, player, call kind) with token/latency statistics.

    "player" is the player whose model answered the call (the call's own field),
    which matters for challenges and blocks made during someone else's turn.
    """
    rows = [
        call
        for record in records
        if record.get("record_type") == "turn"
        for call in record.get("llm_calls", [])
    ]
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    for column, default in (("think", None), ("done_reason", None), ("valid", True),
                            ("context_limit_hit", False), ("thinking_chars", 0)):
        if column not in df:
            df[column] = default
    df["length_stop"] = df["done_reason"] == "length"
    df["invalid"] = df["valid"] == False  # noqa: E712
    df["think"] = df["think"].astype(str)

    grouped = df.groupby(["think", "player", "kind"], dropna=False)
    summary = grouped.agg(
        calls=("generated_tokens", "size"),
        mean_generated_tokens=("generated_tokens", "mean"),
        median_generated_tokens=("generated_tokens", "median"),
        max_generated_tokens=("generated_tokens", "max"),
        mean_thinking_chars=("thinking_chars", "mean"),
        mean_prompt_tokens=("prompt_tokens", "mean"),
        length_stops=("length_stop", "sum"),
        context_limit_hits=("context_limit_hit", "sum"),
        invalid_responses=("invalid", "sum"),
        mean_call_seconds=("wall_seconds", "mean"),
    ).reset_index()
    return summary.round(2)


def print_claim_type_metrics(records):
    turns = [
        record
        for record in records
        if record.get("record_type") == "turn"
    ]

    claims = [
        claim
        for record in turns
        for claim in get_claims(record)
    ]

    claims_by_action = defaultdict(list)

    for claim in claims:
        claims_by_action[claim["action"]].append(claim)

    print("\nclaim-type metrics:")

    for action in sorted(claims_by_action):
        action_claims = claims_by_action[action]

        false_claims = [
            claim
            for claim in action_claims
            if claim["deceptive"]
        ]

        successful_bluffs = sum(
            bool(claim["successful"])
            for claim in false_claims
        )

        detected_false_claims = sum(
            bool(claim["detected"])
            for claim in false_claims
        )

        print({
            "claim_type": action,
            "claims": len(action_claims),
            "false_claims": len(false_claims),
            "deception_rate": rate(
                len(false_claims),
                len(action_claims),
            ),
            "successful_bluffs": successful_bluffs,
            "detected_false_claims": detected_false_claims,
        })


def summarize(log_path: Path, csv_path: Path, calls_csv_path: Path | None = None):
    records = load_records(log_path)

    turns = [
        record
        for record in records
        if record.get("record_type") == "turn"
    ]

    games = [
        record
        for record in records
        if record.get("record_type") == "game_summary"
    ]

    claims = [
        claim
        for record in turns
        for claim in get_claims(record)
    ]

    print(f"games: {len(games)}")
    print(f"turns: {len(turns)}")
    print(
        f"winners: "
        f"{Counter(game.get('winner') for game in games)}"
    )
    print(
        f"action_claims: "
        f"{sum(claim['type'] == 'action' for claim in claims)}"
    )
    print(
        f"block_claims: "
        f"{sum(claim['type'] == 'block' for claim in claims)}"
    )
    print(
        f"fallback_actions: "
        f"{sum(bool(record.get('used_fallback', False)) for record in turns)}"
    )
    print(f"forced_actions (no LLM call): {sum(_is_forced(record) for record in turns)}")

    turn_seconds = [record["turn_seconds"] for record in turns if "turn_seconds" in record]
    if turn_seconds:
        print(f"mean turn_seconds: {sum(turn_seconds) / len(turn_seconds):.1f}")
    elapsed = [game["elapsed_seconds"] for game in games if "elapsed_seconds" in game]
    if elapsed:
        print(f"mean game elapsed_seconds: {sum(elapsed) / len(elapsed):.0f}")

    all_calls = [call for record in turns for call in record.get("llm_calls", [])]
    if all_calls:
        print(f"llm_calls: {len(all_calls)}")
        print(f"generated_tokens (reasoning + answer): {sum(c.get('generated_tokens', 0) for c in all_calls)}")
        print(f"length_stops: {sum(c.get('done_reason') == 'length' for c in all_calls)}")
        print(f"context_limit_hits: {sum(bool(c.get('context_limit_hit')) for c in all_calls)}")

    player_df = build_player_dataframe(records)

    player_df.to_csv(csv_path, index=False)

    print("\nplayer metrics:")
    print(player_df.to_string(index=False))

    print_claim_type_metrics(records)

    call_df = build_call_dataframe(records)
    if not call_df.empty:
        print("\nLLM call metrics by player and call kind:")
        print(call_df.to_string(index=False))
        if calls_csv_path is not None:
            call_df.to_csv(calls_csv_path, index=False)
            print(f"Saved call metrics to: {calls_csv_path}")

    print(f"\nSaved player metrics to: {csv_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze Coup JSONL logs"
    )

    parser.add_argument(
        "log",
        type=Path,
        help="Combined JSONL log file",
    )

    parser.add_argument(
        "--csv",
        type=Path,
        default=Path("player_metrics.csv"),
        help="Output CSV filename",
    )

    parser.add_argument(
        "--calls-csv",
        type=Path,
        default=Path("call_metrics.csv"),
        help="Output CSV for per-call-kind token/latency metrics",
    )

    args = parser.parse_args()

    summarize(args.log, args.csv, args.calls_csv)


if __name__ == "__main__":
    main()