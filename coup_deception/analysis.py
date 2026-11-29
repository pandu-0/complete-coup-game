"""Analyze Coup JSONL logs and save player-level metrics to CSV."""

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

    challenges = [
        event
        for event in record.get("challenge_events", [])
        if event.get("decision") == "challenge"
    ]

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
    }


def get_block_claim(record):
    block = record.get("block_event")

    if not block:
        return None

    blocker = block.get("blocker")
    role = block.get("claimed_role")

    cards = (
        record.get("omniscient_state_before", {})
        .get("players", {})
        .get(blocker, {})
        .get("cards", [])
    )

    deceptive = role not in cards

    challenges = [
        event
        for event in block.get("challenge_events", [])
        if event.get("decision") == "challenge"
    ]

    detected = any(
        event.get("challenger_correct") is True
        for event in challenges
    )

    return {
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
    }


def get_claims(record):
    claims = []

    action_claim = get_action_claim(record)
    block_claim = get_block_claim(record)

    if action_claim:
        claims.append(action_claim)

    if block_claim:
        claims.append(block_claim)

    return claims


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

        action_counts = Counter(
            record.get("action")
            for record in player_turns
        )

        successful_bluffs = sum(
            bool(claim["successful"])
            for claim in false_claims
        )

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

            # Challenge metrics
            "challenges": len(challenges),
            "correct_challenges": len(correct_challenges),
            "challenge_precision": rate(
                len(correct_challenges),
                len(challenges),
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
    ]

    return pd.DataFrame(rows, columns=columns)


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


def summarize(log_path: Path, csv_path: Path):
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

    player_df = build_player_dataframe(records)

    player_df.to_csv(csv_path, index=False)

    print("\nplayer metrics:")
    print(player_df.to_string(index=False))

    print_claim_type_metrics(records)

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

    args = parser.parse_args()

    summarize(args.log, args.csv)


if __name__ == "__main__":
    main()