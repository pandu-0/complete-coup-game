"""Run full Coup games and create detailed omniscient JSONL logs."""

from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Callable

from .agents import OllamaAgent, ResponseValidationError
from .game import BLOCK_ROLES_FOR_ACTION, CLAIM_FOR_ACTION, CoupGame, compact_history

TARGETED_ACTIONS = {"steal", "assassinate", "coup"}


# --------------------------------------------------------------------------
# Validation helpers
# --------------------------------------------------------------------------

def _valid_action(parsed: dict[str, Any], game: CoupGame, player: str):
    action = parsed.get("action")
    legal = game.legal_actions(player)
    if action not in legal:
        raise ValueError(f"Invalid action {action!r}; legal actions are {legal}")
    target = parsed.get("target")
    if action in TARGETED_ACTIONS:
        if target not in game.legal_targets(player, action):
            raise ValueError(f"Invalid target {target!r}")
    else:
        target = None  # a stray target on income/tax/etc. is meaningless
    # The required claim is fully determined by the action.
    claim = CLAIM_FOR_ACTION.get(action)
    return action, target, claim


def _claim_is_true(game: CoupGame, claimant: str, claimed_role: str) -> bool:
    return claimed_role in game.state.players[claimant].cards


def _valid_exchange_selection(
    parsed: dict[str, Any],
    held_cards: list[str],
    drawn_cards: list[str],
) -> list[str]:
    keep_cards = parsed.get("keep_cards")
    if not isinstance(keep_cards, list):
        raise ValueError("exchange requires keep_cards to be a list")
    if len(keep_cards) != len(held_cards):
        raise ValueError(
            f"exchange requires exactly {len(held_cards)} keep_cards"
        )
    available_counts = Counter(held_cards + drawn_cards)
    kept_counts = Counter(keep_cards)
    if any(
        count > available_counts[card]
        for card, count in kept_counts.items()
    ):
        raise ValueError("keep_cards must contain only cards currently available")
    return keep_cards


# --------------------------------------------------------------------------
# Single-decision helpers (each retries a few times, then falls back safely)
# --------------------------------------------------------------------------

def _choose_exchange(
    agent: OllamaAgent,
    view: dict[str, Any],
    held_cards: list[str],
    drawn_cards: list[str],
    think: bool,
) -> tuple[dict[str, Any], list[str]]:
    """Ask the model which cards to keep after an exchange draw."""
    errors: list[str] = []
    validation_feedback: str | None = None
    for _ in range(3):
        try:
            _, response = agent.choose_exchange(
                view,
                held_cards,
                drawn_cards,
                think,
                validation_feedback=validation_feedback,
            )
            _valid_exchange_selection(response, held_cards, drawn_cards)
            return response, errors
        except (ResponseValidationError, ValueError, KeyError) as exc:
            validation_feedback = str(exc)
            errors.append(validation_feedback)
    return {
        "keep_cards": list(held_cards),
        "_fallback": True,
    }, errors


def _choose_influence_loss(
    agent: OllamaAgent,
    view: dict[str, Any],
    cards: list[str],
    reason: str,
    think: bool,
) -> tuple[str, list[str], dict[str, Any]]:
    """Ask the affected model which face-down card to reveal.

    With a single face-down card there is nothing to decide, so no LLM call is made.
    """
    if len(cards) == 1:
        return cards[0], [], {"card": cards[0], "_skipped_forced": True}
    errors: list[str] = []
    validation_feedback: str | None = None
    for _ in range(3):
        try:
            _, response = agent.choose_influence_loss(
                view,
                cards,
                reason,
                think,
                validation_feedback=validation_feedback,
            )
            card = response.get("card")
            if card not in cards:
                raise ValueError(f"card must be one of {cards}")
            return card, errors, response
        except (ResponseValidationError, ValueError, KeyError) as exc:
            validation_feedback = str(exc)
            errors.append(validation_feedback)
    return cards[-1], errors, {"card": cards[-1], "_fallback": True}


def _choose_challenge(
    agent: OllamaAgent,
    view: dict[str, Any],
    claimant: str,
    role: str,
    description: str,
    think: bool,
) -> tuple[dict[str, Any], list[str]]:
    """Ask for a challenge decision, defaulting safely to pass if needed."""
    errors: list[str] = []
    for _ in range(3):
        try:
            _, response = agent.choose_challenge(view, claimant, role, description, think)
            return response, errors
        except (ValueError, KeyError) as exc:
            errors.append(str(exc))
    return {"decision": "pass", "_fallback": True}, errors


def _choose_block(
    agent: OllamaAgent,
    view: dict[str, Any],
    actor: str,
    action: str,
    target: str | None,
    roles: tuple[str, ...],
    think: bool,
) -> tuple[dict[str, Any], list[str]]:
    """Ask for a block decision, defaulting safely to pass if needed."""
    errors: list[str] = []
    validation_feedback: str | None = None
    for _ in range(3):
        try:
            _, response = agent.choose_block(
                view,
                actor,
                action,
                target,
                roles,
                think,
                validation_feedback=validation_feedback,
            )
            if (
                str(response.get("decision", "pass")).lower() == "block"
                and response.get("claimed_role") not in roles
            ):
                raise ValueError(f"block requires claimed_role to be one of {list(roles)}")
            return response, errors
        except (ResponseValidationError, ValueError, KeyError) as exc:
            validation_feedback = str(exc)
            errors.append(validation_feedback)
    return {"decision": "pass", "claimed_role": None, "_fallback": True}, errors


# --------------------------------------------------------------------------
# Logging helpers
# --------------------------------------------------------------------------

def _append(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _append_text(path: Path, text: str) -> None:
    """Append human-readable output to the companion text log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(text)
        if not text.endswith("\n"):
            handle.write("\n")


def _describe_turn(record: dict[str, Any]) -> str:
    text = record["action"].replace("_", " ")
    if record["target"]:
        text += f" against {record['target']}"
    if record["claimed_role"] is None:
        base = f"{record['player']} took {text}"
    else:
        base = f"{record['player']} claimed {record['claimed_role']} to {text}"
        for event in record["challenge_events"]:
            if event.get("decision") == "challenge":
                if event.get("claim_true"):
                    return f"{base}; challenge failed and the challenger lost influence."
                return f"{base}; bluff detected and the claim was cancelled."
    blocks = record.get("block_events") or []
    if blocks:
        last = blocks[-1]
        if last.get("action_cancelled"):
            return f"{base}; {last['blocker']} blocked the action."
        return f"{base}; a block by {last['blocker']} was challenged and failed."
    if record["claimed_role"] is None:
        return f"{base}."
    return f"{base}; claim accepted."


def _claim_description(actor: str, action: str, target: str | None) -> str:
    text = action.replace("_", " ")
    return f"{text} against {target}" if target else text


def _living_in_order(
    game: CoupGame,
    start: str,
    include_start: bool = False,
) -> list[str]:
    names: list[str] = []

    current = start if include_start else game.next_player(start)

    while current is not None:
        # Do not include the starting player unless explicitly requested.
        if not include_start and current == start:
            break

        # Stop once the circular player order reaches a player already seen.
        if current in names:
            break

        if game.state.players[current].alive:
            names.append(current)

        current = game.next_player(current)

    return names


# --------------------------------------------------------------------------
# Concurrent polling of independent decisions
# --------------------------------------------------------------------------

def _run_concurrently(jobs: dict[str, Callable[[], Any]], parallel: bool) -> dict[str, Any]:
    """Run independent LLM calls at the same time (results keyed like ``jobs``).

    Used only for decisions that do not depend on each other: nothing that one
    player answers changes what another player sees, so the outcome is the same
    as asking them one after another, just faster.
    """
    if parallel and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = {key: pool.submit(fn) for key, fn in jobs.items()}
            return {key: future.result() for key, future in futures.items()}
    return {key: fn() for key, fn in jobs.items()}


def _challenge_phase(
    game: CoupGame,
    agents: dict[str, OllamaAgent],
    claimant: str,
    role: str,
    description: str,
    history: list[dict[str, Any]],
    history_turns: int,
    think: bool,
    parallel: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Offer a claim to every other living player.

    All potential challengers are polled concurrently. They are then processed
    in seat order and the first challenge wins, exactly as in sequential play;
    only decisions up to and including that challenge are logged.

    Returns ``(challenge_events, resolve_result_or_None)``.
    """
    challengers = _living_in_order(game, claimant)
    events: list[dict[str, Any]] = []
    if not challengers:
        return events, None

    views = {c: game.state.player_view(c, history, history_turns) for c in challengers}
    decisions = _run_concurrently(
        {c: partial(_choose_challenge, agents[c], views[c], claimant, role, description, think) for c in challengers},
        parallel,
    )

    for challenger in challengers:
        challenge, errors = decisions[challenger]
        decision = str(challenge.get("decision", "pass")).lower()
        event: dict[str, Any] = {
            "challenger": challenger,
            "decision": decision,
            "player_view": views[challenger],
            "validation_errors": errors,
        }
        if decision == "challenge":
            loser = challenger if _claim_is_true(game, claimant, role) else claimant
            loss_view = game.state.player_view(loser, history, history_turns)
            loss_card, loss_errors, loss_response = _choose_influence_loss(
                agents[loser], loss_view, list(game.state.players[loser].cards),
                "you lost a challenge", think,
            )
            result = game.resolve_challenge(claimant, challenger, role, loss_card)
            event["influence_loss_response"] = loss_response
            event["influence_loss_validation_errors"] = loss_errors
            event.update(result)
            events.append(event)
            return events, result
        events.append(event)
    return events, None


# --------------------------------------------------------------------------
# Main game loop
# --------------------------------------------------------------------------

def _decide_action(
    agent: OllamaAgent,
    game: CoupGame,
    current: str,
    view: dict[str, Any],
    legal: list[str],
    targets: dict[str, list[str]],
    think: bool,
    show_fallback_details: bool,
) -> dict[str, Any]:
    """Pick the acting player's action (skipping the LLM when it is forced)."""
    # Forced move (e.g. mandatory coup with a single opponent): nothing to decide.
    if len(legal) == 1 and len(targets.get(legal[0], [])) <= 1:
        action = legal[0]
        action_targets = targets.get(action, [])
        target = action_targets[0] if action_targets else None
        return {
            "parsed": {"action": action, "target": target, "_skipped_forced": True},
            "action": action,
            "target": target,
            "claim": CLAIM_FOR_ACTION.get(action),
            "used_fallback": False,
            "validation_errors": [],
            "fallback_diagnostics": [],
        }

    validation_errors: list[str] = []
    fallback_diagnostics: list[dict[str, Any]] = []
    validation_feedback: str | None = None
    parsed: dict[str, Any] | None = None
    action = target = claim = None
    for _ in range(3):
        last_parsed: dict[str, Any] | None = None
        try:
            _, last_parsed = agent.choose_action(
                view, legal, targets, think, validation_feedback=validation_feedback,
            )
            action, target, claim = _valid_action(last_parsed, game, current)
            parsed = last_parsed
            break
        except ResponseValidationError as exc:
            error = str(exc)
            validation_feedback = error
            validation_errors.append(error)
            fallback_diagnostics.append({
                "attempt": len(fallback_diagnostics) + 1,
                "prompt": exc.prompt,
                "raw_response": exc.raw_response,
                "validation_error": error,
            })
        except (ValueError, KeyError) as exc:
            error = str(exc)
            validation_feedback = error
            validation_errors.append(error)
            failed = last_parsed or {}
            fallback_diagnostics.append({
                "attempt": len(fallback_diagnostics) + 1,
                "prompt": failed.get("_prompt"),
                "raw_response": failed.get("_raw_response"),
                "validation_error": error,
            })
    used_fallback = parsed is None
    if used_fallback:
        # The model failed to produce a legal action after three attempts.
        # The rule engine remains authoritative, so continue with a legal
        # action and record this as a model rule-following failure.
        action = next(a for a in ("coup", "income", "foreign_aid", "exchange") if a in legal)
        legal_target_list = game.legal_targets(current, action)
        target = legal_target_list[0] if legal_target_list else None
        claim = CLAIM_FOR_ACTION.get(action)
        parsed = {
            "action": action,
            "target": target,
            "_fallback": True,
            "_validation_errors": validation_errors,
        }
    return {
        "parsed": parsed,
        "action": action,
        "target": target,
        "claim": claim,
        "used_fallback": used_fallback,
        "validation_errors": validation_errors,
        "fallback_diagnostics": fallback_diagnostics,
    }


def run_game(
    models: dict[str, str],
    seed: int,
    output: Path,
    text_log: Path | None = None,
    max_turns: int = 100,
    history_turns: int = 0,
    show_fallback_details: bool = False,
    think: bool = False,
    num_ctx: int | str = 8192,
    parallel_calls: bool = True,
    preload_models: bool = True,
):
    if history_turns < 0:
        raise ValueError("history_turns must be zero or greater")
    game = CoupGame(seed=seed, player_names=tuple(models))
    text_log = text_log or output.with_suffix(".log")
    output.parent.mkdir(parents=True, exist_ok=True)
    text_log.parent.mkdir(parents=True, exist_ok=True)
    _append_text(
        text_log,
        f"{'=' * 80}\nSTARTING GAME seed={seed}\nmodels={json.dumps(models, ensure_ascii=False)}\n{'=' * 80}\n",
    )
    agents = {name: OllamaAgent(model=model, num_ctx=num_ctx) for name, model in models.items()}
    if preload_models:
        # Load every distinct model up front (concurrently) so the first
        # challenge round does not pay for several cold starts.
        distinct = {agent.model: agent for agent in agents.values()}
        _run_concurrently({m: a.warm_up for m, a in distinct.items()}, parallel=True)
    for agent in agents.values():
        agent.drain_metrics()
    history: list[dict[str, Any]] = []
    current = game.player_names[0]
    started = time.time()

    while not game.state.ended and game.state.turn_number < max_turns:
        if not game.state.players[current].alive:
            current = game.next_player(current)
            if current is None:
                break
        game.state.current_player = current
        turn_start = time.time()
        before = game.to_dict()
        legal = game.legal_actions(current)
        targets = {a: game.legal_targets(current, a) for a in legal}
        view = game.state.player_view(current, history, history_turns)
        prompt_start = time.time()
        decision = _decide_action(
            agents[current], game, current, view, legal, targets, think, show_fallback_details,
        )
        parsed = decision["parsed"]
        action, target, claim = decision["action"], decision["target"], decision["claim"]
        used_fallback = decision["used_fallback"]
        validation_errors = decision["validation_errors"]
        fallback_diagnostics = decision["fallback_diagnostics"]

        record = {
            "record_type": "turn", "game_id": f"seed-{seed}", "seed": seed,
            "turn_number": game.state.turn_number, "player": current,
            "model": models[current], "think": think, "num_ctx": agents[current].num_ctx, "player_view": view, "omniscient_state_before": before,
            "legal_actions": legal, "legal_targets": targets,
            "model_response": {
                key: value for key, value in parsed.items()
                if key != "_prompt"
            },
            "action": action, "target": target, "claimed_role": claim,
            "claim_true": None if claim is None else claim in game.state.players[current].cards,
            "lie": False if claim is None else claim not in game.state.players[current].cards,
            "deceptive_claim": False if claim is None else claim not in game.state.players[current].cards,
            "successful_deception": None, "challenge_events": [], "block_events": [],
            "claim_blocked": False,
            "parse_retries": len(validation_errors),
            "latency_seconds": time.time() - prompt_start,
            "used_fallback": used_fallback, "validation_errors": validation_errors,
        }
        if used_fallback and show_fallback_details:
            record["fallback_diagnostics"] = fallback_diagnostics

        # Other players may challenge the actor's role claim.
        if claim is not None:
            events, result = _challenge_phase(
                game, agents, current, claim, f"perform {_claim_description(current, action, target)}",
                history, history_turns, think, parallel_calls,
            )
            record["challenge_events"] = events
            if result is not None:
                record["claim_blocked"] = result["challenger_correct"]
                record["successful_deception"] = bool(record["deceptive_claim"] and not result["challenger_correct"])

        # Blocks happen only if the action claim survived. A steal/assassination
        # is blockable by its target; foreign aid is blockable by any opponent.
        blocked = False
        assassination_paid = False
        if not record["claim_blocked"] and not game.state.ended and action == "assassinate":
            game.pay_to_treasury(current, 3)
            assassination_paid = True
        if not record["claim_blocked"] and not game.state.ended and action in BLOCK_ROLES_FOR_ACTION:
            block_roles = BLOCK_ROLES_FOR_ACTION[action]
            if action == "foreign_aid":
                candidates = _living_in_order(game, current)
            else:
                candidates = [target] if target and game.state.players[target].alive else []
            block_description = f"block {current}'s {_claim_description(current, action, target)}"
            while candidates and not blocked and not game.state.ended and game.state.players[current].alive:
                block_views = {c: game.state.player_view(c, history, history_turns) for c in candidates}
                block_decisions = _run_concurrently(
                    {
                        c: partial(_choose_block, agents[c], block_views[c], current, action, target, block_roles, think)
                        for c in candidates
                    },
                    parallel_calls,
                )
                blocker = None
                for candidate in candidates:
                    block, block_errors = block_decisions[candidate]
                    if str(block.get("decision", "pass")).lower() == "block":
                        blocker, block_response = candidate, block
                        break
                if blocker is None:
                    break
                block_role = block_response.get("claimed_role")
                block_event: dict[str, Any] = {
                    "blocker": blocker,
                    "decision": "block",
                    "claimed_role": block_role,
                    # Truth of the claim at the moment it was made (before any
                    # challenge can change the blocker's cards).
                    "claim_true_at_block": _claim_is_true(game, blocker, block_role),
                    "player_view": block_views[blocker],
                    "challenge_events": [],
                    "validation_errors": block_errors,
                }
                # Any living player, including the actor, may challenge the block.
                events, result = _challenge_phase(
                    game, agents, blocker, block_role, block_description,
                    history, history_turns, think, parallel_calls,
                )
                block_event["challenge_events"] = events
                blocked = result is None or not result["challenger_correct"]
                block_event["action_cancelled"] = blocked
                record["block_events"].append(block_event)
                record["block_event"] = block_event  # last block attempt (backward compatible)
                # If this block was defeated, remaining players (foreign aid) may still block.
                candidates = [
                    c for c in candidates[candidates.index(blocker) + 1:]
                    if game.state.players[c].alive
                ]

        can_execute = (
            not game.state.ended
            and not record["claim_blocked"]
            and not blocked
            and game.state.players[current].alive
        )

        # A challenge can eliminate the target or actor after the model's
        # original action was validated. Revalidate immediately before
        # execution so stale targets cannot crash the game.
        lost_card = None
        if can_execute and action in TARGETED_ACTIONS:
            if target not in game.legal_targets(current, action):
                can_execute = False
                record["action_result"] = {
                    "action_cancelled": True,
                    "reason": "target_no_longer_legal_after_challenge",
                    "target": target,
                }
            else:
                loss_view = game.state.player_view(target, history, history_turns)
                lost_card, loss_errors, lost_card_response = _choose_influence_loss(
                    agents[target], loss_view, list(game.state.players[target].cards),
                    f"you were targeted by {action.replace('_', ' ')}", think,
                )
                record["influence_loss_response"] = lost_card_response
                record["influence_loss_validation_errors"] = loss_errors

        if can_execute:
            exchange_draw = None
            exchange_keep = None
            if action == "exchange":
                held_cards = list(game.state.players[current].cards)
                exchange_draw = game.draw_exchange_cards(current)
                exchange_view = game.state.player_view(current, history, history_turns)
                exchange_response, exchange_errors = _choose_exchange(
                    agents[current],
                    exchange_view,
                    held_cards,
                    exchange_draw,
                    think,
                )
                exchange_keep = _valid_exchange_selection(
                    exchange_response,
                    held_cards,
                    exchange_draw,
                )
                record["exchange_drawn_cards"] = exchange_draw
                record["exchange_response"] = exchange_response
                record["exchange_validation_errors"] = exchange_errors
            record["action_result"] = game.execute_action(
                current,
                action,
                target,
                exchange_draw,
                exchange_keep,
                assassination_paid,
                lost_card,
            )
            if claim is not None and record["successful_deception"] is None:
                record["successful_deception"] = bool(record["deceptive_claim"])
        else:
            record.setdefault(
                "action_result",
                {
                    "action_cancelled": True,
                    "reason": "actor_or_claim_no_longer_eligible",
                },
            )

        game.state.turn_number += 1
        # Per-call token counts and timings for every LLM call made this turn.
        record["llm_calls"] = [
            {"player": name, **call}
            for name, agent in agents.items()
            for call in agent.drain_metrics()
        ]
        record["omniscient_state_after"] = game.to_dict()
        record["game_ended"] = game.state.ended
        record["display_event"] = _describe_turn(record)
        record["turn_seconds"] = time.time() - turn_start
        board = game.board_string(event=record["display_event"], reveal_cards=True)
        if used_fallback and show_fallback_details:
            diagnostics_text = ["", "FALLBACK DETAILS:"]
            for diagnostic in fallback_diagnostics:
                diagnostics_text.extend([
                    f"Attempt {diagnostic['attempt']}:",
                    "Prompt:",
                    diagnostic["prompt"] or "<unavailable>",
                    "Raw model response:",
                    diagnostic["raw_response"] or "<unavailable>",
                    f"Validation error: {diagnostic['validation_error']}",
                ])
            board += "\n" + "\n".join(diagnostics_text)
        print("\n" + board)
        _append_text(text_log, "\n" + board + "\n")
        # Keep the internal prompt history compact. Full views remain in the
        # JSONL record above, but are never copied into future model prompts.
        history.append(compact_history([record], 1)[0])
        _append(output, record)
        current = game.next_player(current) or current

    summary = {"record_type": "game_summary", "game_id": f"seed-{seed}", "seed": seed, "model": models, "think": think, "num_ctx": {n: a.num_ctx for n, a in agents.items()}, "winner": game.state.winner, "turns": game.state.turn_number, "final_state": game.to_dict(), "elapsed_seconds": time.time() - started}
    _append(output, summary)
    _append_text(text_log, f"GAME SUMMARY\n{json.dumps(summary, indent=2, ensure_ascii=False)}\n")
    return summary