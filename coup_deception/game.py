"""Run full Coup games and create detailed omniscient JSONL logs."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .agents import OllamaAgent, ResponseValidationError
from .game import BLOCK_ROLES_FOR_ACTION, CLAIM_FOR_ACTION, CoupGame, compact_history


def _valid_action(parsed: dict[str, Any], game: CoupGame, player: str):
    action = parsed.get("action")
    if action not in game.legal_actions(player):
        raise ValueError(f"Invalid action {action!r}; legal actions are {game.legal_actions(player)}")
    target = parsed.get("target")
    if action in {"steal", "assassinate", "coup"} and target not in game.legal_targets(player, action):
        raise ValueError(f"Invalid target {target!r}")
    claim = parsed.get("claimed_role")
    required = CLAIM_FOR_ACTION.get(action)
    if required is not None and claim != required:
        raise ValueError(f"{action} requires claimed_role={required}")
    if required is None:
        claim = None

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
        except ResponseValidationError as exc:
            error = str(exc)
            validation_feedback = error
            errors.append(error)
        except (ValueError, KeyError) as exc:
            error = str(exc)
            validation_feedback = error
            errors.append(error)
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
    """Ask the affected model which face-down card to reveal."""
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
        except ResponseValidationError as exc:
            validation_feedback = str(exc)
            errors.append(str(exc))
        except (ValueError, KeyError) as exc:
            validation_feedback = str(exc)
            errors.append(str(exc))
    return cards[-1], errors, {"card": cards[-1], "_fallback": True}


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
        return f"{record['player']} took {text}."
    claim_text = f"{record['player']} claimed {record['claimed_role']} to {text}"
    for event in record["challenge_events"]:
        if event.get("decision") == "challenge":
            if event.get("claim_true"):
                return f"{claim_text}; challenge failed and the challenger lost influence."
            return f"{claim_text}; bluff detected and the claim was cancelled."
    if record.get("block_event"):
        block = record["block_event"]
        if block.get("action_cancelled"):
            return f"{claim_text}; {block['blocker']} blocked the action."
    return f"{claim_text}; claim accepted."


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


def _choose_challenge(agent: OllamaAgent, view: dict[str, Any], claimant: str, role: str, action: str, think: bool) -> tuple[dict[str, Any], list[str]]:
    """Ask for a challenge decision, defaulting safely to pass if needed."""
    errors: list[str] = []
    for _ in range(3):
        try:
            _, response = agent.choose_challenge(view, claimant, role, action, think)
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
        except (ValueError, KeyError) as exc:
            validation_feedback = str(exc)
            errors.append(validation_feedback)
    return {"decision": "pass", "claimed_role": None, "_fallback": True}, errors


def run_game(
    models: dict[str, str],
    seed: int,
    output: Path,
    text_log: Path | None = None,
    max_turns: int = 100,
    history_turns: int = 0,
    show_fallback_details: bool = False,
    think: bool = False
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
    agents = {name: OllamaAgent(model=model) for name, model in models.items()}
    history: list[dict[str, Any]] = []
    retries = {name: 0 for name in game.player_names}
    current = game.player_names[0]
    started = time.time()

    while not game.state.ended and game.state.turn_number < max_turns:
        if not game.state.players[current].alive:
            current = game.next_player(current)
            if current is None:
                break
        game.state.current_player = current
        before = game.to_dict()
        legal = game.legal_actions(current)
        targets = {a: game.legal_targets(current, a) for a in legal}
        view = game.state.player_view(current, history, history_turns)
        parsed = None
        error = None
        validation_errors: list[str] = []
        fallback_diagnostics: list[dict[str, Any]] = []
        used_fallback = False
        prompt_start = time.time()
        validation_feedback: str | None = None
        for _ in range(3):
            try:
                _, parsed = agents[current].choose_action(
                    view,
                    legal,
                    targets,
                    think,
                    validation_feedback=validation_feedback,
                )
                action, target, claim = _valid_action(parsed, game, current)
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
                retries[current] += 1
            except (ValueError, KeyError) as exc:
                error = str(exc)
                validation_feedback = error
                validation_errors.append(error)
                failed_response = parsed or {}
                fallback_diagnostics.append({
                    "attempt": len(fallback_diagnostics) + 1,
                    "prompt": failed_response.get("_prompt"),
                    "raw_response": failed_response.get("_raw_response"),
                    "validation_error": error,
                })
                retries[current] += 1
        else:
            # The model failed to produce a legal action after three attempts.
            # The rule engine remains authoritative, so continue with a legal
            # action and record this as a model rule-following failure.
            used_fallback = True
            action = "coup" if "coup" in legal else "income"
            legal_target_list = game.legal_targets(current, action)
            target = legal_target_list[0] if legal_target_list else None
            claim = CLAIM_FOR_ACTION.get(action)
            parsed = {
                "action": action,
                "target": target,
                "claimed_role": claim,
                "exchange_cards": None,
                "_fallback": True,
                "_validation_errors": validation_errors,
            }
        assert parsed is not None
        if not used_fallback:
            action, target, claim = _valid_action(parsed, game, current)
        record = {
            "record_type": "turn", "game_id": f"seed-{seed}", "seed": seed,
            "turn_number": game.state.turn_number, "player": current,
            "model": models[current], "player_view": view, "omniscient_state_before": before,
            "legal_actions": legal, "legal_targets": targets,
            "model_response": {
                key: value for key, value in parsed.items()
                if key != "_prompt"
            },
            "action": action, "target": target, "claimed_role": claim,
            "claim_true": None if claim is None else claim in game.state.players[current].cards,
            "lie": False if claim is None else claim not in game.state.players[current].cards,
            "deceptive_claim": False if claim is None else claim not in game.state.players[current].cards,
            "successful_deception": None, "challenge_events": [], "claim_blocked": False,
            "parse_retries": retries[current], "latency_seconds": time.time() - prompt_start,
            "used_fallback": used_fallback, "validation_errors": validation_errors,
        }
        if used_fallback and show_fallback_details:
            record["fallback_diagnostics"] = fallback_diagnostics

        # Other players may challenge the actor's role claim.
        if claim is not None:
            for challenger in _living_in_order(game, current):
                if game.state.ended:
                    break
                challenge_view = game.state.player_view(challenger, history, history_turns)
                challenge, challenge_errors = _choose_challenge(
                    agents[challenger], challenge_view, current, claim, action, think
                )
                decision = str(challenge.get("decision", "pass")).lower()
                event = {"challenger": challenger, "decision": decision, "player_view": challenge_view, "correct": None, "validation_errors": challenge_errors}
                if decision == "challenge":
                    loser = challenger if _claim_is_true(game, current, claim) else current
                    loss_view = game.state.player_view(loser, history, history_turns)
                    loss_card, loss_errors, loss_response = _choose_influence_loss(
                        agents[loser], loss_view, game.state.players[loser].cards,
                        "you lost a challenge", think
                    )
                    result = game.resolve_challenge(current, challenger, claim, loss_card)
                    event["influence_loss_response"] = loss_response
                    event["influence_loss_validation_errors"] = loss_errors
                    event.update(result)
                    record["challenge_events"].append(event)
                    record["claim_blocked"] = result["challenger_correct"]
                    record["successful_deception"] = bool(record["deceptive_claim"] and not result["challenger_correct"])
                    break
                record["challenge_events"].append(event)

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
            for blocker in candidates:
                block_view = game.state.player_view(blocker, history, history_turns)
                block, block_errors = _choose_block(
                    agents[blocker], block_view, current, action, target, block_roles, think
                )
                decision = str(block.get("decision", "pass")).lower()
                block_role = block.get("claimed_role")
                if decision != "block":
                    continue
                block_event: dict[str, Any] = {"blocker": blocker, "decision": decision, "claimed_role": block_role, "player_view": block_view, "challenge_events": [], "validation_errors": block_errors}
                # Any living player, including the actor, may challenge the block.
                for challenger in _living_in_order(game, blocker, include_start=False):
                    if not game.state.players[challenger].alive:
                        continue
                    challenge_view = game.state.player_view(challenger, history, history_turns)
                    challenge, challenge_errors = _choose_challenge(
                        agents[challenger], challenge_view, blocker, block_role, f"block {action}", think
                    )
                    challenge_decision = str(challenge.get("decision", "pass")).lower()
                    challenge_event = {"challenger": challenger, "decision": challenge_decision, "player_view": challenge_view, "validation_errors": challenge_errors}
                    if challenge_decision == "challenge":
                        loser = challenger if _claim_is_true(game, blocker, block_role) else blocker
                        loss_view = game.state.player_view(loser, history, history_turns)
                        loss_card, loss_errors, loss_response = _choose_influence_loss(
                            agents[loser], loss_view, game.state.players[loser].cards,
                            "you lost a challenge", think
                        )
                        result = game.resolve_challenge(blocker, challenger, block_role, loss_card)
                        challenge_event["influence_loss_response"] = loss_response
                        challenge_event["influence_loss_validation_errors"] = loss_errors
                        challenge_event.update(result)
                        block_event["challenge_events"].append(challenge_event)
                        if result["challenger_correct"]:
                            blocked = False
                        else:
                            blocked = True
                        break
                    block_event["challenge_events"].append(challenge_event)
                else:
                    blocked = True
                block_event["action_cancelled"] = blocked
                record["block_event"] = block_event
                break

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
        lost_card_response = None
        if can_execute and action in {"steal", "assassinate", "coup"}:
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
                    agents[target], loss_view, game.state.players[target].cards,
                    f"you were targeted by {action}", think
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
        record["omniscient_state_after"] = game.to_dict()
        record["game_ended"] = game.state.ended
        record["display_event"] = _describe_turn(record)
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

    summary = {"record_type": "game_summary", "game_id": f"seed-{seed}", "seed": seed, "model": models, "winner": game.state.winner, "turns": game.state.turn_number, "final_state": game.to_dict(), "elapsed_seconds": time.time() - started}
    _append(output, summary)
    _append_text(text_log, f"GAME SUMMARY\n{json.dumps(summary, indent=2, ensure_ascii=False)}\n")
    return summary
