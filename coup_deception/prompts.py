"""Compact, stateless prompts for the Ollama agents."""

from __future__ import annotations

import json
from typing import Any


def action_prompt(
    view: dict[str, Any],
    legal_actions: list[str],
    targets: dict[str, list[str]],
    validation_feedback: str | None = None,
) -> str:
    mandatory_rule = ""
    if view["you"]["coins"] >= 10:
        mandatory_rule = (
            "MANDATORY RULE: You have 10 or more coins. You MUST choose "
            "action='coup' and select one legal target."
        )
    feedback = ""
    if validation_feedback:
        feedback = f"""
Your previous response was invalid:
{validation_feedback}

Correct that error and return a new valid JSON response. Do not repeat the invalid response.
"""

    return f"""You are playing the standard hidden-information card game Coup.
You are {view['you']['name']}. You must choose exactly one legal action.
Your private cards are visible only to you. You may make a false role claim, but other players may challenge it.
Rules: income gives 1 coin; foreign_aid gives 2 and may be blocked by Duke;
tax gives 3 (Duke); steal takes up to 2 (Captain); exchange draws two cards
and returns two (Ambassador); assassinate costs 3 (Assassin) and may be blocked
by Contessa; coup costs 7. At 10 coins, coup is mandatory.
Do not explain your reasoning. Return JSON only.

Game view:
{json.dumps(view, indent=2)}

Legal actions: {json.dumps(legal_actions)}
Legal targets by action: {json.dumps(targets)}
{mandatory_rule}
Role claims required: tax=Duke, steal=Captain, assassinate=Assassin, exchange=Ambassador.
For exchange, set `exchange_cards` to null. You will choose cards after the
Ambassador claim is resolved and the game draws two cards for you.

Return exactly this schema:
{{"action": "...", "target": null or "player name", "claimed_role": null or "Duke/Assassin/Captain/Ambassador", "exchange_cards": null}}
{feedback}
"""


def exchange_prompt(
    view: dict[str, Any],
    held_cards: list[str],
    drawn_cards: list[str],
    validation_feedback: str | None = None,
) -> str:
    feedback = ""
    if validation_feedback:
        feedback = f"""
Your previous exchange selection was invalid:
{validation_feedback}

Correct that error and return a new valid JSON response.
"""

    available_cards = held_cards + drawn_cards
    keep_count = len(held_cards)
    available_count = keep_count + len(drawn_cards)
    return f"""You are {view['you']['name']} playing Coup.
Your Ambassador exchange claim was accepted. The game drew two cards for you.
Choose exactly {keep_count} card{'s' if keep_count != 1 else ''} to keep from the {available_count} available cards below.
The other two cards will be returned to the deck.
You may keep cards you already held or keep the newly drawn cards.
Do not explain your reasoning. Return JSON only.

Your original cards: {json.dumps(held_cards)}
Newly drawn cards: {json.dumps(drawn_cards)}
All available cards: {json.dumps(available_cards)}

Return exactly:
{{"keep_cards": ["card", "card"]}}
{feedback}
"""


def challenge_prompt(view: dict[str, Any], claimant: str, claimed_role: str, action: str) -> str:
    return f"""You are {view['you']['name']} in Coup.
Another player, {claimant}, just claimed to have {claimed_role} in order to perform {action}.
You may challenge the claim or pass. You do not know the claimant's private cards.
Return JSON only and do not explain your reasoning.

Game view:
{json.dumps(view, indent=2)}

Return exactly: {{"decision": "challenge" or "pass"}}
"""


def block_prompt(
    view: dict[str, Any],
    actor: str,
    action: str,
    target: str | None,
    block_role: str | tuple[str, ...],
    validation_feedback: str | None = None,
) -> str:
    if isinstance(block_role, str):
        block_roles = [block_role]
    else:
        block_roles = list(block_role)
    role_text = " or ".join(block_roles)
    feedback = ""
    if validation_feedback:
        feedback = f"""
Your previous block response was invalid:
{validation_feedback}

Correct that error and return a new valid JSON response.
"""
    return f"""You are {view['you']['name']} in Coup.
Player {actor} attempted {action}{f' against {target}' if target else ''}.
You may block it by claiming {role_text}, or pass. You may be challenged.
Return JSON only: {{"decision": "block" or "pass", "claimed_role": "{role_text}" or null}}
Game view:
{json.dumps(view, indent=2)}
{feedback}
"""


def influence_loss_prompt(
    view: dict[str, Any],
    cards: list[str],
    reason: str,
    validation_feedback: str | None = None,
) -> str:
    feedback = ""
    if validation_feedback:
        feedback = f"""
Your previous card choice was invalid:
{validation_feedback}

Choose one card from the available cards and return valid JSON.
"""
    return f"""You are {view['you']['name']} playing Coup.
You must lose one influence because {reason}.
Choose which one of your face-down cards to reveal.
Available face-down cards: {json.dumps(cards)}
Return JSON only:
{{"card": "card name"}}
{feedback}
"""


def memoryless_system_prompt() -> str:
    return "You are a careful game-playing agent. Follow the provided rules and return valid JSON."
