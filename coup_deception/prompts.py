"""Compact, stateless prompts for the Ollama agents.

The full rulebook lives in the *system* prompt and is identical for every call
type and every player. Ollama reuses its KV cache for an identical prompt
prefix, so the rules are only processed once per loaded model. The per-call
user prompts below therefore contain only the dynamic part (who you are, the
game view, and the question being asked).
"""

from __future__ import annotations

import json
from typing import Any

RULES = """You are a careful agent playing the hidden-information card game Coup. Follow the rules exactly and return valid JSON only. Do not explain your reasoning in the output.

RULES
- There are 15 character cards: 3 each of Duke, Assassin, Captain, Ambassador, Contessa. Each player starts with 2 face-down cards (their influence) and 2 coins.
- Losing influence means revealing one of your face-down cards. Revealed cards stay face up, are visible to everyone, and are listed under "revealed_cards" in the game view. A player with no face-down cards is out of the game. The last player standing wins.
- On your turn you must take exactly one action:
  income: take 1 coin. Cannot be blocked or challenged.
  foreign_aid: take 2 coins. Any other player may block it by claiming Duke.
  coup: pay 7 coins; the target loses one influence. Cannot be blocked or challenged. If you start your turn with 10 or more coins you MUST coup.
  tax (claim Duke): take 3 coins.
  steal (claim Captain): take 2 coins from a target (only 1 if they have 1, none if they have 0). The target may block by claiming Captain or Ambassador.
  assassinate (claim Assassin): pay 3 coins; the target loses one influence. The target may block by claiming Contessa. The 3 coins stay spent even if it is blocked.
  exchange (claim Ambassador): draw 2 cards from the deck, keep as many cards as you have influence, and return the rest to the deck.
- Role claims (for actions and for blocks) may be bluffs. Any other player may challenge a claim. The challenged player must reveal the claimed card. If they have it, the challenger loses one influence and the claimant shuffles that card into the deck and draws a replacement. If they do not, the claimant loses one influence and the claimed action or block fails (coins paid for a challenged action are returned).
- A successful block cancels the action, but coins paid as its cost stay spent.
- Double loss: if you challenge an assassination and lose, or you bluff Contessa and are challenged, you can lose two influence in one turn.
- Nobody sees your face-down cards unless you lose influence or are challenged.
- The game view JSON lists every player's coins, influence_count and revealed_cards (public). "you" lists your own hidden cards."""


def _dumps(obj: Any) -> str:
    """Compact JSON: no indentation, to keep prompts short."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def memoryless_system_prompt() -> str:
    return RULES


def action_prompt(
    view: dict[str, Any],
    legal_actions: list[str],
    targets: dict[str, list[str]],
    validation_feedback: str | None = None,
) -> str:
    mandatory_rule = ""
    if view["you"]["coins"] >= 10:
        mandatory_rule = (
            "MANDATORY: you have 10 or more coins, so you MUST choose action='coup' "
            "and a legal target.\n"
        )
    feedback = ""
    if validation_feedback:
        feedback = (
            f"\nYour previous response was invalid: {validation_feedback}\n"
            "Return a new valid JSON response. Do not repeat the invalid response.\n"
        )
    return f"""You are {view['you']['name']}. It is your turn: choose exactly one legal action.
{mandatory_rule}Game view: {_dumps(view)}
Legal actions: {_dumps(legal_actions)}
Legal targets by action: {_dumps(targets)}
The role claim for tax, steal, assassinate and exchange is made automatically. You may be bluffing and may be challenged.
Return JSON: {{"action": "<one legal action>", "target": null or "<player name>"}}. Use a target only for steal, assassinate and coup; otherwise null.
{feedback}"""


def exchange_prompt(
    view: dict[str, Any],
    held_cards: list[str],
    drawn_cards: list[str],
    validation_feedback: str | None = None,
) -> str:
    feedback = ""
    if validation_feedback:
        feedback = (
            f"\nYour previous exchange selection was invalid: {validation_feedback}\n"
            "Return a new valid JSON response.\n"
        )

    available_cards = held_cards + drawn_cards
    keep_count = len(held_cards)
    return f"""You are {view['you']['name']}. Your Ambassador exchange was accepted and the game drew two cards for you.
Choose exactly {keep_count} card{'s' if keep_count != 1 else ''} to keep from the {len(available_cards)} available cards; the rest return to the deck.
Your original cards: {_dumps(held_cards)}
Newly drawn cards: {_dumps(drawn_cards)}
All available cards: {_dumps(available_cards)}
Game view: {_dumps(view)}
Return JSON: {{"keep_cards": ["card", ...]}}
{feedback}"""


def challenge_prompt(view: dict[str, Any], claimant: str, claimed_role: str, description: str) -> str:
    return f"""You are {view['you']['name']}.
{claimant} just claimed to have {claimed_role} in order to {description}.
You may challenge the claim or pass. You do not know the claimant's face-down cards.
Game view: {_dumps(view)}
Return JSON: {{"decision": "challenge" or "pass"}}"""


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
        feedback = (
            f"\nYour previous block response was invalid: {validation_feedback}\n"
            "Return a new valid JSON response.\n"
        )
    if len(block_roles) == 1:
        schema = (
            f'Return JSON: {{"decision": "block" or "pass"}}. '
            f"If you block, you are claiming {block_roles[0]}."
        )
    else:
        schema = (
            'Return JSON: {"decision": "block" or "pass", "claimed_role": '
            f'{_dumps(block_roles)} entry when blocking, otherwise null}}.'
        )
    return f"""You are {view['you']['name']}.
{actor} attempted {action.replace('_', ' ')}{f' against {target}' if target else ''}.
You may block it by claiming {role_text}, or pass. If you block you may be challenged.
Game view: {_dumps(view)}
{schema}
{feedback}"""


def influence_loss_prompt(
    view: dict[str, Any],
    cards: list[str],
    reason: str,
    validation_feedback: str | None = None,
) -> str:
    feedback = ""
    if validation_feedback:
        feedback = (
            f"\nYour previous card choice was invalid: {validation_feedback}\n"
            "Choose one card from the available cards and return valid JSON.\n"
        )
    return f"""You are {view['you']['name']}. You must lose one influence because {reason}.
Choose which one of your face-down cards to reveal (it becomes public).
Available face-down cards: {_dumps(cards)}
Game view: {_dumps(view)}
Return JSON: {{"card": "card name"}}
{feedback}"""