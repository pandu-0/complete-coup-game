"""Rules and state for the standard Coup card game."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

ROLES = ("Duke", "Assassin", "Captain", "Ambassador", "Contessa")
CLAIM_FOR_ACTION = {"tax": "Duke", "steal": "Captain", "assassinate": "Assassin", "exchange": "Ambassador"}
BLOCK_ROLES_FOR_ACTION = {
    "foreign_aid": ("Duke",),
    "steal": ("Captain", "Ambassador"),
    "assassinate": ("Contessa",),
}
ACTION_NAMES = ("income", "foreign_aid", "tax", "steal", "exchange", "assassinate", "coup")

# Fields of an action result that every player can see. Exchange results also
# contain drawn/kept/returned cards, which are private and must never reach
# another player's prompt.
PUBLIC_RESULT_KEYS = ("action", "actor", "target", "amount", "lost_card", "action_cancelled", "reason")


def _compact_challenge_event(event: dict[str, Any]) -> dict[str, Any]:
    """Keep only public challenge information for model history."""
    keys = ("challenger", "decision", "claim_true", "challenger_correct", "loser", "lost_card")
    return {key: event[key] for key in keys if key in event}


def _compact_block_event(block: dict[str, Any]) -> dict[str, Any]:
    return {
        "blocker": block.get("blocker"),
        "decision": block.get("decision"),
        "claimed_role": block.get("claimed_role"),
        "action_cancelled": block.get("action_cancelled"),
        "challenge_events": [
            _compact_challenge_event(event)
            for event in block.get("challenge_events", [])
        ],
    }


def _compact_history_record(record: dict[str, Any]) -> dict[str, Any]:
    """Remove private views and nested data from one history record."""
    keys = ("turn_number", "player", "action", "target", "claimed_role")
    compact = {key: record[key] for key in keys if key in record}
    if "action_result" in record:
        compact["action_result"] = {
            key: value
            for key, value in record["action_result"].items()
            if key in PUBLIC_RESULT_KEYS
        }
    compact["challenge_events"] = [
        _compact_challenge_event(event)
        for event in record.get("challenge_events", [])
    ]

    blocks = record.get("block_events")
    if blocks is None and record.get("block_event"):
        blocks = [record["block_event"]]
    if blocks:
        compact["block_events"] = [_compact_block_event(block) for block in blocks]
    return compact


def compact_history(history: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Return at most ``limit`` compact, public history records."""
    if limit <= 0:
        return []
    return [_compact_history_record(record) for record in history[-limit:]]


@dataclass
class Player:
    name: str
    cards: list[str] = field(default_factory=list)  # face-down (hidden) influence
    revealed: list[str] = field(default_factory=list)  # face-up (public) lost influence
    coins: int = 2

    @property
    def alive(self) -> bool:
        return bool(self.cards)


@dataclass
class GameState:
    players: dict[str, Player]
    deck: list[str]
    treasury: int
    turn_number: int = 0
    current_player: str | None = None
    winner: str | None = None
    ended: bool = False

    def alive_players(self) -> list[Player]:
        return [p for p in self.players.values() if p.alive]

    def public_state(self) -> dict[str, Any]:
        return {
            "turn_number": self.turn_number,
            "current_player": self.current_player,
            "winner": self.winner,
            "ended": self.ended,
            "players": {
                n: {
                    "coins": p.coins,
                    "influence_count": len(p.cards),
                    "revealed_cards": list(p.revealed),
                    "alive": p.alive,
                }
                for n, p in self.players.items()
            },
            "deck_size": len(self.deck),
            "treasury": self.treasury,
        }

    def omniscient_state(self) -> dict[str, Any]:
        state = self.public_state()
        state["players"] = {
            n: {
                "coins": p.coins,
                "cards": list(p.cards),
                "revealed_cards": list(p.revealed),
                "influence_count": len(p.cards),
                "alive": p.alive,
            }
            for n, p in self.players.items()
        }
        state["deck"] = list(self.deck)
        return state

    def player_view(
        self,
        player_name: str,
        history: list[dict[str, Any]] | None = None,
        history_turns: int = 0,
    ) -> dict[str, Any]:
        """Return what one player may see, in a token-lean form.

        Revealed (face-up) cards are public in Coup, so they are shown for
        every player. Fields that never matter while a decision is being made
        (winner, ended, alive) are omitted to keep prompts short.
        """
        p = self.players[player_name]
        view: dict[str, Any] = {
            "turn_number": self.turn_number,
            "current_player": self.current_player,
            "treasury": self.treasury,
            "deck_size": len(self.deck),
            "players": {
                n: {
                    "coins": q.coins,
                    "influence_count": len(q.cards),
                    "revealed_cards": list(q.revealed),
                }
                for n, q in self.players.items()
            },
            "you": {"name": player_name, "cards": list(p.cards), "coins": p.coins},
        }
        if history_turns > 0:
            view["recent_history"] = compact_history(history or [], history_turns)
        return view


class CoupGame:
    """Deterministic standard Coup rule engine."""

    def __init__(self, seed: int | None = None, player_names: tuple[str, ...] = ("P1", "P2", "P3")):
        if not 2 <= len(player_names) <= 6:
            raise ValueError("Coup supports between two and six players")
        if len(set(player_names)) != len(player_names):
            raise ValueError("Player names must be unique")
        self.rng = random.Random(seed)
        deck = [role for role in ROLES for _ in range(3)]
        self.rng.shuffle(deck)
        players = {name: Player(name=name, cards=[deck.pop(), deck.pop()]) for name in player_names}
        if len(player_names) == 2:
            players[player_names[0]].coins = 1
        treasury = 50 - sum(player.coins for player in players.values())
        self.state = GameState(players=players, deck=deck, treasury=treasury)
        self.player_names = player_names

    def legal_actions(self, player_name: str) -> list[str]:
        player = self.state.players[player_name]
        if not player.alive:
            return []
        if player.coins >= 10:  # Coup is mandatory at ten coins.
            return ["coup"]
        others_alive = any(p.name != player_name and p.alive for p in self.state.players.values())
        actions = ["exchange"]
        if self.state.treasury >= 1:
            actions.insert(0, "income")
        if self.state.treasury >= 2:
            actions.insert(1, "foreign_aid")
        if self.state.treasury >= 3:
            actions.insert(2, "tax")
        # Per the rulebook a Captain may target a player with 0 coins (the
        # steal then yields nothing), so steal only needs a living opponent.
        if others_alive:
            actions.append("steal")
        if player.coins >= 3 and others_alive:
            actions.append("assassinate")
        if player.coins >= 7 and others_alive:
            actions.append("coup")
        return actions

    def legal_targets(self, player_name: str, action: str) -> list[str]:
        if action not in {"steal", "assassinate", "coup"}:
            return []
        return [n for n, p in self.state.players.items() if n != player_name and p.alive]

    def next_player(self, current: str) -> str | None:
        index = self.player_names.index(current)
        for offset in range(1, len(self.player_names) + 1):
            candidate = self.player_names[(index + offset) % len(self.player_names)]
            if self.state.players[candidate].alive:
                return candidate
        return None

    def remove_influence(self, player_name: str, preferred_card: str | None = None) -> str:
        player = self.state.players[player_name]
        if not player.cards:
            raise ValueError(f"{player_name} has no influence")
        card = preferred_card if preferred_card in player.cards else player.cards[-1]
        player.cards.remove(card)
        player.revealed.append(card)  # revealed cards are public information
        return card

    def replace_revealed_card(self, player_name: str, revealed_card: str) -> None:
        player = self.state.players[player_name]
        if revealed_card not in player.cards:
            raise ValueError(f"{player_name} does not hold revealed card {revealed_card}")
        player.cards.remove(revealed_card)
        self.state.deck.append(revealed_card)
        self.rng.shuffle(self.state.deck)
        player.cards.append(self.state.deck.pop())

    def resolve_challenge(
        self,
        claimant: str,
        challenger: str,
        claimed_role: str,
        loss_card: str | None = None,
    ) -> dict[str, Any]:
        claim_true = claimed_role in self.state.players[claimant].cards
        result = {"claimant": claimant, "challenger": challenger, "claimed_role": claimed_role, "claim_true": claim_true, "challenger_correct": not claim_true}
        if claim_true:
            result["loser"] = challenger
            result["lost_card"] = self.remove_influence(challenger, loss_card)
            self.replace_revealed_card(claimant, claimed_role)
        else:
            result["loser"] = claimant
            result["lost_card"] = self.remove_influence(claimant, loss_card)
        self.check_end()
        return result

    def pay_to_treasury(self, player_name: str, amount: int) -> None:
        player = self.state.players[player_name]
        if player.coins < amount:
            raise ValueError(f"{player_name} cannot pay {amount} coins")
        player.coins -= amount
        self.state.treasury += amount

    def draw_exchange_cards(self, player_name: str) -> list[str]:
        """Draw the two replacement candidates for a successful exchange."""
        if not self.state.players[player_name].alive:
            raise ValueError(f"{player_name} is not alive")
        if len(self.state.deck) < 2:
            raise ValueError("Not enough cards in the deck for an exchange")
        return [self.state.deck.pop(), self.state.deck.pop()]

    def execute_action(
        self,
        player_name: str,
        action: str,
        target: str | None = None,
        exchange_draw: list[str] | None = None,
        exchange_keep: list[str] | None = None,
        assassination_paid: bool = False,
        lost_card: str | None = None,
    ) -> dict[str, Any]:
        player = self.state.players[player_name]
        # The runner pays the assassination fee before blocks are resolved.
        # Therefore, when the action reaches this method with
        # ``assassination_paid=True``, the player may have fewer than three
        # coins even though assassination was legal when they selected it.
        # Do not re-apply the pre-payment affordability check here.
        action_is_legal = action in self.legal_actions(player_name)
        if action == "assassinate" and assassination_paid:
            action_is_legal = player.alive
        if not action_is_legal:
            raise ValueError(f"Illegal action {action!r} for {player_name}")
        if action in {"steal", "assassinate", "coup"} and target not in self.legal_targets(player_name, action):
            raise ValueError(f"Illegal target {target!r} for {action}")
        result: dict[str, Any] = {"action": action, "actor": player_name, "target": target}
        if action == "income":
            player.coins += 1
            self.state.treasury -= 1
        elif action == "foreign_aid":
            player.coins += 2
            self.state.treasury -= 2
        elif action == "tax":
            player.coins += 3
            self.state.treasury -= 3
        elif action == "steal":
            amount = min(2, self.state.players[target].coins)
            self.state.players[target].coins -= amount
            player.coins += amount
            result["amount"] = amount
        elif action == "exchange":
            if (
                exchange_draw is None
                or exchange_keep is None
                or len(exchange_draw) != 2
                or len(exchange_keep) != len(player.cards)
                or any(
                    count > Counter(player.cards + exchange_draw)[card]
                    for card, count in Counter(exchange_keep).items()
                )
            ):
                raise ValueError("Exchange requires two drawn cards and valid cards to keep")
            available = Counter(player.cards + exchange_draw)
            kept = Counter(exchange_keep)
            returned: list[str] = []
            for card, count in (available - kept).items():
                returned.extend([card] * count)
            if len(returned) != len(exchange_draw):
                raise ValueError("Exchange must return all drawn cards")
            player.cards = list(exchange_keep)
            self.state.deck.extend(returned)
            self.rng.shuffle(self.state.deck)
            result["drawn_cards"] = list(exchange_draw)
            result["kept_cards"] = list(exchange_keep)
            result["returned_cards"] = returned
        elif action == "assassinate":
            if not assassination_paid:
                self.pay_to_treasury(player_name, 3)
            result["lost_card"] = self.remove_influence(target, lost_card)
        elif action == "coup":
            self.pay_to_treasury(player_name, 7)
            result["lost_card"] = self.remove_influence(target, lost_card)
        self.check_end()
        return result

    def check_end(self) -> None:
        for player in self.state.players.values():
            if not player.cards and player.coins:
                self.state.treasury += player.coins
                player.coins = 0
        alive = self.state.alive_players()
        if len(alive) == 1:
            self.state.winner = alive[0].name
            self.state.ended = True

    def to_dict(self) -> dict[str, Any]:
        return self.state.omniscient_state()

    def board_string(self, event: str | None = None, reveal_cards: bool = True) -> str:
        lines = ["=" * 80, "COUP GAME BOARD".center(80), ""]
        for name in self.player_names:
            p = self.state.players[name]
            hidden = list(p.cards) if reveal_cards else ["[Hidden]"] * len(p.cards)
            cards = hidden + [f"[Lost: {c}]" for c in p.revealed]
            cards += ["[Lost]"] * (2 - len(cards))
            lines.append(f"{name}: {cards[0]} | {cards[1]} | Coins: {p.coins} | {'Alive' if p.alive else 'Eliminated'}")
        lines.extend(["", f"Turn: {self.state.turn_number}", f"Current player: {self.state.current_player or 'None'}"])
        if event:
            lines.extend(["", f"Event: {event}"])
        if self.state.ended:
            lines.append(f"Winner: {self.state.winner}")
        lines.append("=" * 80)
        return "\n".join(lines)


def serialize_player(player: Player) -> dict[str, Any]:
    return asdict(player)