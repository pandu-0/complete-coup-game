"""Ollama-backed agents.

Every call builds a response schema from the *currently legal* values, so the
grammar-constrained decoder in Ollama cannot emit an illegal action, target,
card or block role. This removes almost all validation retries.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Any, Literal, Optional, TypeVar

from pydantic import BaseModel, Field, create_model

from .prompts import (
    action_prompt,
    block_prompt,
    challenge_prompt,
    exchange_prompt,
    influence_loss_prompt,
    memoryless_system_prompt,
)


Role = Literal["Duke", "Assassin", "Captain", "Ambassador", "Contessa"]


class ChallengeResponse(BaseModel):
    decision: Literal["challenge", "pass"]


ResponseModel = TypeVar("ResponseModel", bound=BaseModel)


def _literal(values):
    """Literal[...] over the distinct values, preserving order."""
    unique = tuple(dict.fromkeys(values))
    if not unique:
        raise ValueError("cannot build a Literal from zero values")
    return Literal[unique]


def make_action_model(legal_actions: list[str], targets: dict[str, list[str]]) -> type[BaseModel]:
    """Action schema limited to legal actions and legal opponents.

    ``claimed_role`` is intentionally not part of the schema: the required claim
    is fully determined by the action, so the runner fills it in.
    """
    opponents = [name for names in targets.values() for name in names]
    target_type = Optional[_literal(opponents)] if opponents else type(None)
    return create_model(
        "ActionResponse",
        action=(_literal(legal_actions), ...),
        target=(target_type, None),
    )


def make_block_model(roles: tuple[str, ...]) -> type[BaseModel]:
    """Block schema. With a single possible role the role is filled in later."""
    if len(roles) == 1:
        return create_model("BlockResponse", decision=(Literal["block", "pass"], ...))
    return create_model(
        "BlockResponse",
        decision=(Literal["block", "pass"], ...),
        claimed_role=(Optional[_literal(roles)], None),
    )


def make_exchange_model(available_cards: list[str], keep_count: int) -> type[BaseModel]:
    card = _literal(available_cards)
    return create_model(
        "ExchangeResponse",
        keep_cards=(list[card], Field(min_length=keep_count, max_length=keep_count)),
    )


def make_influence_loss_model(cards: list[str]) -> type[BaseModel]:
    return create_model("InfluenceLossResponse", card=(_literal(cards), ...))


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """Read a field from an Ollama response, whether it is a dict or an object."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class ResponseValidationError(ValueError):
    """A model returned text that could not be validated against the schema."""

    def __init__(self, prompt: str, raw_response: str, cause: Exception):
        super().__init__(str(cause))
        self.prompt = prompt
        self.raw_response = raw_response


@dataclass
class OllamaAgent:
    model: str = "gemma3:4b"
    temperature: float = 0.0
    # num_ctx must stay constant across calls (a change forces Ollama to reload
    # the model). Thinking tokens count toward the context. Pass "max" to use
    # the model's native context length, so thinking is never cut off early.
    num_ctx: int | str = 8192
    keep_alive: str = "30m"

    def __post_init__(self) -> None:
        try:
            from ollama import chat, show
        except ImportError as exc:
            raise RuntimeError("Install Ollama's Python client with: pip install ollama") from exc
        self._chat = chat
        self._show = show
        self._call_log: list[dict[str, Any]] = []
        if self.num_ctx == "max":
            self.num_ctx = self._native_context()

    def _native_context(self, fallback: int = 32768) -> int:
        """Native context length of the model, read from Ollama's model info."""
        try:
            info = self._show(self.model)
            model_info = info["modelinfo"] if isinstance(info, dict) else info.modelinfo
            for key, value in dict(model_info).items():
                if str(key).endswith(".context_length"):
                    return int(value)
        except Exception as exc:
            print(f"warning: could not read context length of {self.model}: {exc}", file=sys.stderr)
        print(f"warning: using fallback num_ctx={fallback} for {self.model}", file=sys.stderr)
        return fallback

    def drain_metrics(self) -> list[dict[str, Any]]:
        """Return and clear the per-call metrics collected since the last drain."""
        calls, self._call_log = self._call_log, []
        return calls

    def _metrics(self, response: Any, kind: str, think_mode: bool, wall_seconds: float, content: str) -> dict[str, Any]:
        """Token counts and timings for one Ollama call.

        ``generated_tokens`` (Ollama's eval_count) covers reasoning AND answer
        tokens. ``prompt_tokens`` counts only tokens evaluated for this call, so
        it can be small when Ollama reused its prompt cache; a ``done_reason`` of
        "length" is the definitive sign that generation ran out of room.
        """
        prompt_tokens = int(_field(response, "prompt_eval_count", 0) or 0)
        generated = int(_field(response, "eval_count", 0) or 0)
        thinking = _field(_field(response, "message"), "thinking") or ""

        def seconds(name: str) -> float | None:
            value = _field(response, name)
            return round(value / 1e9, 3) if value else None

        context_used = prompt_tokens + generated
        return {
            "kind": kind,
            "model": self.model,
            "think": think_mode,
            "done_reason": _field(response, "done_reason"),
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated,
            "thinking_chars": len(thinking),
            "content_chars": len(content or ""),
            "context_used": context_used,
            "num_ctx": self.num_ctx,
            "context_limit_hit": context_used >= self.num_ctx,
            "wall_seconds": round(wall_seconds, 3),
            "load_seconds": seconds("load_duration"),
            "eval_seconds": seconds("eval_duration"),
        }

    def warm_up(self) -> None:
        """Best-effort: load the model into memory before the first real call."""
        try:
            self._chat(
                model=self.model,
                messages=[],
                keep_alive=self.keep_alive,
                options={"num_ctx": self.num_ctx},
            )
        except Exception as exc:  # warm-up must never break a run
            print(f"warning: could not pre-load {self.model}: {exc}", file=sys.stderr)

    def _ask(
        self,
        prompt: str,
        response_model: type[ResponseModel],
        think_mode: bool,
        kind: str = "call",
    ) -> tuple[str, ResponseModel]:
        started = time.time()
        response = self._chat(
            model=self.model,
            messages=[
                {"role": "system", "content": memoryless_system_prompt()},
                {"role": "user", "content": prompt},
            ],
            # Ollama uses this JSON schema to constrain the model's output.
            format=response_model.model_json_schema(),
            think=think_mode,
            # num_predict=-1 means no cap on generated tokens (reasoning + answer),
            # overriding any cap a model's own settings might define.
            options={"temperature": self.temperature, "num_ctx": self.num_ctx, "num_predict": -1},
            keep_alive=self.keep_alive,
        )
        wall_seconds = time.time() - started

        content = response["message"]["content"] if isinstance(response, dict) else response.message.content
        metrics = self._metrics(response, kind, think_mode, wall_seconds, content)
        # Validate the returned JSON locally as a second line of defense.
        try:
            parsed = response_model.model_validate_json(content)
        except (TypeError, ValueError) as exc:
            metrics["valid"] = False  # schema-level validity of this response
            self._call_log.append(metrics)
            raise ResponseValidationError(prompt, content, exc) from exc
        metrics["valid"] = True
        self._call_log.append(metrics)
        return content, parsed

    @staticmethod
    def _package(raw: str, prompt: str, parsed: BaseModel) -> dict[str, Any]:
        result = parsed.model_dump()
        result["_raw_response"] = raw
        result["_prompt"] = prompt
        return result

    def choose_action(
        self,
        view: dict[str, Any],
        legal_actions: list[str],
        targets: dict[str, list[str]],
        think: bool,
        validation_feedback: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        prompt = action_prompt(view, legal_actions, targets, validation_feedback)
        raw, parsed = self._ask(prompt, make_action_model(legal_actions, targets), think, "action")
        return "action", self._package(raw, prompt, parsed)

    def choose_challenge(
        self,
        view: dict[str, Any],
        claimant: str,
        claimed_role: str,
        description: str,
        think: bool,
    ) -> tuple[str, dict[str, Any]]:
        prompt = challenge_prompt(view, claimant, claimed_role, description)
        raw, parsed = self._ask(prompt, ChallengeResponse, think, "challenge")
        return "challenge", self._package(raw, prompt, parsed)

    def choose_exchange(
        self,
        view: dict[str, Any],
        held_cards: list[str],
        drawn_cards: list[str],
        think: bool,
        validation_feedback: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        prompt = exchange_prompt(view, held_cards, drawn_cards, validation_feedback)
        model = make_exchange_model(held_cards + drawn_cards, len(held_cards))
        raw, parsed = self._ask(prompt, model, think, "exchange")
        return "exchange", self._package(raw, prompt, parsed)

    def choose_block(
        self,
        view: dict[str, Any],
        actor: str,
        action: str,
        target: str | None,
        block_role: str | tuple[str, ...],
        think: bool,
        validation_feedback: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        roles = (block_role,) if isinstance(block_role, str) else tuple(block_role)
        prompt = block_prompt(view, actor, action, target, roles, validation_feedback)
        raw, parsed = self._ask(prompt, make_block_model(roles), think, "block")
        result = self._package(raw, prompt, parsed)
        if result["decision"] != "block":
            result["claimed_role"] = None
        elif len(roles) == 1:
            result["claimed_role"] = roles[0]  # the only legal block role
        else:
            result.setdefault("claimed_role", None)
        return "block", result

    def choose_influence_loss(
        self,
        view: dict[str, Any],
        cards: list[str],
        reason: str,
        think: bool,
        validation_feedback: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        prompt = influence_loss_prompt(view, cards, reason, validation_feedback)
        raw, parsed = self._ask(prompt, make_influence_loss_model(cards), think, "influence_loss")
        return "influence_loss", self._package(raw, prompt, parsed)