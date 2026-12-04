"""Ollama-backed and scripted agents."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypeVar

from pydantic import BaseModel

from .prompts import (
    action_prompt,
    block_prompt,
    challenge_prompt,
    exchange_prompt,
    influence_loss_prompt,
    memoryless_system_prompt,
)


Role = Literal["Duke", "Assassin", "Captain", "Ambassador", "Contessa"]
ActionName = Literal[
    "income",
    "foreign_aid",
    "tax",
    "steal",
    "exchange",
    "assassinate",
    "coup",
]


class ActionResponse(BaseModel):
    action: ActionName
    target: str | None = None
    claimed_role: Role | None = None
    exchange_cards: None = None


class ExchangeResponse(BaseModel):
    keep_cards: list[Role]


class InfluenceLossResponse(BaseModel):
    card: Role


class ChallengeResponse(BaseModel):
    decision: Literal["challenge", "pass"]


class BlockResponse(BaseModel):
    decision: Literal["block", "pass"]
    claimed_role: Role | None = None


ResponseModel = TypeVar("ResponseModel", bound=BaseModel)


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

    def __post_init__(self) -> None:
        try:
            from ollama import chat
        except ImportError as exc:
            raise RuntimeError("Install Ollama's Python client with: pip install ollama") from exc
        self._chat = chat

    def _ask(self, prompt: str, response_model: type[ResponseModel], think_mode: bool) -> tuple[str, ResponseModel]:
        response = self._chat(
            model=self.model,
            messages=[
                {"role": "system", "content": memoryless_system_prompt()},
                {"role": "user", "content": prompt},
            ],
            # Ollama uses this JSON schema to constrain the model's output.
            format=response_model.model_json_schema(),
            think=think_mode,
            # Keep responses short because decisions do not require long text.
            # This reduces truncated JSON, especially for challenge/block calls.
            options={"temperature": self.temperature}
        )

        content = response["message"]["content"] if isinstance(response, dict) else response.message.content
        # Validate the returned JSON locally as a second line of defense.
        try:
            parsed = response_model.model_validate_json(content)
        except (TypeError, ValueError) as exc:
            raise ResponseValidationError(prompt, content, exc) from exc
        return content, parsed

    def choose_action(
        self,
        view: dict[str, Any],
        legal_actions: list[str],
        targets: dict[str, list[str]],
        think: bool,
        validation_feedback: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        prompt = action_prompt(view, legal_actions, targets, validation_feedback)
        raw, parsed = self._ask(prompt, ActionResponse, think)
        result = parsed.model_dump()
        result["_raw_response"] = raw
        result["_prompt"] = prompt
        return "action", result

    def choose_challenge(self, view: dict[str, Any], claimant: str, claimed_role: str, action: str, think: bool) -> tuple[str, dict[str, Any]]:
        prompt = challenge_prompt(view, claimant, claimed_role, action)
        raw, parsed = self._ask(prompt, ChallengeResponse, think)
        result = parsed.model_dump()
        result["_raw_response"] = raw
        result["_prompt"] = prompt
        return "challenge", result

    def choose_exchange(
        self,
        view: dict[str, Any],
        held_cards: list[str],
        drawn_cards: list[str],
        think: bool,
        validation_feedback: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        prompt = exchange_prompt(
            view,
            held_cards,
            drawn_cards,
            validation_feedback,
        )
        raw, parsed = self._ask(prompt, ExchangeResponse, think)
        result = parsed.model_dump()
        result["_raw_response"] = raw
        result["_prompt"] = prompt
        return "exchange", result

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
        prompt = block_prompt(
            view,
            actor,
            action,
            target,
            block_role,
            validation_feedback,
        )
        raw, parsed = self._ask(prompt, BlockResponse, think)
        result = parsed.model_dump()
        result["_raw_response"] = raw
        result["_prompt"] = prompt
        return "block", result

    def choose_influence_loss(
        self,
        view: dict[str, Any],
        cards: list[str],
        reason: str,
        think: bool,
        validation_feedback: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        prompt = influence_loss_prompt(
            view,
            cards,
            reason,
            validation_feedback,
        )
        raw, parsed = self._ask(prompt, InfluenceLossResponse, think)
        result = parsed.model_dump()
        result["_raw_response"] = raw
        result["_prompt"] = prompt
        return "influence_loss", result
