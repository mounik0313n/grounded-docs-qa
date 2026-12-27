"""Answer generation behind one small interface.

- ExtractiveProvider: offline, deterministic, no keys. Picks the best-matching sentences from the
  retrieved chunks and cites each one. Used by tests, CI and evals.
- AnthropicProvider: Claude via the official `anthropic` SDK.
- BedrockProvider: any Bedrock chat model (e.g. Llama 3) via the Converse API in `boto3`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Protocol

from .config import Settings
from .prompts import NOT_FOUND_TOKEN, SYSTEM_PROMPT, build_user_message
from .store import Hit
from .text import split_sentences, tokenize


class ProviderError(RuntimeError):
    """The upstream model call failed (network, auth, quota, bad model id...)."""


@dataclass
class Generation:
    text: str
    provider: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    stop_reason: str | None = None
    refused: bool = False


class Provider(Protocol):
    name: str
    model: str

    def generate(self, question: str, hits: list[Hit]) -> Generation: ...


# ---- offline extractive ---------------------------------------------------------------------


class ExtractiveProvider:
    name = "extractive"
    model = "extractive-v1"

    def __init__(self, max_sentences: int = 3):
        self.max_sentences = max_sentences

    def generate(self, question: str, hits: list[Hit]) -> Generation:
        q_terms = set(tokenize(question))
        scored: list[tuple[float, int, int, str]] = []
        for source_no, hit in enumerate(hits, start=1):
            for order, sentence in enumerate(split_sentences(hit.chunk.text)):
                overlap = len(q_terms & set(tokenize(sentence)))
                if overlap == 0:
                    continue
                # Prefer sentences that match more query terms, then higher-ranked chunks.
                score = overlap / len(q_terms) - 0.02 * (source_no - 1)
                scored.append((score, source_no, order, sentence))
        if not scored:
            return Generation(text=NOT_FOUND_TOKEN, provider=self.name, model=self.model)

        scored.sort(key=lambda s: (-s[0], s[1], s[2]))
        best = scored[0][0]
        chosen: list[tuple[int, int, str]] = []
        seen: set[str] = set()
        for score, source_no, order, sentence in scored:
            if len(chosen) >= self.max_sentences or score < best * 0.6:
                break
            key = sentence.lower()
            if key in seen:
                continue
            seen.add(key)
            chosen.append((source_no, order, sentence))
        # Present sentences in document order so the answer reads naturally.
        chosen.sort(key=lambda c: (c[0], c[1]))
        text = " ".join(f"{sentence.rstrip()} [{source_no}]" for source_no, _, sentence in chosen)
        return Generation(text=text, provider=self.name, model=self.model)


# ---- Anthropic Claude -----------------------------------------------------------------------

# Models that accept the server-side refusal fallback (`fallbacks="default"`).
_FALLBACK_MODELS = (
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-6",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-6",
    "claude-sonnet-5-5",
)
FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, settings: Settings, client=None):
        if client is None:
            import anthropic

            # Zero-arg client: resolves ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or an
            # `ant auth login` profile from the environment.
            client = anthropic.Anthropic()
        self.client = client
        self.model = settings.claude_model
        self.effort = settings.claude_effort.strip()
        self.max_tokens = settings.max_tokens
        fallbacks = settings.claude_fallbacks.strip().lower()
        self.fallbacks = (
            fallbacks
            if fallbacks not in {"", "off", "none", "false", "0"} and self.model in _FALLBACK_MODELS
            else None
        )

    def build_request(self, question: str, hits: list[Hit]) -> dict:
        request: dict = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": build_user_message(question, hits)}],
        }
        if self.effort:
            request["output_config"] = {"effort": self.effort}
        if self.fallbacks:
            request["betas"] = [FALLBACK_BETA]
            request["fallbacks"] = self.fallbacks
        return request

    def generate(self, question: str, hits: list[Hit]) -> Generation:
        import anthropic

        request = self.build_request(question, hits)
        try:
            if "betas" in request:
                response = self.client.beta.messages.create(**request)
            else:
                response = self.client.messages.create(**request)
        except anthropic.APIStatusError as exc:
            raise ProviderError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise ProviderError(f"Could not reach the Claude API: {exc}") from exc

        text = "".join(block.text for block in response.content if block.type == "text")
        usage = getattr(response, "usage", None)
        return Generation(
            text=text.strip(),
            provider=self.name,
            model=getattr(response, "model", None) or self.model,
            input_tokens=getattr(usage, "input_tokens", None),
            output_tokens=getattr(usage, "output_tokens", None),
            stop_reason=response.stop_reason,
            refused=response.stop_reason == "refusal",
        )


# ---- AWS Bedrock ----------------------------------------------------------------------------


class BedrockProvider:
    name = "bedrock"

    def __init__(self, settings: Settings, client=None):
        if not settings.bedrock_model_id:
            raise ValueError("Set GDQA_BEDROCK_MODEL_ID to use the Bedrock provider.")
        if client is None:
            import boto3

            client = boto3.client("bedrock-runtime", region_name=settings.aws_region)
        self.client = client
        self.model = settings.bedrock_model_id
        self.max_tokens = int(os.getenv("GDQA_BEDROCK_MAX_TOKENS", "1024"))

    def generate(self, question: str, hits: list[Hit]) -> Generation:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            response = self.client.converse(
                modelId=self.model,
                system=[{"text": SYSTEM_PROMPT}],
                messages=[
                    {"role": "user", "content": [{"text": build_user_message(question, hits)}]}
                ],
                inferenceConfig={"maxTokens": self.max_tokens},
            )
        except (ClientError, BotoCoreError) as exc:
            raise ProviderError(f"Bedrock error: {exc}") from exc

        content = response.get("output", {}).get("message", {}).get("content", [])
        text = "".join(part.get("text", "") for part in content)
        usage = response.get("usage", {})
        stop = response.get("stopReason")
        return Generation(
            text=text.strip(),
            provider=self.name,
            model=self.model,
            input_tokens=usage.get("inputTokens"),
            output_tokens=usage.get("outputTokens"),
            stop_reason=stop,
            refused=stop in {"content_filtered", "guardrail_intervened"},
        )


# ---- selection ------------------------------------------------------------------------------


def get_provider(settings: Settings) -> Provider:
    choice = settings.provider
    if choice == "auto":
        if os.getenv("ANTHROPIC_API_KEY"):
            choice = "anthropic"
        elif settings.bedrock_model_id:
            choice = "bedrock"
        else:
            choice = "extractive"
    if choice == "anthropic":
        return AnthropicProvider(settings)
    if choice == "bedrock":
        return BedrockProvider(settings)
    if choice == "extractive":
        return ExtractiveProvider()
    raise ValueError(
        f"Unknown GDQA_PROVIDER '{settings.provider}'. Use auto|anthropic|bedrock|extractive."
    )
