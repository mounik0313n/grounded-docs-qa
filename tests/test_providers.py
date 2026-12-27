from types import SimpleNamespace

from grounded_qa.config import Settings
from grounded_qa.ingest import Chunk
from grounded_qa.observability import estimate_cost_usd, percentile
from grounded_qa.providers import (
    FALLBACK_BETA,
    AnthropicProvider,
    BedrockProvider,
    ExtractiveProvider,
    get_provider,
)
from grounded_qa.store import Hit


def _hits():
    chunk = Chunk("d:0", "d", "faq.md", "The Pro plan costs 12 dollars per month.", None, "Pricing")
    return [Hit(chunk, 0.1, 1.0, 0.5, 1.0)]


class _Recorder:
    def __init__(self, response):
        self.response, self.calls = response, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def _claude_response(text="It costs 12 dollars [1].", stop="end_turn"):
    return SimpleNamespace(
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text=text),
        ],
        usage=SimpleNamespace(input_tokens=321, output_tokens=45),
        stop_reason=stop,
        model="claude-opus-5-6",
    )


def _fake_anthropic(response):
    beta = _Recorder(response)
    plain = _Recorder(response)
    client = SimpleNamespace(beta=SimpleNamespace(messages=beta), messages=plain)
    return client, beta, plain


def test_anthropic_default_request_uses_fallbacks_and_effort():
    client, beta, plain = _fake_anthropic(_claude_response())
    settings = Settings()
    settings.claude_model = "claude-opus-5-6"
    settings.claude_effort, settings.claude_fallbacks = "medium", "default"
    gen = AnthropicProvider(settings, client=client).generate("How much is Pro?", _hits())
    assert gen.text == "It costs 12 dollars [1]."
    assert (gen.input_tokens, gen.output_tokens) == (321, 45)
    call = beta.calls[0]
    assert not plain.calls
    assert call["model"] == "claude-opus-5-6"
    assert call["betas"] == [FALLBACK_BETA] and call["fallbacks"] == "default"
    assert call["output_config"] == {"effort": "medium"}
    assert "thinking" not in call and "temperature" not in call
    assert '<source id="1" file="faq.md" section="Pricing">' in call["messages"][0]["content"]


def test_anthropic_model_without_fallback_support_uses_plain_endpoint():
    client, beta, plain = _fake_anthropic(_claude_response())
    settings = Settings()
    settings.claude_model = "claude-haiku-5-5"
    AnthropicProvider(settings, client=client).generate("q", _hits())
    assert plain.calls and not beta.calls
    assert "fallbacks" not in plain.calls[0]


def test_anthropic_refusal_is_flagged():
    client, *_ = _fake_anthropic(_claude_response(text="", stop="refusal"))
    gen = AnthropicProvider(Settings(), client=client).generate("q", _hits())
    assert gen.refused


def test_bedrock_converse_request_and_parsing():
    calls = []

    def converse(**kwargs):
        calls.append(kwargs)
        return {
            "output": {"message": {"content": [{"text": "Pro is 12 dollars [1]."}]}},
            "usage": {"inputTokens": 200, "outputTokens": 12},
            "stopReason": "end_turn",
        }

    settings = Settings()
    settings.bedrock_model_id = "meta.llama3-1-70b-instruct-v1:0"
    gen = BedrockProvider(settings, client=SimpleNamespace(converse=converse)).generate(
        "q", _hits()
    )
    assert gen.text == "Pro is 12 dollars [1]."
    assert gen.model == "meta.llama3-1-70b-instruct-v1:0"
    assert (gen.input_tokens, gen.output_tokens) == (200, 12)
    assert calls[0]["system"][0]["text"].startswith("You answer questions")


def test_auto_provider_selection(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    settings = Settings()
    settings.provider, settings.bedrock_model_id = "auto", ""
    assert isinstance(get_provider(settings), ExtractiveProvider)


def test_extractive_returns_not_found_without_overlap():
    gen = ExtractiveProvider().generate("quantum chromodynamics", _hits())
    assert gen.text == "NOT_FOUND"


def test_cost_and_percentile_helpers():
    assert estimate_cost_usd("claude-opus-5-6", 1_000_000, 0) == 4.0
    assert estimate_cost_usd("unknown-model", 10, 10) is None
    assert estimate_cost_usd("extractive-v1", None, None) is None
    assert percentile([5, 1, 3, 2, 4], 50) == 3
    assert percentile([1, 2, 3, 4, 100], 95) == 100
