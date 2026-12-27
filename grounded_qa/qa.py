"""The question-answering pipeline: retrieve, check confidence, generate, enforce citations."""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field

from .config import Settings
from .observability import RequestLog, Timer, estimate_cost_usd, question_fingerprint
from .prompts import NOT_FOUND_TOKEN
from .providers import ExtractiveProvider, Provider, ProviderError
from .store import DocumentStore, Hit

NOT_FOUND_MESSAGE = "Not found in the documents."
_CITATION = re.compile(r"\[(\d+)\]")


class InvalidQuestion(ValueError):
    pass


@dataclass
class Answer:
    answer: str
    found: bool
    citations: list[dict] = field(default_factory=list)
    guardrail: str | None = None
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "found": self.found,
            "citations": self.citations,
            "guardrail": self.guardrail,
            "meta": self.meta,
        }


def _citation(n: int, hit: Hit) -> dict:
    return {
        "id": n,
        "source": hit.chunk.source,
        "page": hit.chunk.page,
        "section": hit.chunk.section,
        "chunk_id": hit.chunk.chunk_id,
        "text": hit.chunk.text,
        "score": round(hit.tfidf, 4),
    }


class QAService:
    def __init__(
        self,
        store: DocumentStore,
        provider: Provider,
        settings: Settings,
        log: RequestLog | None = None,
    ):
        self.store = store
        self.provider = provider
        self.settings = settings
        self.log = log or RequestLog(None)
        self._fallback = ExtractiveProvider()

    def is_confident(self, hits: list[Hit]) -> bool:
        if not hits:
            return False
        best_coverage = max(h.coverage for h in hits)
        best_tfidf = max(h.tfidf for h in hits)
        return best_coverage >= self.settings.min_coverage and best_tfidf >= self.settings.min_tfidf

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        question = (question or "").strip()
        if not question:
            raise InvalidQuestion("Question must not be empty.")
        if len(question) > self.settings.max_question_chars:
            raise InvalidQuestion(
                f"Question is longer than {self.settings.max_question_chars} characters."
            )
        k = max(1, min(top_k or self.settings.top_k, 10))
        request_id = uuid.uuid4().hex[:12]
        timer = Timer()
        started = time.perf_counter()

        with timer.measure("retrieval"):
            hits = self.store.search(question, k=k)

        generation = None
        error = None
        if not self.is_confident(hits):
            guardrail = "no_documents" if self.store.chunk_count == 0 else "low_confidence"
            answer = Answer(NOT_FOUND_MESSAGE, found=False, guardrail=guardrail)
        else:
            with timer.measure("generation"):
                try:
                    generation = self.provider.generate(question, hits)
                except ProviderError as exc:
                    # Degrade instead of failing the request: the extractive answer is still
                    # grounded and cited, and the metadata says what happened.
                    error = str(exc)
                    generation = self._fallback.generate(question, hits)
            answer = self._finalise(generation, hits)

        timer.ms["total"] = round((time.perf_counter() - started) * 1000, 2)
        answer.meta = self._meta(request_id, timer, hits, generation, error)
        self._log(question, answer)
        return answer

    def _finalise(self, generation, hits: list[Hit]) -> Answer:
        text = generation.text.strip()
        if generation.refused:
            return Answer(NOT_FOUND_MESSAGE, found=False, guardrail="model_refusal")
        if not text or text.upper().startswith(NOT_FOUND_TOKEN):
            return Answer(NOT_FOUND_MESSAGE, found=False, guardrail="model_not_found")

        valid = {n for n in (int(m) for m in _CITATION.findall(text)) if 1 <= n <= len(hits)}
        # Drop citation markers that point at sources the model was never shown.
        text = _CITATION.sub(lambda m: m.group(0) if int(m.group(1)) in valid else "", text)
        text = re.sub(r"\s+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", text)).strip()
        if not valid:
            return Answer(NOT_FOUND_MESSAGE, found=False, guardrail="uncited_answer_blocked")
        citations = [_citation(n, hits[n - 1]) for n in sorted(valid)]
        return Answer(text, found=True, citations=citations)

    def _meta(self, request_id, timer, hits, generation, error) -> dict:
        provider = generation.provider if generation else self.provider.name
        model = generation.model if generation else getattr(self.provider, "model", None)
        tokens_in = generation.input_tokens if generation else None
        tokens_out = generation.output_tokens if generation else None
        return {
            "request_id": request_id,
            "provider": provider,
            "model": model,
            "latency_ms": {
                "retrieval": timer.ms.get("retrieval", 0.0),
                "generation": timer.ms.get("generation", 0.0),
                "total": timer.ms["total"],
            },
            "tokens": {"input": tokens_in, "output": tokens_out},
            "est_cost_usd": estimate_cost_usd(
                model or "",
                tokens_in,
                tokens_out,
                self.settings.price_in_per_mtok,
                self.settings.price_out_per_mtok,
            ),
            "retrieval": {
                "hits": len(hits),
                "top_tfidf": round(max((h.tfidf for h in hits), default=0.0), 4),
                "top_coverage": round(max((h.coverage for h in hits), default=0.0), 4),
                "sources": [h.chunk.source for h in hits],
            },
            "degraded": error is not None,
            "error": error,
        }

    def _log(self, question: str, answer: Answer) -> None:
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **{k: v for k, v in answer.meta.items() if k != "retrieval"},
            "top_tfidf": answer.meta["retrieval"]["top_tfidf"],
            "top_coverage": answer.meta["retrieval"]["top_coverage"],
            "found": answer.found,
            "guardrail": answer.guardrail,
            "n_citations": len(answer.citations),
            "question_sha": question_fingerprint(question),
        }
        if self.settings.log_questions:
            record["question"] = question
        self.log.write(record)
