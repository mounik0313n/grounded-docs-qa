"""Offline evaluation: python -m evals.run [--provider extractive] [--json results.json]

Indexes evals/docs into a throwaway store, asks every question in evals/questions.json and
reports retrieval and answer metrics. Exits non-zero when a metric is under its threshold, so
CI fails on regressions.

Metrics (in-scope = questions with an expected source):
  hit@1, hit@k      expected source is the first / among the top-k retrieved chunks
  citation acc.     answered, at least one citation, and every citation is from the expected source
  key-fact match    answer text contains the expected fact (e.g. "24", "8 weeks")
  false refusals    in-scope questions answered "not found"
  refusal acc.      out-of-scope questions correctly answered "not found"
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from grounded_qa.config import Settings
from grounded_qa.ingest import chunk_document
from grounded_qa.observability import percentile
from grounded_qa.providers import get_provider
from grounded_qa.qa import QAService
from grounded_qa.store import DocumentStore

ROOT = Path(__file__).parent
DOCS_DIR = ROOT / "docs"
QUESTIONS = ROOT / "questions.json"

THRESHOLDS = {
    "hit_at_k": 0.90,
    "citation_accuracy": 0.85,
    "key_fact_match": 0.85,
    "refusal_accuracy": 0.75,
}


def build_service(settings: Settings, data_dir: Path) -> QAService:
    store = DocumentStore(data_dir)
    for path in sorted(DOCS_DIR.iterdir()):
        if path.is_file():
            store.add(
                chunk_document(
                    path.name, path.read_bytes(), settings.chunk_size, settings.chunk_overlap
                )
            )
    return QAService(store, get_provider(settings), settings)


def evaluate(service: QAService, questions: list[dict], k: int) -> dict:
    rows = []
    for q in questions:
        retrieved = [h.chunk.source for h in service.store.search(q["question"], k=k)]
        answer = service.ask(q["question"], top_k=k)
        cited = [c["source"] for c in answer.citations]
        expected = q.get("expected_source")
        row = {
            "id": q["id"],
            "in_scope": expected is not None,
            "found": answer.found,
            "guardrail": answer.guardrail,
            "retrieved": retrieved,
            "cited": cited,
            "answer": answer.answer,
            "latency_ms": answer.meta["latency_ms"]["total"],
            "tokens": answer.meta["tokens"],
            "cost": answer.meta["est_cost_usd"],
        }
        if expected:
            row["hit_at_1"] = bool(retrieved) and retrieved[0] == expected
            row["hit_at_k"] = expected in retrieved
            row["citation_ok"] = answer.found and bool(cited) and all(s == expected for s in cited)
            facts = q.get("must_contain", [])
            row["fact_ok"] = answer.found and all(f.lower() in answer.answer.lower() for f in facts)
        else:
            row["refusal_ok"] = not answer.found
        rows.append(row)

    in_scope = [r for r in rows if r["in_scope"]]
    out_scope = [r for r in rows if not r["in_scope"]]

    def rate(items, key):
        return sum(1 for r in items if r[key]) / len(items) if items else 0.0

    latencies = [r["latency_ms"] for r in rows]
    costs = [r["cost"] for r in rows if r["cost"] is not None]
    return {
        "provider": service.provider.name,
        "model": getattr(service.provider, "model", None),
        "k": k,
        "n_in_scope": len(in_scope),
        "n_out_of_scope": len(out_scope),
        "hit_at_1": rate(in_scope, "hit_at_1"),
        "hit_at_k": rate(in_scope, "hit_at_k"),
        "citation_accuracy": rate(in_scope, "citation_ok"),
        "key_fact_match": rate(in_scope, "fact_ok"),
        "false_refusal_rate": sum(1 for r in in_scope if not r["found"]) / max(len(in_scope), 1),
        "refusal_accuracy": rate(out_scope, "refusal_ok"),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "total_cost_usd": round(sum(costs), 6) if costs else None,
        "rows": rows,
    }


def print_report(report: dict) -> None:
    print(
        f"provider={report['provider']} model={report['model']} k={report['k']} "
        f"questions={report['n_in_scope']} in-scope + {report['n_out_of_scope']} out-of-scope\n"
    )
    print(f"{'id':24} {'hit@1':>5} {'hit@k':>5} {'cite':>5} {'fact':>5} {'refuse':>6}  answer")

    def mark(row: dict, key: str) -> str:
        return "-" if key not in row else ("ok" if row[key] else "FAIL")

    for r in report["rows"]:
        answer = r["answer"].replace("\n", " ")
        marks = [mark(r, k) for k in ("hit_at_1", "hit_at_k", "citation_ok", "fact_ok")]
        print(
            f"{r['id']:24} "
            + " ".join(f"{m:>5}" for m in marks)
            + f" {mark(r, 'refusal_ok'):>6}  {answer[:70]}"
        )
    print()
    print(f"hit@1              {report['hit_at_1']:.2f}")
    print(f"hit@{report['k']}              {report['hit_at_k']:.2f}")
    print(f"citation accuracy  {report['citation_accuracy']:.2f}")
    print(f"key-fact match     {report['key_fact_match']:.2f}")
    print(f"false refusals     {report['false_refusal_rate']:.2f}")
    print(f"refusal accuracy   {report['refusal_accuracy']:.2f}")
    print(
        f"latency            p50 {report['latency_p50_ms']:.1f} ms, "
        f"p95 {report['latency_p95_ms']:.1f} ms (per question, end to end)"
    )
    if report["total_cost_usd"] is not None:
        print(f"estimated cost     ${report['total_cost_usd']:.4f} for the run")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--provider", help="auto|anthropic|bedrock|extractive (default: GDQA_PROVIDER)"
    )
    parser.add_argument("--k", type=int, default=None, help="top-k chunks (default: GDQA_TOP_K)")
    parser.add_argument("--json", type=Path, help="also write the full report as JSON")
    args = parser.parse_args(argv)

    settings = Settings()
    if args.provider:
        settings.provider = args.provider
    settings.log_dir = None  # do not mix eval traffic into the request log
    k = args.k or settings.top_k
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        report = evaluate(build_service(settings, Path(tmp)), questions, k)

    print_report(report)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    failures = [
        f"{name} {report[name]:.2f} < {limit:.2f}"
        for name, limit in THRESHOLDS.items()
        if report[name] < limit
    ]
    if failures:
        print("\nFAILED: " + "; ".join(failures))
        return 1
    print("\nPASSED all thresholds: " + ", ".join(f"{n} >= {v:.2f}" for n, v in THRESHOLDS.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
