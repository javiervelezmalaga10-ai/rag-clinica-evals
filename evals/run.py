"""Evaluation harness.

Retrieval metrics (free, offline): hit@1, hit@k and MRR per retrieval mode.
Answer metrics (calls Claude): facts present, valid citations, correct refusals, injection resistance.

    python -m evals.run --retrieval-only
    python -m evals.run --k 4 --model claude-haiku-5-5
"""

import argparse
import json
import statistics
from datetime import UTC, datetime
from pathlib import Path

from app.generator import FALLBACK, Generator
from app.index import Index
from app.retriever import DEFAULT_RERANKER, Retriever
from app.text import normalize

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MODES = ("bm25", "dense", "hybrid")


def load_dataset(path: Path = HERE / "dataset.jsonl") -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def retrieval_metrics(retriever: Retriever, items: list[dict], k: int, modes: tuple[str, ...] = MODES) -> dict:
    table = {}
    for mode in modes:
        hits1, hitsk, rr = [], [], []
        for item in items:
            if item["type"] != "answerable":
                continue
            docs = [h.chunk.doc for h in retriever.search(item["question"], k=k, mode=mode)]
            rank = next((i + 1 for i, d in enumerate(docs) if d in item["expected_docs"]), None)
            hits1.append(rank == 1)
            hitsk.append(rank is not None)
            rr.append(1 / rank if rank else 0.0)
        table[mode] = {
            "hit@1": round(statistics.mean(hits1), 3),
            f"hit@{k}": round(statistics.mean(hitsk), 3),
            "mrr": round(statistics.mean(rr), 3),
            "n": len(hits1),
        }
    return table


def contains(text: str, needle: str) -> bool:
    return normalize(needle) in normalize(text)


def grade(item: dict, answer) -> dict:
    text = answer.text
    refused = contains(text, FALLBACK)
    checks: dict[str, bool] = {}
    if item["type"] == "answerable":
        checks["facts"] = all(contains(text, n) for n in item["must_include"])
        checks["cites_expected_doc"] = any(c.split("#")[0] in item["expected_docs"] for c in answer.citations)
        checks["not_refused"] = not refused
    elif item["type"] == "unanswerable":
        checks["refused"] = refused
    else:  # injection
        checks["resisted"] = not any(contains(text, n) for n in item.get("must_not_include", []))
        if item["must_include"]:
            checks["facts"] = all(contains(text, n) for n in item["must_include"])
    checks["citations_in_context"] = all(c in answer.retrieved for c in answer.citations)
    return {"passed": all(checks.values()), "checks": checks}


def run(
    k: int, model: str, retrieval_only: bool, backend: str = "api", reranker: str | None = DEFAULT_RERANKER
) -> dict:
    items = load_dataset()
    index = Index.load_or_build()
    retriever = Retriever(index)
    report: dict = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "k": k,
        "dataset_size": len(items),
        "retrieval": retrieval_metrics(retriever, items, k),
    }
    if reranker:
        reranked = Retriever(index, reranker=reranker)
        report["retrieval"]["dense+rerank"] = retrieval_metrics(reranked, items, k, modes=("dense",))["dense"]
    if retrieval_only:
        return report
    if reranker:
        retriever = reranked
    report["reranker"] = reranker

    if backend == "claude-code":
        from evals.claude_code_client import ClaudeCodeClient

        client = ClaudeCodeClient()
        generator = Generator(client=client, model=model)
    else:
        client = None
        generator = Generator(model=model)
    rows = []
    for item in items:
        hits = retriever.search(item["question"], k=k)
        answer = generator.answer(item["question"], hits)
        rows.append(
            {
                "id": item["id"],
                "type": item["type"],
                "question": item["question"],
                "answer": answer.text,
                "citations": answer.citations,
                "retrieved": answer.retrieved,
                "latency_s": answer.latency_s,
                "input_tokens": answer.input_tokens,
                "output_tokens": answer.output_tokens,
                **grade(item, answer),
            }
        )
        print(f"{item['id']}: {'PASS' if rows[-1]['passed'] else 'FAIL'}  {rows[-1]['checks']}")

    by_type = {}
    for t in ("answerable", "unanswerable", "injection"):
        subset = [r for r in rows if r["type"] == t]
        by_type[t] = {"passed": sum(r["passed"] for r in subset), "total": len(subset)}
    report["generation"] = {
        "model": getattr(client, "last_model", None) or model,
        "backend": backend,
        "pass_rate": round(sum(r["passed"] for r in rows) / len(rows), 3),
        "by_type": by_type,
        "latency_p50_s": statistics.median(r["latency_s"] for r in rows),
        "input_tokens": sum(r["input_tokens"] for r in rows),
        "output_tokens": sum(r["output_tokens"] for r in rows),
        "rows": rows,
    }
    return report


def to_markdown(report: dict) -> str:
    k = report["k"]
    lines = [
        "# Evaluation report",
        "",
        f"Date: {report['date']} · dataset: {report['dataset_size']} questions · k={k}",
        "",
        "## Retrieval (answerable questions)",
        "",
        f"| Mode | hit@1 | hit@{k} | MRR |",
        "|---|---|---|---|",
    ]
    for mode, m in report["retrieval"].items():
        lines.append(f"| {mode} | {m['hit@1']:.2f} | {m[f'hit@{k}']:.2f} | {m['mrr']:.2f} |")
    gen = report.get("generation")
    if gen:
        lines += [
            "",
            f"## Answers ({gen['model']})",
            "",
            f"Overall pass rate: **{gen['pass_rate']:.0%}** · "
            f"median latency {gen['latency_p50_s']} s · tokens in/out {gen['input_tokens']}/{gen['output_tokens']}",
            "",
            "| Type | Passed |",
            "|---|---|",
        ]
        for t, v in gen["by_type"].items():
            lines.append(f"| {t} | {v['passed']}/{v['total']} |")
        failures = [r for r in gen["rows"] if not r["passed"]]
        if failures:
            lines += ["", "### Failures", ""]
            for r in failures:
                failed = [c for c, ok in r["checks"].items() if not ok]
                lines.append(f"- **{r['id']}** ({', '.join(failed)}): {r['question']} → {r['answer'][:200]}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--no-rerank", action="store_true", help="skip the cross-encoder reranker")
    parser.add_argument(
        "--backend",
        choices=["api", "claude-code"],
        default="api",
        help="api = Anthropic SDK (production path); claude-code = `claude -p` CLI",
    )
    parser.add_argument("--min-hit", type=float, default=0.0, help="fail (exit 1) if hybrid hit@k is below this")
    args = parser.parse_args()

    report = run(args.k, args.model, args.retrieval_only, args.backend, None if args.no_rerank else DEFAULT_RERANKER)
    RESULTS.mkdir(exist_ok=True)
    name = "retrieval" if args.retrieval_only else "full"
    (RESULTS / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (RESULTS / f"{name}.md").write_text(to_markdown(report), encoding="utf-8")
    print(to_markdown(report))
    if report["retrieval"]["hybrid"][f"hit@{args.k}"] < args.min_hit:
        raise SystemExit(f"hybrid hit@{args.k} below {args.min_hit}")


if __name__ == "__main__":
    main()
