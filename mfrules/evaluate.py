"""Score the search and the answers against eval/questions.jsonl.

    python -m mfrules.evaluate search            which search finds the right clause?
    python -m mfrules.evaluate answers --split test   are the written answers right?

Each question lists the clauses that answer it and the facts a right answer must state, as
patterns. Marking is plain code, so anyone can rerun it and get the same marks.
"""
import argparse
import json
import re
from pathlib import Path

from .answer import answer
from .search import Searcher

RESULTS = Path("results")
METHODS = ("keyword", "semantic", "hybrid")


def load_questions(split=None):
    with open("eval/questions.jsonl", encoding="utf-8") as f:
        questions = [json.loads(line) for line in f]
    return [q for q in questions if split in (None, q["split"])]


def share(values):
    values = list(values)
    return round(sum(values) / len(values), 3) if values else None


def first_hit(chunks, clauses):
    """Position of the first chunk from a right clause, or None."""
    return next((n for n, c in enumerate(chunks, start=1) if c["clause"] in clauses), None)


def score_search(searcher, questions, top=10):
    rows, summary = [], {}
    questions = [q for q in questions if q["kind"] == "answerable"]
    for method in METHODS:
        ranks = [first_hit(searcher.search(q["question"], method, top), q["clauses"]) for q in questions]
        summary[method] = {
            "questions": len(ranks),
            "right_clause_first": share(r == 1 for r in ranks),
            "right_clause_in_top_5": share(r is not None and r <= 5 for r in ranks),
            "mean_reciprocal_rank": share(1 / r if r else 0 for r in ranks),
        }
        rows += [{"id": q["id"], "method": method, "rank": r} for q, r in zip(questions, ranks)]
    return summary, rows


def mark(question, result):
    """Right means: every fact is stated and, where sources were given, a right clause is cited."""
    facts = all(re.search(f, re.sub(r"\[[\d,\s]+\]", " ", result["answer"]), re.I) for f in question["facts"])
    cited = [result["sources"][n - 1]["clause"] for n in result["cited"]]
    return {
        "facts_right": facts and not result["refused"],
        "cites_right_clause": any(c in question["clauses"] for c in cited),
    }


def summarise(rows):
    asked = [r for r in rows if r["kind"] == "answerable"]
    outside = [r for r in rows if r["kind"] != "answerable"]
    return {
        "answerable_questions": len(asked),
        "facts_right": share(r["facts_right"] for r in asked),
        "facts_right_and_right_clause_cited": share(r["facts_right"] and r["cites_right_clause"] for r in asked),
        "refused_although_answerable": share(r["refused"] for r in asked),
        "outside_questions": len(outside),
        "outside_questions_refused": share(r["refused"] for r in outside),
        "answers_with_a_number_not_in_the_cited_text": share(bool(r["unsupported_numbers"]) for r in rows),
    }


def score_answers(searcher, chat, questions, part, parts, split, top):
    path = RESULTS / f"answers_{split}.{part}.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for question in questions[part::parts]:
            result = answer(question["question"], searcher, chat, top=top)
            row = {
                "id": question["id"], "kind": question["kind"], "question": question["question"],
                "answer": result["answer"], "sources": [s["id"] for s in result["sources"]],
                "cited": [result["sources"][n - 1]["id"] for n in result["cited"]],
                **{k: result[k] for k in ("asked_model", "refused", "invalid_citations", "unsupported_numbers")},
                **mark(question, result),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


def score_no_search(chat, questions):
    """The same model answering from memory, to show what the search adds."""
    rows = []
    for q in (q for q in questions if q["kind"] == "answerable"):
        text = chat([
            {"role": "system", "content": "You answer questions about India's mutual fund rules in one to three short sentences."},
            {"role": "user", "content": q["question"]},
        ])
        facts = all(re.search(f, text, re.I) for f in q["facts"])
        rows.append({"id": q["id"], "question": q["question"], "answer": text, "facts_right": facts})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["search", "answers", "no-search", "summary"])
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    questions = load_questions(args.split)

    if args.what == "summary":
        rows = []
        for path in sorted(RESULTS.glob(f"answers_{args.split}.*.jsonl")):
            rows += [json.loads(line) for line in open(path, encoding="utf-8")]
        rows.sort(key=lambda r: r["id"])
        missing = {q["id"] for q in questions} - {r["id"] for r in rows}
        if missing:
            raise SystemExit(f"not answered yet: {sorted(missing)}")
        summary = summarise(rows)
        (RESULTS / f"answers_{args.split}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False))
        print(json.dumps(summary, indent=1))
        return

    from .local_models import chatter, embedder
    if args.what == "no-search":
        rows = score_no_search(chatter(), questions)
        out = {"summary": {"questions": len(rows), "facts_right": share(r["facts_right"] for r in rows)}, "rows": rows}
        (RESULTS / f"no_search_{args.split}.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print(out["summary"])
        return
    searcher = Searcher.load("data/index", embedder())
    if args.what == "search":
        summary, rows = score_search(searcher, questions)
        (RESULTS / f"search_{args.split}.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
        print(json.dumps(summary, indent=1))
    else:
        score_answers(searcher, chatter(), questions, args.part, args.parts, args.split, args.top)


if __name__ == "__main__":
    main()
