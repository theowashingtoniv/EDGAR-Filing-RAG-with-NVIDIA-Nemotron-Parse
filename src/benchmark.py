"""Coverage benchmark: does retrieval find the pages that answer each benchmark question?

Three checks per question, each "found" when any expected page is hit:
  indexed  - is any expected page in data/index.sqlite3 at all? (free, read-only)
  keyword  - rank of the best expected page in a keyword (BM25) search over the text of EVERY
             page of the cached filing PDF. Shows whether the page could be found if it were
             indexed. (free, no API calls)
  vector   - rank of the best expected page among the index's top-k chunks for the question,
             using the real embedding search. Only with --embed: one embedding call per question.

  --agent  - the vector check uses agent search instead (+1 chat call per question to plan the search).

Run:  python -m src.benchmark [--k 5] [--embed [--agent]] [--json results.json]
"""

import argparse
from collections import Counter
from contextlib import closing, nullcontext
import json
import math
from pathlib import Path
import re
import sqlite3
import sys

DEFAULT_QUESTIONS = Path(__file__).resolve().parent.parent / "benchmarks" / "questions.json"
STOPWORDS = set("a an and are as at by did do does for from has have how in is it its of on or "
                "the their this to was were what when where which who why with".split())


def load_questions(path=DEFAULT_QUESTIONS):
    """Read and check the benchmark file. Returns (filings, questions)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    filings, questions = data.get("filings"), data.get("questions")
    if not isinstance(filings, dict) or not isinstance(questions, list) or not questions:
        raise ValueError("Benchmark file needs a 'filings' object and a non-empty 'questions' list")
    seen = set()
    for q in questions:
        missing = [key for key in ("id", "accession", "question", "pages") if not q.get(key)]
        if missing:
            raise ValueError(f"Question {q.get('id', '?')} is missing {', '.join(missing)}")
        if q["id"] in seen:
            raise ValueError(f"Duplicate question id {q['id']}")
        seen.add(q["id"])
        if q["accession"] not in filings or not filings[q["accession"]].get("cik"):
            raise ValueError(f"Question {q['id']} names a filing without a cik in 'filings'")
        if not all(isinstance(p, int) and p >= 1 for p in q["pages"]):
            raise ValueError(f"Question {q['id']} has invalid pages")
    return filings, questions


def tokens(text):
    """Lowercase words without stopwords, with a light plural trim so 'segments' matches 'segment'."""
    words = []
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if word in STOPWORDS or len(word) < 2:
            continue
        if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append(word)
    return words


class KeywordIndex:
    """BM25 over whole pages: a page ranks higher the more often it uses the question's rarer words."""

    def __init__(self, page_texts, k1=1.2, b=0.75):
        self.docs = [Counter(tokens(text)) for text in page_texts]
        self.lengths = [sum(doc.values()) for doc in self.docs]
        self.average = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0
        self.df = Counter(word for doc in self.docs for word in doc)
        self.k1, self.b = k1, b

    def ranking(self, question):
        """1-based page numbers, best first (pages with no matching word are left out)."""
        n, scores = len(self.docs), []
        for i, doc in enumerate(self.docs):
            score = 0.0
            for word in set(tokens(question)):
                tf = doc.get(word)
                if not tf:
                    continue
                idf = math.log(1 + (n - self.df[word] + 0.5) / (self.df[word] + 0.5))
                norm = 1 - self.b + self.b * self.lengths[i] / (self.average or 1)
                score += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
            if score > 0:
                scores.append((score, i + 1))
        return [page for _, page in sorted(scores, key=lambda item: (-item[0], item[1]))]


def page_texts(pdf_path):
    try:
        import pymupdf
    except ImportError as exc:
        raise OSError("PyMuPDF is not installed for this Python. Activate the project's virtual environment "
                      "first (source .venv/bin/activate) or run .venv/bin/python -m src.benchmark") from exc

    with pymupdf.open(pdf_path) as document:
        return [page.get_text() for page in document]


def best_rank(ranked_pages, expected):
    """1-based rank of the first expected page in a ranked list of pages, or None."""
    for rank, page in enumerate(ranked_pages, 1):
        if page in expected:
            return rank
    return None


def indexed_pages(db):
    """{accession: set of indexed pages} from the chunk index."""
    result = {}
    for accession, page in db.execute("SELECT DISTINCT accession, page FROM chunks"):
        result.setdefault(accession, set()).add(page)
    return result


def connect_readonly(path):
    path = Path(path)
    if not path.is_file():
        return None
    return sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True)


def run(questions, filings, data_dir, k=5, db=None, embed=False, agent=False, progress=False):
    """Score every question. Returns a list of result dicts (one per question)."""
    covered = indexed_pages(db) if db is not None else {}
    plans = {}
    if embed and agent and db is not None:
        # The planning calls are independent network calls: run them 8 at a time, then search in order.
        from concurrent.futures import ThreadPoolExecutor
        import edgar_rag

        import os

        model = os.environ.get("PLANNER_MODEL", "").strip() or edgar_rag.required_env("CHAT_MODEL")
        with ThreadPoolExecutor(max_workers=8) as pool:
            plans = dict(zip((q["id"] for q in questions),
                             pool.map(lambda q: edgar_rag.plan_search(q["question"], model), questions)))
        if progress:
            print(f"Planned {len(plans)} searches", file=sys.stderr, flush=True)
    keyword_indexes, results = {}, []
    for q in questions:
        expected = set(q["pages"])
        accession = q["accession"]
        result = {"id": q["id"], "topic": q.get("topic", ""), "accession": accession, "question": q["question"],
                  "expected": sorted(expected), "indexed_pages": sorted(expected & covered.get(accession, set()))}
        result["indexed"] = bool(result["indexed_pages"])

        pdf = Path(data_dir) / filings[accession]["cik"] / accession / "filing.pdf"
        if accession not in keyword_indexes:
            keyword_indexes[accession] = KeywordIndex(page_texts(pdf)) if pdf.is_file() else None
        keyword = keyword_indexes[accession]
        if keyword is None:
            result["keyword_rank"], result["keyword_top"] = None, []
            result["keyword_note"] = f"no cached PDF at {pdf}"
        else:
            ranking = keyword.ranking(q["question"])
            result["keyword_rank"], result["keyword_top"] = best_rank(ranking, expected), ranking[:k]

        if embed:
            import edgar_rag

            if db is None:
                matches = []
            elif agent:
                _, matches, plan = edgar_rag.agent_search(db, q["question"], k, edgar_rag.required_env("CHAT_MODEL"),
                                                          plan=plans.get(q["id"]))
                result["plan"] = plan
            else:
                matches = edgar_rag.retrieve(db, q["question"], k)
            ranked = [m["page"] if m["accession"] == accession else None for m in matches]
            result["vector_rank"] = best_rank(ranked, expected)
            result["vector_top"] = [(m["accession"], m["page"], round(m["score"], 3)) for m in matches]
            result["vector_best_score"] = round(matches[0]["score"], 3) if matches else None
            if progress:
                rank = result["vector_rank"]
                found = "FOUND" if rank is not None and rank <= k else "miss "
                searched = f"  searched: {' | '.join(result['plan']['queries'][1:])}" if result.get("plan") else ""
                print(f"[{len(results) + 1:2}/{len(questions)}] {found} {q['id']}{searched}", file=sys.stderr, flush=True)
        results.append(result)
    return results


def summary(results, k):
    total = len(results)
    out = {"questions": total, "k": k,
           "indexed": sum(r["indexed"] for r in results),
           "keyword_found": sum(r["keyword_rank"] is not None and r["keyword_rank"] <= k for r in results)}
    if results and "vector_rank" in results[0]:
        out["vector_found"] = sum(r["vector_rank"] is not None and r["vector_rank"] <= k for r in results)
    return out


def pages_to_ingest(results):
    """{accession: sorted expected pages not yet indexed}: what --pages would cover the benchmark."""
    missing = {}
    for r in results:
        missing.setdefault(r["accession"], set()).update(set(r["expected"]) - set(r["indexed_pages"]))
    return {accession: sorted(pages) for accession, pages in missing.items() if pages}


def _mark(rank, k):
    if rank is None:
        return "  -"
    return f"{'ok' if rank <= k else '  '}{rank:>2}" if rank < 100 else f"  {rank}"


def format_report(results, filings, k):
    lines = [f"{'question':34} {'indexed':>7} {'keyword':>8}" + (f" {'vector':>7}" if "vector_rank" in results[0] else "")
             + "  expected pages"]
    for r in results:
        line = f"{r['id'][:34]:34} {'yes' if r['indexed'] else 'no':>7} {_mark(r['keyword_rank'], k):>8}"
        if "vector_rank" in r:
            line += f" {_mark(r['vector_rank'], k):>7}"
        lines.append(line + "  " + ",".join(map(str, r["expected"])))
    s = summary(results, k)
    lines.append("")
    lines.append(f"Expected page indexed:         {s['indexed']}/{s['questions']}")
    lines.append(f"Keyword search, all pages, top {k}: {s['keyword_found']}/{s['questions']}  (could be found if indexed)")
    if "vector_found" in s:
        lines.append(f"App search (keyword + vector), top {k}: {s['vector_found']}/{s['questions']}  (what the app retrieves today)")
    failed = sum(bool(r.get("plan", {}).get("error")) for r in results)
    if failed:
        lines.append(f"Planner failed on {failed}/{len(results)} questions (those fell back to plain search)")
    missing = pages_to_ingest(results)
    if missing:
        lines.append("")
        lines.append("Pages the benchmark expects that are not indexed (a --pages list for each filing):")
        for accession, pages in missing.items():
            lines.append(f"  {filings[accession].get('label', accession)} ({accession}): {','.join(map(str, pages))}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS), help="Benchmark JSON file")
    parser.add_argument("--k", type=int, default=5, help="A question counts as found if an expected page is in the top k")
    parser.add_argument("--embed", action="store_true",
                        help="Also run the real vector search (one paid embedding call per question)")
    parser.add_argument("--agent", action="store_true",
                        help="With --embed: use agent search (one chat call + up to 4 embedding calls per question)")
    parser.add_argument("--json", metavar="PATH", help="Also write full results to this JSON file")
    args = parser.parse_args(argv)
    if args.k < 1:
        parser.error("--k must be at least 1")

    import requests

    import edgar_rag  # for DATA (honours EDGAR_DATA_DIR)

    try:
        filings, questions = load_questions(args.questions)
        db = connect_readonly(edgar_rag.DATA / "index.sqlite3")
        with closing(db) if db is not None else nullcontext():
            results = run(questions, filings, edgar_rag.DATA, k=args.k, db=db, embed=args.embed or args.agent,
                          agent=args.agent, progress=True)
    except (ValueError, KeyError, OSError, sqlite3.Error, requests.RequestException) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(format_report(results, filings, args.k))
    if args.json:
        Path(args.json).write_text(json.dumps({"summary": summary(results, args.k), "results": results}, indent=2),
                                   encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
