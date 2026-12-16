"""Review loop: Claude (or you) judges search excerpts, a re-ranker learns from the marks, validation decides.

    pull   run search for each question in a file (no answer generated), log it in the ledger as a
           "search only" record, and write the excerpts to a judging sheet
    mark   save judgments (good / wrong excerpts, answer pages) from a JSON file, tagged with a reviewer
    train  fit the re-ranker (src/ranker.py) on every mark in the ledger
    score  how many questions find an answer page in the top k, with or without a re-ranker
    climb  try a small grid of settings; promote the best model to DATA/ranker.json only if it beats
           the current search on validation by at least --min-gain questions

Validation (benchmarks/validation.json) is where settings are chosen. The test set (benchmarks/questions.json,
Seagate and KKR) is scored only with --final, once choices are done; marks on test filings are never used
for training. Question embeddings are cached in DATA/loop/vectors.json, so repeated scoring costs no API calls.

Run:  python -m src.review_loop pull --questions benchmarks/review_questions.txt --out sheet.md
      python -m src.review_loop mark judgments.json --reviewer claude
      python -m src.review_loop climb
"""

import argparse
from contextlib import closing
import datetime
import itertools
import json
from pathlib import Path
import re
import sys

import edgar_rag as rag
from src import benchmark, ledger, ranker

ROOT = Path(__file__).resolve().parent.parent
VALIDATION = ROOT / "benchmarks" / "validation.json"
TEST = ROOT / "benchmarks" / "questions.json"
SEARCH_ONLY_ANSWER = "Search only: no answer was generated. Mark which excerpts help answer the question."
GRID = {"l2": [0.1, 1.0, 10.0], "pool": [10, 20, 30, 50], "features": ["all", "base"]}
SHEET_CHARS = 1100   # excerpt text shown per excerpt on the judging sheet
WINDOW = 160         # characters kept around each question word when an excerpt is shortened


def loop_dir():
    return rag.DATA / "loop"


def read_questions(path):
    """Questions from a text file, one per line; blank lines and lines starting with # are skipped."""
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()]
    questions = [line for line in lines if line and not line.startswith("#")]
    if not questions:
        raise ValueError(f"No questions in {path}")
    return list(dict.fromkeys(questions))


def test_accessions():
    return set(json.loads(TEST.read_text(encoding="utf-8"))["filings"])


# ----------------------------------------------------------------------------- question vectors (cached)

def cached_vectors(questions):
    """Query embeddings, from DATA/loop/vectors.json where present; the rest embedded in batches and saved."""
    path = loop_dir() / "vectors.json"
    model = rag.required_env("EMBEDDING_MODEL") + " @ " + rag.required_env("MODEL_BASE_URL").rstrip("/")
    cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    known = cache.setdefault(model, {})
    missing = [q for q in questions if q not in known]
    if missing:
        for question, vector in zip(missing, rag.embed_many(missing, "query")):
            known[question] = vector
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cache), encoding="utf-8")
    return [known[q] for q in questions]


# ----------------------------------------------------------------------------- pull: excerpts to judge

def condense(text, terms, limit=SHEET_CHARS):
    """The excerpt, or when long its opening plus the passages richest in question words, in reading order,
    so a judge sees the evidence (a passage naming three question words beats one naming one)."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    if len(text) <= limit:
        return text
    lowered = text.lower()
    windows = []
    for term in terms:
        for match in re.finditer(re.escape(term), lowered):
            start, end = max(0, match.start() - WINDOW), match.end() + WINDOW
            hits = sum(term_ in lowered[start:end] for term_ in terms)
            windows.append((-hits, start, end))
    chosen, used = [(0, min(200, len(text)))], min(200, len(text))
    for _, start, end in sorted(windows):
        if used >= limit:
            break
        if any(start < b and a < end for a, b in chosen):
            continue
        end = min(end, start + limit - used)
        chosen.append((start, end))
        used += end - start
    chosen.sort()
    pieces = [text[a:b] for a, b in chosen]
    return " … ".join(pieces) + (" …" if chosen[-1][1] < len(text) else "")


def already_pulled(ledger_db):
    return {question: interaction_id for interaction_id, question in ledger_db.execute(
        "SELECT id, question FROM interactions WHERE status = 'search_only' ORDER BY id")}


def pull(questions, top_k, out, chars=SHEET_CHARS):
    """Search each question (plain hybrid search, no answer), log it, write a judging sheet. Returns ids."""
    with closing(rag.connect()) as db, closing(rag.connect_ledger()) as ledger_db:
        done = already_pulled(ledger_db)
        todo = [q for q in questions if q not in done]
        vectors = cached_vectors(todo) if todo else []
        for question, (vector, matches) in zip(todo, rag.search_many(db, todo, top_k, ranker=None, vectors=vectors)):
            result = rag._base_result(question, vector, matches)
            result.update(status="search_only", answer=SEARCH_ONLY_ANSWER, model=None)
            done[question] = ledger.log_interaction(ledger_db, result)
        ids = [done[q] for q in questions]
        lines = ["# Judging sheet", "",
                 "For each question: which excerpts help answer it (good) and which do not (wrong).", ""]
        for interaction_id in ids:
            interaction = ledger.get_interaction(ledger_db, interaction_id)
            terms = sorted(ranker.question_terms(interaction["question"]), key=len, reverse=True)
            lines += [f"## #{interaction_id}: {interaction['question']}", ""]
            for number, chunk in enumerate(interaction["retrieved"], 1):
                item = chunk["metadata"].get("item", "?")
                lines += [f"[{number}] {chunk['accession']} p.{chunk['page']} part {chunk['part']} · Item {item}",
                          condense(chunk["text"], terms, chars), ""]
    Path(out).write_text("\n".join(lines), encoding="utf-8")
    return ids


# ----------------------------------------------------------------------------- mark: save judgments

def apply_judgments(judgments, reviewer):
    """judgments: {"<interaction id>": {"good": [excerpt numbers], "wrong": [...],
    "answer_pages": [{"accession": ..., "page": ..., "note": ...}]}}. Returns (marks saved, answer pages saved)."""
    marks = pages_saved = 0
    with closing(rag.connect_ledger()) as ledger_db:
        for interaction_id, judgment in judgments.items():
            interaction = ledger.get_interaction(ledger_db, int(interaction_id))
            if interaction is None:
                raise ValueError(f"No interaction with id {interaction_id}")
            retrieved = interaction["retrieved"]
            for mark in ("good", "wrong"):
                for number in judgment.get(mark, []):
                    if not 1 <= int(number) <= len(retrieved):
                        raise ValueError(f"#{interaction_id} has no excerpt [{number}]")
                    chunk = retrieved[int(number) - 1]
                    ledger.mark_excerpt(ledger_db, interaction["id"], chunk["accession"], chunk["page"], chunk["part"],
                                        mark, reviewer=reviewer)
                    marks += 1
            for page in judgment.get("answer_pages", []):
                ledger.add_answer_page(ledger_db, interaction["id"], page["accession"], int(page["page"]),
                                       page.get("note"), reviewer=reviewer)
                pages_saved += 1
    return marks, pages_saved


# ----------------------------------------------------------------------------- train

def labeled_questions(ledger_db, reviewers=ledger.REVIEWERS):
    """[(question, vector, {(accession, page, part): 1/0}, {(accession, page): 1})] from the ledger.

    The latest mark per excerpt wins. Labels on test-set filings are dropped, so the test stays clean.
    """
    excluded = test_accessions()
    model = rag.required_env("EMBEDDING_MODEL")
    endpoint = rag.required_env("MODEL_BASE_URL").rstrip("/")
    marks = {}
    for interaction_id, accession, page, part, mark, reviewer in ledger_db.execute(
            """SELECT interaction_id, accession, page, part, mark, reviewer FROM excerpt_marks
               WHERE id IN (SELECT MAX(id) FROM excerpt_marks GROUP BY interaction_id, accession, page, part)"""):
        if mark != "cleared" and reviewer in reviewers and accession not in excluded:
            marks.setdefault(interaction_id, {})[(accession, page, part)] = 1 if mark == "good" else 0
    answer_pages = {}
    for interaction_id, accession, page, reviewer in ledger_db.execute(
            "SELECT interaction_id, accession, page, reviewer FROM answer_pages"):
        if reviewer in reviewers and accession not in excluded:
            answer_pages.setdefault(interaction_id, set()).add((accession, page))
    out = []
    for interaction_id in sorted(set(marks) | set(answer_pages)):
        question, vector, row_model, row_endpoint = ledger_db.execute(
            "SELECT question, question_vector, embedding_model, embedding_endpoint FROM interactions WHERE id = ?",
            (interaction_id,)).fetchone()
        if vector is None or (row_model, row_endpoint) != (model, endpoint):
            continue
        out.append((question, json.loads(vector), marks.get(interaction_id, {}), answer_pages.get(interaction_id, set())))
    return out


def training_examples(db, labeled):
    """(feature dict, label) pairs: each marked excerpt, plus every candidate chunk on an answer page.
    Labeled excerpts that search no longer proposes cannot be re-ranked, so they are counted and skipped."""
    examples, unreachable = [], 0
    if not labeled:
        return examples, unreachable
    pools = rag.candidates_many(db, [q for q, *_ in labeled], vectors=[v for _, v, *_ in labeled])
    for (question, _, marks, pages), (_, candidates) in zip(labeled, pools):
        rows = ranker.features(question, candidates)
        position = {(c["accession"], c["page"], c["part"]): i for i, c in enumerate(candidates)}
        labels = {}
        for i, candidate in enumerate(candidates):
            if (candidate["accession"], candidate["page"]) in pages:
                labels[i] = 1
        for key, label in marks.items():
            if key in position:
                labels[position[key]] = label   # an explicit mark beats the page-level label
            else:
                unreachable += 1
        examples += [(rows[i], label) for i, label in labels.items()]
    return examples, unreachable


def train_model(l2=1.0, pool=30, feature_set="all", reviewers=ledger.REVIEWERS):
    with closing(rag.connect()) as db, closing(rag.connect_ledger()) as ledger_db:
        examples, unreachable = training_examples(db, labeled_questions(ledger_db, reviewers))
    names = ranker.FEATURES if feature_set == "all" else ranker.BASE_FEATURES
    model = ranker.train(examples, names, l2=l2, pool=pool)
    model.update(feature_set=feature_set, unreachable=unreachable, reviewers=list(reviewers))
    return model


# ----------------------------------------------------------------------------- score

def score(questions_path, model, k=5, final=False):
    """(found count, total, {question id: rank or None}) for a benchmark file with or without a re-ranker."""
    if Path(questions_path).resolve() == TEST.resolve() and not final:
        raise ValueError("benchmarks/questions.json is the test set: score it once, at the end, with --final")
    _, questions = benchmark.load_questions(questions_path)
    texts = [q["question"] for q in questions]
    with closing(rag.connect()) as db:
        results = rag.search_many(db, texts, k, ranker=model, vectors=cached_vectors(texts))
    ranks = {}
    for q, (_, matches) in zip(questions, results):
        ranked = [m["page"] if m["accession"] == q["accession"] else None for m in matches]
        ranks[q["id"]] = benchmark.best_rank(ranked, set(q["pages"]))
    found = sum(rank is not None and rank <= k for rank in ranks.values())
    return found, len(questions), ranks


def log_history(entry):
    path = loop_dir() / "history.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {"ts": datetime.datetime.now(datetime.timezone.utc).isoformat(), **entry}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def climb(questions_path=VALIDATION, k=5, min_gain=2, grid=GRID, out=sys.stdout):
    """Train one model per grid setting, score each on validation, promote the best if it clearly wins."""
    plain, total, plain_ranks = score(questions_path, None, k)
    current = rag.load_ranker("auto")
    current_found = score(questions_path, current, k)[0] if current is not None else None
    bar = max(plain, current_found or 0)
    print(f"Plain hybrid search: {plain}/{total}" + (f" · current ranker: {current_found}/{total}"
                                                    if current is not None else " · no ranker yet"), file=out)
    rows = []
    for l2, pool, feature_set in itertools.product(grid["l2"], grid["pool"], grid["features"]):
        model = train_model(l2=l2, pool=pool, feature_set=feature_set)
        found, _, ranks = score(questions_path, model, k)
        rows.append((found, -abs(pool - 30), l2, pool, feature_set, model, ranks))
        print(f"  l2={l2:<5} pool={pool:<3} features={feature_set:<4} -> {found}/{total}", file=out, flush=True)
    found, _, l2, pool, feature_set, model, ranks = max(rows, key=lambda row: row[:2])
    gained = [qid for qid, rank in ranks.items() if (rank or 99) <= k < (plain_ranks[qid] or 99)]
    lost = [qid for qid, rank in ranks.items() if (plain_ranks[qid] or 99) <= k < (rank or 99)]
    promoted = found >= bar + min_gain
    print(f"Best: l2={l2} pool={pool} features={feature_set} -> {found}/{total} "
          f"({len(gained)} gained, {len(lost)} lost vs plain search) · trained on {model['examples']} examples "
          f"({model['positives']} good)", file=out)
    for qid in gained:
        print(f"  + {qid}", file=out)
    for qid in lost:
        print(f"  - {qid}", file=out)
    if promoted:
        ranker.save(model, rag.DATA / rag.RANKER_FILE)
        print(f"Promoted to {rag.DATA / rag.RANKER_FILE}: the app now uses it.", file=out)
    else:
        print(f"Not promoted: needs at least {bar + min_gain}/{total} (current best {bar} + {min_gain}).", file=out)
    log_history({"event": "climb", "plain": plain, "current": current_found, "best": found, "total": total,
                 "settings": {"l2": l2, "pool": pool, "features": feature_set}, "examples": model["examples"],
                 "positives": model["positives"], "promoted": promoted, "gained": gained, "lost": lost})
    return promoted


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("pull", help="Search questions and write a judging sheet")
    p.add_argument("--questions", required=True, help="Text file, one question per line")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--out", required=True, help="Judging sheet (markdown) to write")
    p.add_argument("--chars", type=int, default=SHEET_CHARS, help="Excerpt characters shown per excerpt")
    p = commands.add_parser("mark", help="Save judgments from a JSON file")
    p.add_argument("file")
    p.add_argument("--reviewer", choices=ledger.REVIEWERS, required=True)
    p = commands.add_parser("train", help="Fit the re-ranker and write it to a file")
    p.add_argument("--out", required=True)
    p.add_argument("--l2", type=float, default=1.0)
    p.add_argument("--pool", type=int, default=30)
    p.add_argument("--features", choices=["all", "base"], default="all")
    p = commands.add_parser("score", help="Found-in-top-k with or without a re-ranker")
    p.add_argument("--questions", default=str(VALIDATION))
    p.add_argument("--ranker", default="none", help="none, auto (DATA/ranker.json) or a model file")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--final", action="store_true", help="Allow scoring the test set (do this once)")
    p = commands.add_parser("climb", help="Grid-search settings on validation; promote a clear winner")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--min-gain", type=int, default=2)
    args = parser.parse_args(argv)

    import requests
    import sqlite3

    try:
        if args.command == "pull":
            ids = pull(read_questions(args.questions), args.top_k, args.out, args.chars)
            print(f"{len(ids)} questions on the judging sheet {args.out} (records #{min(ids)}-#{max(ids)})")
        elif args.command == "mark":
            marks, pages = apply_judgments(json.loads(Path(args.file).read_text(encoding="utf-8")), args.reviewer)
            print(f"Saved {marks} excerpt marks and {pages} answer pages as {args.reviewer}")
        elif args.command == "train":
            model = train_model(args.l2, args.pool, args.features)
            ranker.save(model, args.out)
            print(f"Trained on {model['examples']} examples ({model['positives']} good, "
                  f"{model['unreachable']} marked excerpts out of reach); wrote {args.out}")
        elif args.command == "score":
            model = None if args.ranker == "none" else rag.load_ranker("auto") if args.ranker == "auto" \
                else ranker.load(args.ranker)
            found, total, _ = score(args.questions, model, args.k, final=args.final)
            print(f"{found}/{total} questions find an answer page in the top {args.k}")
            if args.final:
                log_history({"event": "test", "ranker": args.ranker, "found": found, "total": total})
        else:
            climb(k=args.k, min_gain=args.min_gain)
    except (ValueError, KeyError, OSError, sqlite3.Error, requests.RequestException) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
