"""Learned re-ranker: the "decision model" that picks which search candidates reach the LLM.

Hybrid search (edgar_rag.search_many) proposes candidates; this model re-orders the best `pool` of them.
It does not memorize chunks or filings. It scores each (question, chunk) pair from general features:
how the two searches ranked it, whether the chunk is a table or a financial statement, which 10-K Item
it sits in, whether the question asks for a number, how many question words the chunk contains, and how
strongly the candidates agree on one filing. So what it learns from one filing's marks carries over to
other filings.

Training data: excerpt marks and answer pages in the feedback ledger (src/ledger.py), from you in the app
or from Claude in the review loop (src/review_loop.py). The model is a small logistic regression in numpy:
no GPU, no extra dependencies, and a JSON file you can read.
"""

import json
import math
from pathlib import Path
import re

from src import pages

QUESTION_WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = set("a an and are as at by did do does for from has have how in is it its of on or the their this to "
                "was were what when where which who why with much many".split())
NUMBER_QUESTION = re.compile(
    r"how much|how many|\btotal\b|\bratio\b|\brate\b|percent|margin|share of|\b(revenues?|sales|income|earnings|"
    r"cash|assets|debt|equity|inventor(y|ies)|dividends?|repurchas\w*|backlog|expenses?|eps)\b", re.IGNORECASE)
STATEMENT = re.compile(r"consolidated (statements? of|balance sheets?)|statements? of (cash flows|operations|income)",
                       re.IGNORECASE)
TABLE_ROWS = 8      # numeric rows at which a chunk counts as fully "table"
FOCUS_TOP = 20      # candidates used to measure how strongly search agrees on one filing

FEATURES = ["fused", "fused_rr", "sim", "vector_rr", "keyword_rr", "coverage", "focus",
            "table", "statement", "item8", "item7", "risk",
            "num_x_table", "num_x_statement", "num_x_item8", "num_x_item7", "num_x_risk"]
BASE_FEATURES = FEATURES[:7]   # search signals only, no page-type knowledge


def _stem(word):
    return word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith("ss") else word


def question_terms(question):
    return {_stem(w) for w in QUESTION_WORD.findall(question.lower()) if len(w) > 1 and w not in STOPWORDS}


def is_number_question(question):
    return bool(NUMBER_QUESTION.search(question))


def features(question, candidates):
    """One feature dict per candidate. Each candidate: text, metadata, accession, score (cosine similarity),
    fused (RRF score), and optional vector_rank / keyword_rank; candidates are in fused order."""
    terms = question_terms(question)
    numeric = 1.0 if is_number_question(question) else 0.0
    top = [c["accession"] for c in candidates[:FOCUS_TOP]]
    rows = []
    for rank, candidate in enumerate(candidates, 1):
        text = candidate["text"]
        item = (candidate.get("metadata") or {}).get("item")
        words = {_stem(w) for w in QUESTION_WORD.findall(text.lower())}
        table = min(pages.numeric_rows(text) / TABLE_ROWS, 1.0)
        statement = 1.0 if STATEMENT.search(text) else 0.0
        item8 = 1.0 if item == "8" else 0.0
        item7 = 1.0 if item in ("7", "7A") else 0.0
        risk = 1.0 if item == "1A" else 0.0
        rows.append({
            "fused": candidate["fused"] * 61,  # RRF scores are ~1/61 at best: scale to about 0..2
            "fused_rr": 1 / rank,
            "sim": candidate["score"],
            "vector_rr": 1 / candidate["vector_rank"] if candidate.get("vector_rank") else 0.0,
            "keyword_rr": 1 / candidate["keyword_rank"] if candidate.get("keyword_rank") else 0.0,
            "coverage": len(terms & words) / len(terms) if terms else 0.0,
            "focus": top.count(candidate["accession"]) / len(top) if top else 0.0,
            "table": table, "statement": statement, "item8": item8, "item7": item7, "risk": risk,
            "num_x_table": numeric * table, "num_x_statement": numeric * statement,
            "num_x_item8": numeric * item8, "num_x_item7": numeric * item7, "num_x_risk": numeric * risk,
        })
    return rows


def train(examples, feature_names=FEATURES, l2=1.0, pool=30, steps=2000, learning_rate=0.1):
    """Fit a logistic regression on [(feature dict, label 0/1), ...]. Returns the model as a plain dict."""
    import numpy as np

    if not examples:
        raise ValueError("No labeled examples to train on")
    labels = np.array([label for _, label in examples], dtype=float)
    if labels.min() == labels.max():
        raise ValueError("Training needs both good and wrong examples")
    x = np.array([[row[name] for name in feature_names] for row, _ in examples], dtype=float)
    mean, std = x.mean(axis=0), x.std(axis=0)
    std[std == 0] = 1.0
    z = (x - mean) / std
    # Balance the classes so a pile of "wrong" marks does not teach the model to call everything wrong.
    weight = np.where(labels == 1, 0.5 / labels.mean(), 0.5 / (1 - labels.mean()))
    w, b = np.zeros(len(feature_names)), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(z @ w + b)))
        error = weight * (p - labels)
        w -= learning_rate * (z.T @ error / len(labels) + l2 * w / len(labels))
        b -= learning_rate * error.mean()
    return {"features": list(feature_names), "mean": mean.tolist(), "std": std.tolist(), "weights": w.tolist(),
            "bias": float(b), "l2": l2, "pool": pool, "examples": len(examples), "positives": int(labels.sum())}


def scores(model, rows):
    out = []
    for row in rows:
        total = model["bias"]
        for name, mean, std, weight in zip(model["features"], model["mean"], model["std"], model["weights"]):
            total += weight * (row[name] - mean) / std
        out.append(total)
    return out


def rerank(model, question, candidates):
    """Candidates (in fused order) re-ordered: the top `pool` by model score, the rest after them unchanged."""
    pool = max(1, int(model.get("pool", 30)))
    head, tail = candidates[:pool], candidates[pool:]
    # Features over the full list (as in training: "focus" looks at the top 20), scores for the head only.
    ranked = scores(model, features(question, candidates)[:pool])
    order = sorted(range(len(head)), key=lambda i: (-ranked[i], i))
    return [head[i] for i in order] + tail


def save(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(model, indent=2), encoding="utf-8")


_CACHE = {}


def load(path):
    """The model at path, or None if there is no file. Re-read only when the file changes."""
    path = Path(path)
    try:
        stamp = path.stat().st_mtime_ns
    except FileNotFoundError:
        return None
    if _CACHE.get(path) and _CACHE[path][0] == stamp:
        return _CACHE[path][1]
    model = json.loads(path.read_text(encoding="utf-8"))
    if not all(isinstance(model.get(key), list) for key in ("features", "mean", "std", "weights")) or \
            not all(math.isfinite(w) for w in model["weights"]):
        raise ValueError(f"{path} is not a valid ranker model")
    _CACHE[path] = (stamp, model)
    return model
