"""Persistent human-in-the-loop feedback ledger (SQLite).

Every question asked is logged as an *interaction* (question, retrieved chunks, model answer).
A person can then add *feedback*: approve it, reject it, or correct it. Approved and corrected
answers to similar past questions are fed back into future prompts as reviewed examples.

The ledger is a separate file from the chunk index, so deleting data/index.sqlite3 to rebuild
the index never deletes feedback.
"""

import datetime
import json
from pathlib import Path
import sqlite3

from src.vectors import cosine

VERDICTS = ("approved", "rejected", "corrected")
# Minimum question-to-question cosine similarity for a past example to be reused.
EXAMPLE_MIN_SCORE = 0.5

SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    question TEXT NOT NULL,
    status TEXT NOT NULL,              -- answered | no_context | invalid_citations | unverified | not_calculable
    answer TEXT NOT NULL,              -- the text shown to the user
    raw_answer TEXT,                   -- model output; NULL if the model was not called
    refs TEXT NOT NULL,                -- JSON list of valid citation numbers
    sources TEXT NOT NULL,             -- JSON list of formatted source lines
    retrieved TEXT NOT NULL,           -- JSON list of retrieved chunks
    question_vector TEXT,              -- JSON embedding of the question; NULL if not embedded
    chat_model TEXT,
    embedding_model TEXT NOT NULL,
    embedding_endpoint TEXT NOT NULL,
    example_ids TEXT NOT NULL,         -- JSON list of interaction ids used as examples
    calculation TEXT                   -- JSON calculation receipt (src/calc.py); NULL when no check ran
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    interaction_id INTEGER NOT NULL REFERENCES interactions(id),
    ts TEXT NOT NULL,
    verdict TEXT NOT NULL CHECK (verdict IN ('approved', 'rejected', 'corrected')),
    corrected_answer TEXT,
    note TEXT,
    CHECK (verdict != 'corrected' OR length(trim(coalesce(corrected_answer, ''))) > 0)
);
CREATE INDEX IF NOT EXISTS feedback_interaction ON feedback(interaction_id);
"""


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def connect(path):
    """Open (and create if needed) the ledger database at path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA foreign_keys = ON")
    db.executescript(SCHEMA)
    # Ledgers created before calculation receipts existed lack this column; add it in place.
    columns = {row[1] for row in db.execute("PRAGMA table_info(interactions)")}
    if "calculation" not in columns:
        with db:
            db.execute("ALTER TABLE interactions ADD COLUMN calculation TEXT")
    return db


def log_interaction(db, result):
    """Store one ask_structured() / answer_structured() result, with its calculation receipt if any. Returns the id."""
    retrieved = [{key: match[key] for key in ("accession", "page", "part", "score", "text", "metadata")}
                 for match in result["matches"]]
    vector = result.get("question_vector")
    calculation = result.get("calculation")
    with db:
        cursor = db.execute(
            """INSERT INTO interactions (ts, question, status, answer, raw_answer, refs, sources, retrieved,
               question_vector, chat_model, embedding_model, embedding_endpoint, example_ids, calculation)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (_now(), result["question"], result["status"], result["answer"], result["raw_answer"],
             json.dumps(result["refs"]), json.dumps(result["sources"]), json.dumps(retrieved, ensure_ascii=False),
             json.dumps(vector) if vector is not None else None, result["model"],
             result["embedding_model"], result["embedding_endpoint"],
             json.dumps([example["interaction_id"] for example in result.get("examples", [])]),
             json.dumps(calculation, ensure_ascii=False) if calculation is not None else None))
    return cursor.lastrowid


def add_feedback(db, interaction_id, verdict, corrected_answer=None, note=None):
    """Record a human verdict on an interaction. The most recent feedback for an interaction wins."""
    if verdict not in VERDICTS:
        raise ValueError(f"Verdict must be one of {', '.join(VERDICTS)}")
    corrected_answer = (corrected_answer or "").strip() or None
    if verdict == "corrected" and not corrected_answer:
        raise ValueError("A correction needs the corrected answer text")
    if verdict != "corrected" and corrected_answer:
        raise ValueError("Only a correction takes corrected answer text")
    if db.execute("SELECT 1 FROM interactions WHERE id = ?", (interaction_id,)).fetchone() is None:
        raise ValueError(f"No interaction with id {interaction_id}")
    with db:
        cursor = db.execute(
            "INSERT INTO feedback (interaction_id, ts, verdict, corrected_answer, note) VALUES (?, ?, ?, ?, ?)",
            (interaction_id, _now(), verdict, corrected_answer, (note or "").strip() or None))
    return cursor.lastrowid


LATEST_VERDICT = "(SELECT verdict FROM feedback WHERE interaction_id = i.id ORDER BY id DESC LIMIT 1)"
JSON_FIELDS = ("refs", "sources", "retrieved", "example_ids")


def recent_interactions(db, limit=50):
    """Newest interactions first, each with its latest verdict (None if not yet reviewed) and its calculation
    check: "verified", "needs review", "none" (checked, nothing to calculate) or None (no check ran)."""
    rows = db.execute(f"""SELECT i.id, i.ts, i.question, i.status, {LATEST_VERDICT},
                                 CASE WHEN i.calculation IS NULL THEN NULL
                                      WHEN json_extract(i.calculation, '$.operation') IS NULL THEN 'none'
                                      WHEN json_extract(i.calculation, '$.verified') THEN 'verified'
                                      ELSE 'needs review' END
                          FROM interactions i ORDER BY i.id DESC LIMIT ?""", (limit,)).fetchall()
    return [dict(zip(("id", "ts", "question", "status", "verdict", "check"), row)) for row in rows]


def get_interaction(db, interaction_id):
    """One interaction with its JSON fields decoded and its feedback history (oldest first); None if missing."""
    cursor = db.execute("""SELECT id, ts, question, status, answer, raw_answer, refs, sources, retrieved,
                           chat_model, embedding_model, example_ids, calculation FROM interactions WHERE id = ?""",
                        (interaction_id,))
    row = cursor.fetchone()
    if row is None:
        return None
    interaction = dict(zip([column[0] for column in cursor.description], row))
    for field in JSON_FIELDS:
        interaction[field] = json.loads(interaction[field])
    interaction["calculation"] = json.loads(interaction["calculation"]) if interaction["calculation"] else None
    interaction["feedback"] = [
        dict(zip(("id", "ts", "verdict", "corrected_answer", "note"), feedback))
        for feedback in db.execute("""SELECT id, ts, verdict, corrected_answer, note FROM feedback
                                      WHERE interaction_id = ? ORDER BY id""", (interaction_id,))]
    return interaction


def approved_examples(db, question_vector, embedding_model, embedding_endpoint, k=3, min_score=EXAMPLE_MIN_SCORE):
    """Return up to k reviewed past Q&A pairs whose questions are most similar to question_vector.

    Uses each interaction's latest feedback: a correction supplies its corrected text; an approval
    supplies the original answer (only if that answer was a cited, valid one). Rejected interactions
    and those embedded with a different model or endpoint are skipped.
    """
    if k < 1 or question_vector is None:
        return []
    rows = db.execute(
        """SELECT i.id, i.question, i.answer, i.question_vector, f.verdict, f.corrected_answer
           FROM interactions i
           JOIN feedback f ON f.id = (SELECT MAX(id) FROM feedback WHERE interaction_id = i.id)
           WHERE i.question_vector IS NOT NULL AND i.embedding_model = ? AND i.embedding_endpoint = ?
             AND (f.verdict = 'corrected' OR (f.verdict = 'approved' AND i.status = 'answered'))""",
        (embedding_model, embedding_endpoint)).fetchall()
    examples = []
    for interaction_id, question, answer, vector, verdict, corrected in rows:
        vector = json.loads(vector)
        if len(vector) != len(question_vector):
            continue
        score = cosine(question_vector, vector)
        if score >= min_score:
            examples.append({"interaction_id": interaction_id, "question": question, "score": score,
                             "verdict": verdict, "answer": corrected if verdict == "corrected" else answer})
    return sorted(examples, key=lambda example: example["score"], reverse=True)[:k]
