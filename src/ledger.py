"""Persistent human-in-the-loop feedback ledger (SQLite).

Every question asked is logged as an *interaction* (question, retrieved chunks, model answer).
A person can then add *feedback*: approve it, reject it, or correct it. Approved and corrected
answers to similar past questions are fed back into future prompts as reviewed examples.

Feedback can also be finer-grained: each retrieved excerpt can be marked good or wrong for its question,
and the page where the answer really is can be recorded. Those are labels for improving search ranking.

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
-- Excerpt-level feedback: was this retrieved excerpt useful for this question? The latest mark per excerpt wins;
-- 'cleared' takes a mark back. These (question, excerpt, label) rows are training data for ranking.
CREATE TABLE IF NOT EXISTS excerpt_marks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    interaction_id INTEGER NOT NULL REFERENCES interactions(id),
    ts TEXT NOT NULL,
    accession TEXT NOT NULL,
    page INTEGER NOT NULL,
    part INTEGER NOT NULL,
    mark TEXT NOT NULL CHECK (mark IN ('good', 'wrong', 'cleared')),
    reviewer TEXT NOT NULL DEFAULT 'you' CHECK (reviewer IN ('you', 'claude'))
);
CREATE INDEX IF NOT EXISTS excerpt_marks_interaction ON excerpt_marks(interaction_id);
-- Where the answer actually is, when search did not bring that page back (or it is not indexed yet).
CREATE TABLE IF NOT EXISTS answer_pages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    interaction_id INTEGER NOT NULL REFERENCES interactions(id),
    ts TEXT NOT NULL,
    accession TEXT NOT NULL CHECK (length(trim(accession)) > 0),
    page INTEGER NOT NULL CHECK (page > 0),
    note TEXT,
    reviewer TEXT NOT NULL DEFAULT 'you' CHECK (reviewer IN ('you', 'claude'))
);
CREATE INDEX IF NOT EXISTS answer_pages_interaction ON answer_pages(interaction_id);
"""
MARKS = ("good", "wrong", "cleared")
# Who gave excerpt-level feedback: you in the app, or Claude judging excerpts in the review loop (src/review_loop.py).
REVIEWERS = ("you", "claude")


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
    # Mark tables created before the reviewer column existed: every earlier mark came from the app.
    for table in ("excerpt_marks", "answer_pages"):
        if "reviewer" not in {row[1] for row in db.execute(f"PRAGMA table_info({table})")}:
            with db:
                db.execute(f"ALTER TABLE {table} ADD COLUMN reviewer TEXT NOT NULL DEFAULT 'you' "
                           "CHECK (reviewer IN ('you', 'claude'))")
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


def _require_interaction(db, interaction_id):
    row = db.execute("SELECT retrieved FROM interactions WHERE id = ?", (interaction_id,)).fetchone()
    if row is None:
        raise ValueError(f"No interaction with id {interaction_id}")
    return json.loads(row[0])


def _check_reviewer(reviewer):
    if reviewer not in REVIEWERS:
        raise ValueError(f"Reviewer must be one of {', '.join(REVIEWERS)}")


def mark_excerpt(db, interaction_id, accession, page, part, mark, reviewer="you"):
    """Mark one retrieved excerpt of an interaction 'good' or 'wrong' for its question ('cleared' takes it back).

    Only excerpts that were retrieved for that interaction can be marked, so every mark is a judgment
    on something the reviewer actually saw.
    """
    if mark not in MARKS:
        raise ValueError(f"Mark must be one of {', '.join(MARKS)}")
    _check_reviewer(reviewer)
    retrieved = _require_interaction(db, interaction_id)
    if not any((c["accession"], c["page"], c["part"]) == (accession, page, part) for c in retrieved):
        raise ValueError(f"Excerpt {accession} page {page} part {part} was not retrieved for interaction {interaction_id}")
    with db:
        cursor = db.execute("""INSERT INTO excerpt_marks (interaction_id, ts, accession, page, part, mark, reviewer)
                               VALUES (?, ?, ?, ?, ?, ?, ?)""",
                            (interaction_id, _now(), accession, page, part, mark, reviewer))
    return cursor.lastrowid


def excerpt_marks(db, interaction_id):
    """{(accession, page, part): {"mark": 'good' | 'wrong', "reviewer": 'you' | 'claude'}} from the latest mark
    per excerpt; cleared marks are left out. A later mark by either reviewer replaces an earlier one."""
    rows = db.execute("""SELECT accession, page, part, mark, reviewer FROM excerpt_marks
                         WHERE id IN (SELECT MAX(id) FROM excerpt_marks WHERE interaction_id = ?
                                      GROUP BY accession, page, part)""", (interaction_id,)).fetchall()
    return {(accession, page, part): {"mark": mark, "reviewer": reviewer}
            for accession, page, part, mark, reviewer in rows if mark != "cleared"}


def add_answer_page(db, interaction_id, accession, page, note=None, reviewer="you"):
    """Record the filing page where the answer actually is (e.g. a page search missed). Returns the id."""
    accession = (accession or "").strip()
    if not accession:
        raise ValueError("Choose the filing the answer is in")
    if not isinstance(page, int) or page < 1:
        raise ValueError("The page number must be 1 or more")
    _check_reviewer(reviewer)
    _require_interaction(db, interaction_id)
    with db:
        cursor = db.execute("""INSERT INTO answer_pages (interaction_id, ts, accession, page, note, reviewer)
                               VALUES (?, ?, ?, ?, ?, ?)""",
                            (interaction_id, _now(), accession, page, (note or "").strip() or None, reviewer))
    return cursor.lastrowid


LATEST_VERDICT = "(SELECT verdict FROM feedback WHERE interaction_id = i.id ORDER BY id DESC LIMIT 1)"
JSON_FIELDS = ("refs", "sources", "retrieved", "example_ids")


def recent_interactions(db, limit=50):
    """Newest interactions first, each with its latest verdict (None if not yet reviewed), its calculation
    check: "verified", "needs review", "none" (checked, nothing to calculate) or None (no check ran), and
    "marked": how many of its excerpts currently carry a good or wrong mark."""
    rows = db.execute(f"""SELECT i.id, i.ts, i.question, i.status, {LATEST_VERDICT},
                                 CASE WHEN i.calculation IS NULL THEN NULL
                                      WHEN json_extract(i.calculation, '$.operation') IS NULL THEN 'none'
                                      WHEN json_extract(i.calculation, '$.verified') THEN 'verified'
                                      ELSE 'needs review' END,
                                 (SELECT COUNT(*) FROM excerpt_marks m WHERE m.mark != 'cleared' AND m.id IN
                                     (SELECT MAX(id) FROM excerpt_marks WHERE interaction_id = i.id
                                      GROUP BY accession, page, part))
                          FROM interactions i ORDER BY i.id DESC LIMIT ?""", (limit,)).fetchall()
    return [dict(zip(("id", "ts", "question", "status", "verdict", "check", "marked"), row)) for row in rows]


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
    interaction["marks"] = excerpt_marks(db, interaction_id)
    interaction["answer_pages"] = [
        dict(zip(("id", "ts", "accession", "page", "note", "reviewer"), row))
        for row in db.execute("""SELECT id, ts, accession, page, note, reviewer FROM answer_pages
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
