from contextlib import closing
import sqlite3
import tempfile
import unittest
from pathlib import Path

from src import ledger


def make_result(question, vector, status="answered", answer="Revenue was 42. [1]",
                embedding_model="embedding", endpoint="http://localhost:8000/v1"):
    match = {"accession": "0000320193-25-000001", "page": 3, "part": 0, "score": 0.9, "text": "Revenue was 42.",
             "metadata": {"cik": "0000320193", "form": "10-K"}}
    return {"question": question, "status": status, "answer": answer, "raw_answer": answer,
            "refs": [1] if status == "answered" else [], "sources": ["[1] example source"], "matches": [match],
            "examples": [], "model": "chat", "embedding_model": embedding_model,
            "embedding_endpoint": endpoint, "question_vector": vector}


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = ledger.connect(Path(self.tmp.name) / "nested" / "ledger.sqlite3")
        self.addCleanup(self.db.close)

    def examples(self, vector=(1.0, 0.0), **kwargs):
        return ledger.approved_examples(self.db, list(vector), "embedding", "http://localhost:8000/v1", **kwargs)

    def test_log_and_feedback_validation(self):
        interaction = ledger.log_interaction(self.db, make_result("Revenue?", [1.0, 0.0]))
        row = self.db.execute("SELECT question, status, refs, retrieved, example_ids FROM interactions").fetchone()
        self.assertEqual(row[:3], ("Revenue?", "answered", "[1]"))
        self.assertIn("Revenue was 42.", row[3])
        self.assertEqual(row[4], "[]")
        ledger.add_feedback(self.db, interaction, "approved", note="  looks right ")
        self.assertEqual(self.db.execute("SELECT verdict, note FROM feedback").fetchone(), ("approved", "looks right"))
        for bad in [dict(verdict="maybe"), dict(verdict="corrected"), dict(verdict="corrected", corrected_answer="  "),
                    dict(verdict="approved", corrected_answer="text")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ledger.add_feedback(self.db, interaction, **bad)
        with self.assertRaisesRegex(ValueError, "No interaction"):
            ledger.add_feedback(self.db, 999, "approved")
        # A question that was never embedded (empty index) can still be logged.
        ledger.log_interaction(self.db, make_result("Empty?", None, status="no_context", answer="I don't know"))

    def test_excerpt_marks_latest_wins_and_only_retrieved(self):
        interaction = ledger.log_interaction(self.db, make_result("Revenue?", [1.0, 0.0]))
        excerpt = ("0000320193-25-000001", 3, 0)
        self.assertEqual(ledger.get_interaction(self.db, interaction)["marks"], {})
        ledger.mark_excerpt(self.db, interaction, *excerpt, "wrong")
        ledger.mark_excerpt(self.db, interaction, *excerpt, "good")
        self.assertEqual(ledger.excerpt_marks(self.db, interaction), {excerpt: {"mark": "good", "reviewer": "you"}})
        ledger.mark_excerpt(self.db, interaction, *excerpt, "wrong", reviewer="claude")
        self.assertEqual(ledger.excerpt_marks(self.db, interaction), {excerpt: {"mark": "wrong", "reviewer": "claude"}})
        self.assertEqual(ledger.recent_interactions(self.db)[0]["marked"], 1)
        ledger.mark_excerpt(self.db, interaction, *excerpt, "cleared")
        self.assertEqual(ledger.get_interaction(self.db, interaction)["marks"], {})
        self.assertEqual(ledger.recent_interactions(self.db)[0]["marked"], 0)
        # Every mark is kept, so the history of judgments is never lost.
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM excerpt_marks").fetchone()[0], 4)
        for args, message in [((interaction, *excerpt, "maybe"), "Mark must be"),
                              ((interaction, "0000320193-25-000001", 4, 0, "good"), "was not retrieved"),
                              ((999, *excerpt, "good"), "No interaction")]:
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, message):
                ledger.mark_excerpt(self.db, *args)
        with self.assertRaisesRegex(ValueError, "Reviewer must be"):
            ledger.mark_excerpt(self.db, interaction, *excerpt, "good", reviewer="robot")

    def test_answer_pages(self):
        interaction = ledger.log_interaction(self.db, make_result("Revenue by region?", [1.0, 0.0]))
        ledger.add_answer_page(self.db, interaction, " 0000320193-25-000001 ", 78, note=" Note 15 table ")
        ledger.add_answer_page(self.db, interaction, "0000320193-25-000001", 79, reviewer="claude")
        stored = ledger.get_interaction(self.db, interaction)["answer_pages"]
        self.assertEqual([(p["accession"], p["page"], p["note"], p["reviewer"]) for p in stored],
                         [("0000320193-25-000001", 78, "Note 15 table", "you"), ("0000320193-25-000001", 79, None, "claude")])
        for args, message in [((interaction, "", 78), "Choose the filing"), ((interaction, "a", 0), "1 or more"),
                              ((interaction, "a", "78"), "1 or more"), ((999, "a", 78), "No interaction")]:
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, message):
                ledger.add_answer_page(self.db, *args)

    def test_mark_tables_without_reviewer_gain_it(self):
        path = Path(self.tmp.name) / "step1.sqlite3"
        old = sqlite3.connect(path)
        old.executescript(ledger.SCHEMA.replace(",\n    reviewer TEXT NOT NULL DEFAULT 'you' CHECK (reviewer IN ('you', 'claude'))", ""))
        old.close()
        with closing(ledger.connect(path)) as db:
            for table in ("excerpt_marks", "answer_pages"):
                self.assertIn("reviewer", {row[1] for row in db.execute(f"PRAGMA table_info({table})")})

    def test_older_ledger_gains_calculation_column(self):
        path = Path(self.tmp.name) / "old.sqlite3"
        old = sqlite3.connect(path)
        old.execute("""CREATE TABLE interactions (id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL,
            question TEXT NOT NULL, status TEXT NOT NULL, answer TEXT NOT NULL, raw_answer TEXT, refs TEXT NOT NULL,
            sources TEXT NOT NULL, retrieved TEXT NOT NULL, question_vector TEXT, chat_model TEXT,
            embedding_model TEXT NOT NULL, embedding_endpoint TEXT NOT NULL, example_ids TEXT NOT NULL)""")
        old.execute("""INSERT INTO interactions (ts, question, status, answer, refs, sources, retrieved,
            embedding_model, embedding_endpoint, example_ids) VALUES ('t', 'Old?', 'answered', 'A', '[]', '[]', '[]', 'e', 'u', '[]')""")
        old.commit()
        old.close()
        with closing(ledger.connect(path)) as db:
            self.assertIsNone(ledger.get_interaction(db, 1)["calculation"])
            result = make_result("New?", [1.0, 0.0])
            result["calculation"] = {"operation": "percent_of", "verified": True, "display": "25%"}
            new_id = ledger.log_interaction(db, result)
            self.assertEqual(ledger.get_interaction(db, new_id)["calculation"]["display"], "25%")
            result["calculation"] = {"operation": None, "verified": False}
            ledger.log_interaction(db, result)
            result["calculation"] = {"operation": "ratio", "verified": False}
            ledger.log_interaction(db, result)
            self.assertEqual([row["check"] for row in ledger.recent_interactions(db)],
                             ["needs review", "none", "verified", None])

    def test_approved_examples_selection(self):
        def logged(question, vector, *verdicts, **kwargs):
            interaction = ledger.log_interaction(self.db, make_result(question, vector, **kwargs))
            for verdict in verdicts:
                ledger.add_feedback(self.db, interaction, verdict,
                                    corrected_answer="Fixed: revenue was 42 million. [1]" if verdict == "corrected" else None)
            return interaction

        approved = logged("Approved", [1.0, 0.0], "approved")
        corrected = logged("Corrected", [1.0, 0.2], "rejected", "corrected")
        logged("Rejected", [1.0, 0.0], "rejected")
        logged("Approved then rejected", [1.0, 0.0], "approved", "rejected")
        logged("No feedback", [1.0, 0.0])
        logged("Approved refusal", [1.0, 0.0], "approved", status="invalid_citations", answer="I don't know")
        logged("Other model", [1.0, 0.0], "approved", embedding_model="other")
        logged("Unrelated", [0.0, 1.0], "approved")
        logged("Other dimensions", [1.0, 0.0, 0.0], "approved")

        found = self.examples()
        self.assertEqual([e["interaction_id"] for e in found], [approved, corrected])
        self.assertEqual(found[0]["answer"], "Revenue was 42. [1]")
        self.assertEqual((found[1]["verdict"], found[1]["answer"]), ("corrected", "Fixed: revenue was 42 million. [1]"))
        self.assertEqual(len(self.examples(k=1)), 1)
        self.assertEqual(self.examples(k=0), [])
        self.assertEqual(ledger.approved_examples(self.db, None, "embedding", "http://localhost:8000/v1"), [])


if __name__ == "__main__":
    unittest.main()
