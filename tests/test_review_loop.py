"""Tests for the learned re-ranker (src/ranker.py) and the review loop that trains it (src/review_loop.py)."""

from contextlib import closing
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import edgar_rag as rag
from src import ledger, ranker, review_loop

ENV = {"MODEL_BASE_URL": "http://localhost:8000/v1", "EMBEDDING_MODEL": "embedding", "CHAT_MODEL": "chat"}
ACCESSION = "0000320193-25-000001"
FILING = {"cik": "0000320193", "form": "10-K", "date": "2025-10-31", "accession": ACCESSION,
          "url": "https://www.sec.gov/example"}
PROSE = "Revenue discussion. Revenue grew because customers bought more. Total revenue trends are discussed here."
TABLE = "Consolidated Statements of Operations\n" + "\n".join(f"Line {n} {1000 + n:,} {2000 + n:,}" for n in range(10)) \
        + "\nTotal net revenue 9,999 8,888"
QUESTIONS = {"What was total net revenue?": [1.0, 0.0], "How much were total net sales?": [1.0, 0.05],
             "How much revenue did the company report?": [1.0, 0.1]}


def candidate(text, item, fused, score=0.5, accession=ACCESSION, **ranks):
    return {"accession": accession, "page": 1, "part": 0, "text": text, "metadata": {"item": item},
            "score": score, "fused": fused, **ranks}


class RankerTests(unittest.TestCase):
    def test_features_and_question_types(self):
        self.assertTrue(ranker.is_number_question("How much cash did it hold?"))
        self.assertFalse(ranker.is_number_question("How does the company describe its bottlers?"))
        rows = ranker.features("What was total net revenue?", [candidate(PROSE, "7", 2 / 61, vector_rank=1),
                                                               candidate(TABLE, "8", 1 / 61, keyword_rank=2)])
        self.assertEqual((rows[0]["fused_rr"], rows[0]["vector_rr"], rows[0]["keyword_rr"]), (1.0, 1.0, 0.0))
        self.assertEqual((rows[1]["table"], rows[1]["statement"], rows[1]["num_x_item8"]), (1.0, 1.0, 1.0))
        self.assertEqual(rows[0]["table"], 0.0)
        self.assertEqual(rows[1]["focus"], 1.0)
        self.assertAlmostEqual(rows[1]["coverage"], 1.0)  # total, net, revenue all appear in the table

    def test_train_rerank_save_load(self):
        question = "What was total net revenue?"
        candidates = [candidate(PROSE, "7", 2 / 61), candidate(TABLE, "8", 1 / 61)]
        rows = ranker.features(question, candidates)
        model = ranker.train([(rows[0], 0), (rows[1], 1)] * 3, l2=0.1, pool=2)
        self.assertEqual([c["text"] for c in ranker.rerank(model, question, candidates)], [TABLE, PROSE])
        with self.assertRaisesRegex(ValueError, "both good and wrong"):
            ranker.train([(rows[0], 1)])
        with self.assertRaisesRegex(ValueError, "No labeled"):
            ranker.train([])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.json"
            self.assertIsNone(ranker.load(path))
            ranker.save(model, path)
            self.assertEqual(ranker.load(path)["weights"], model["weights"])


class ReviewLoopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name)
        self.embedded = []
        for patcher in (patch.object(rag, "DATA", self.data), patch.dict(os.environ, ENV),
                        patch.object(rag, "embed_many", side_effect=self.embed_many),
                        patch.object(rag, "embed", side_effect=lambda text, kind: self.embed_many([text], kind)[0])):
            patcher.start()
            self.addCleanup(patcher.stop)
        # Page 1 is prose that looks closest to every question; page 2 is the statement that answers them.
        with closing(rag.connect()) as db:
            rag.write_chunks(db, {**FILING, "item": "7"}, 1, [PROSE], [[1.0, 0.0]])
            rag.write_chunks(db, {**FILING, "item": "8"}, 2, [TABLE], [[0.8, 0.6]])
            rag.write_chunks(db, {**FILING, "item": "1"}, 3, ["Employees and offices."], [[0.0, 1.0]])
        self.validation = self.data / "validation.json"
        self.validation.write_text(json.dumps({"filings": {ACCESSION: {"cik": "0000320193"}}, "questions": [
            {"id": f"q{i}", "accession": ACCESSION, "question": q, "pages": [2]} for i, q in enumerate(QUESTIONS)]}))

    def embed_many(self, texts, kind):
        self.embedded += list(texts)
        return [QUESTIONS.get(text, [0.5, 0.5]) for text in texts]

    def test_pull_mark_train_score_climb(self):
        questions = self.data / "questions.txt"
        questions.write_text("# training\nWhat was total net revenue?\n\nHow much were total net sales?\n")
        sheet = self.data / "sheet.md"
        ids = review_loop.pull(review_loop.read_questions(questions), 2, sheet)
        self.assertEqual(ids, [1, 2])
        text = sheet.read_text()
        self.assertIn("## #1: What was total net revenue?", text)
        self.assertIn(f"[1] {ACCESSION} p.1 part 0 · Item 7", text)
        # Pulling again reuses the logged records and the cached vectors: no new embedding calls.
        calls = len(self.embedded)
        self.assertEqual(review_loop.pull(review_loop.read_questions(questions), 2, sheet), ids)
        self.assertEqual(len(self.embedded), calls)
        with closing(rag.connect_ledger()) as ledger_db:
            stored = ledger.get_interaction(ledger_db, 1)
        self.assertEqual((stored["status"], [c["page"] for c in stored["retrieved"]]), ("search_only", [1, 2]))

        with self.assertRaisesRegex(ValueError, "no excerpt"):
            review_loop.apply_judgments({"1": {"good": [9]}}, "claude")
        saved = review_loop.apply_judgments(
            {"1": {"good": [2], "wrong": [1]},
             "2": {"wrong": [1], "answer_pages": [{"accession": ACCESSION, "page": 2}]}}, "claude")
        self.assertEqual(saved, (3, 1))
        with closing(rag.connect_ledger()) as ledger_db:
            self.assertEqual(ledger.excerpt_marks(ledger_db, 1)[(ACCESSION, 2, 0)], {"mark": "good", "reviewer": "claude"})

        model = review_loop.train_model(l2=0.1, pool=3)
        self.assertEqual((model["examples"], model["positives"], model["unreachable"]), (4, 2, 0))
        self.assertEqual(review_loop.score(self.validation, None, k=1)[0], 0)  # plain search: prose first
        self.assertEqual(review_loop.score(self.validation, model, k=1)[0], 3)  # learned: statement first
        with self.assertRaisesRegex(ValueError, "test set"):
            review_loop.score(review_loop.TEST, None)

        out = io.StringIO()
        grid = {"l2": [0.1], "pool": [3], "features": ["all"]}
        self.assertTrue(review_loop.climb(self.validation, k=1, min_gain=2, grid=grid, out=out))
        self.assertIn("Promoted", out.getvalue())
        self.assertIsNotNone(rag.load_ranker("auto"))
        # The app's search now uses the promoted model, and the next climb has to beat it.
        with closing(rag.connect()) as db:
            self.assertEqual(rag.retrieve(db, "What was total net revenue?", 1)[0]["page"], 2)
        self.assertFalse(review_loop.climb(self.validation, k=1, min_gain=2, grid=grid, out=io.StringIO()))
        history = [json.loads(line) for line in (self.data / "loop" / "history.jsonl").read_text().splitlines()]
        self.assertEqual([h["promoted"] for h in history], [True, False])

    def test_test_set_marks_are_not_training_data(self):
        test_accession = next(iter(review_loop.test_accessions()))
        with closing(rag.connect()) as db:
            rag.write_chunks(db, {**FILING, "accession": test_accession, "item": "8"}, 5, [TABLE], [[0.9, 0.1]])
        review_loop.pull(["What was total net revenue?"], 4, self.data / "sheet.md")
        with closing(rag.connect_ledger()) as ledger_db:
            retrieved = ledger.get_interaction(ledger_db, 1)["retrieved"]
        test_number = next(i for i, c in enumerate(retrieved, 1) if c["accession"] == test_accession)
        review_loop.apply_judgments({"1": {"good": [test_number]}}, "you")
        with closing(rag.connect_ledger()) as ledger_db:
            self.assertEqual(review_loop.labeled_questions(ledger_db), [])

    def test_condense_keeps_evidence(self):
        text = "Intro. " + "filler " * 400 + "Total backlog was $40 billion. " + "filler " * 400
        short = review_loop.condense(text, ["backlog"], limit=500)
        self.assertLessEqual(len(short), 520)
        self.assertTrue(short.startswith("Intro."))
        self.assertIn("Total backlog was $40 billion.", short)


if __name__ == "__main__":
    unittest.main()
