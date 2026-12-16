from contextlib import closing, redirect_stdout
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import edgar_rag as rag
from src import benchmark

ENV = {"MODEL_BASE_URL": "http://localhost:8000/v1", "EMBEDDING_MODEL": "embedding", "CHAT_MODEL": "chat"}
CIK, ACCESSION = "0000320193", "0000320193-25-000001"
PAGES = ["Cover page of the annual report",
         "Risk factors: competition and customers",
         "Revenues by geography: Americas 50%, Asia Pacific 40%, EMEA 10%",
         "Debt: senior notes due 2030"]


def benchmark_file(directory, questions):
    path = Path(directory) / "questions.json"
    path.write_text(json.dumps({"filings": {ACCESSION: {"cik": CIK, "label": "Test 10-K"}},
                                "questions": questions}), encoding="utf-8")
    return path


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        import pymupdf

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name)
        folder = self.data / CIK / ACCESSION
        folder.mkdir(parents=True)
        document = pymupdf.open()
        for text in PAGES:
            document.new_page().insert_text((72, 72), text)
        document.save(folder / "filing.pdf")
        document.close()
        self.questions = [
            {"id": "geo", "accession": ACCESSION, "question": "What is revenue by geography?", "pages": [3]},
            {"id": "debt", "accession": ACCESSION, "question": "When do the senior notes mature?", "pages": [4]},
        ]
        self.filings = {ACCESSION: {"cik": CIK}}

    def test_load_questions_rejects_bad_files(self):
        path = benchmark_file(self.tmp.name, self.questions)
        filings, questions = benchmark.load_questions(path)
        self.assertEqual((list(filings), len(questions)), ([ACCESSION], 2))
        bad_cases = {
            "missing pages": [{"id": "x", "accession": ACCESSION, "question": "Q?"}],
            "duplicate id": [self.questions[0], dict(self.questions[0])],
            "unknown filing": [{**self.questions[0], "accession": "0000000000-00-000000"}],
            "page zero": [{**self.questions[0], "pages": [0]}],
        }
        for name, questions in bad_cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                benchmark.load_questions(benchmark_file(self.tmp.name, questions))

    def test_tokens_trim_plurals_and_stopwords(self):
        self.assertEqual(benchmark.tokens("How many operating segments are there?"),
                         ["many", "operating", "segment", "there"])
        self.assertEqual(benchmark.tokens("business"), ["business"])

    def test_keyword_ranking_and_index_coverage(self):
        db = rag.sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE chunks (accession TEXT, page INTEGER)")
        db.execute("INSERT INTO chunks VALUES (?, 4)", (ACCESSION,))
        results = benchmark.run(self.questions, self.filings, self.data, k=1, db=db)
        by_id = {r["id"]: r for r in results}
        self.assertEqual(by_id["geo"]["keyword_rank"], 1)
        self.assertEqual(by_id["debt"]["keyword_rank"], 1)
        self.assertEqual((by_id["geo"]["indexed"], by_id["debt"]["indexed"]), (False, True))
        self.assertEqual(benchmark.summary(results, 1), {"questions": 2, "k": 1, "indexed": 1, "keyword_found": 2})
        self.assertEqual(benchmark.pages_to_ingest(results), {ACCESSION: [3]})
        self.assertNotIn("vector_rank", by_id["geo"])

    def test_missing_pdf_is_reported_not_fatal(self):
        results = benchmark.run(self.questions, {ACCESSION: {"cik": "0000000001"}}, self.data, k=5)
        self.assertIsNone(results[0]["keyword_rank"])
        self.assertIn("no cached PDF", results[0]["keyword_note"])

    def test_vector_rank_uses_real_search_and_matches_accession(self):
        with patch.object(rag, "DATA", self.data), patch.dict(os.environ, ENV), closing(rag.connect()) as db:
            metadata = {"cik": CIK, "form": "10-K", "date": "2025", "accession": ACCESSION, "url": "u"}
            other = {**metadata, "accession": "0000000000-25-000009"}
            vectors = {"Revenues by geography": [1.0, 0.0], "Debt notes": [0.0, 1.0]}
            with patch.object(rag, "embed", side_effect=lambda text, kind: vectors.get(text, [0.9, 0.1])):
                rag.index_page(db, other, 3, "Revenues by geography")  # same page number, wrong filing
                rag.index_page(db, metadata, 3, "Revenues by geography")
                rag.index_page(db, metadata, 4, "Debt notes")
                results = benchmark.run(self.questions[:1], self.filings, self.data, k=5, db=db, embed=True)
        self.assertEqual(results[0]["vector_rank"], 2)  # rank 1 is the other filing's page 3
        self.assertEqual(benchmark.summary(results, 5)["vector_found"], 1)

    def test_cli_prints_report_and_writes_json(self):
        path = benchmark_file(self.tmp.name, self.questions)
        out_json = Path(self.tmp.name) / "results.json"
        output = io.StringIO()
        with patch.object(rag, "DATA", self.data), redirect_stdout(output):
            code = benchmark.main(["--questions", str(path), "--k", "1", "--json", str(out_json)])
        self.assertEqual(code, 0)
        self.assertIn("Keyword search, all pages, top 1: 2/2", output.getvalue())
        self.assertIn("Expected page indexed:         0/2", output.getvalue())
        self.assertEqual(json.loads(out_json.read_text())["summary"]["keyword_found"], 2)

    def test_repo_benchmark_file_is_valid(self):
        filings, questions = benchmark.load_questions()
        self.assertGreaterEqual(len(questions), 30)
        self.assertTrue(all(q["accession"] in filings for q in questions))


if __name__ == "__main__":
    unittest.main()
