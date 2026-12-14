from contextlib import closing, redirect_stderr, redirect_stdout
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import edgar_rag as rag
from src import ledger


ENV = {"MODEL_BASE_URL": "http://localhost:8000/v1", "EMBEDDING_MODEL": "embedding", "CHAT_MODEL": "chat"}


class PrototypeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = patch.object(rag, "DATA", Path(self.tmp.name))
        self.data.start()
        self.addCleanup(self.data.stop)
        self.env = patch.dict(os.environ, ENV)
        self.env.start()
        self.addCleanup(self.env.stop)
        self.db = rag.connect()
        self.addCleanup(self.db.close)
        self.metadata = {"cik": "0000320193", "form": "10-K", "date": "2025-10-31",
                         "accession": "0000320193-25-000001", "url": "https://www.sec.gov/example"}

    def test_select_filings_and_pages(self):
        recent = {"form": ["8-K", "10-K", "10-K"], "accessionNumber": [
            "0000320193-25-000000", "0000320193-25-000001", "0000320193-24-000001"],
            "primaryDocument": ["a.htm", "b.htm", "c.htm"], "filingDate": ["x", "2025", "2024"]}
        with patch.object(rag, "sec_get", return_value=SimpleNamespace(json=lambda: {"filings": {"recent": recent}})):
            found = rag.filings("320193", "10-K", 1)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0]["url"], "https://www.sec.gov/Archives/edgar/data/320193/000032019325000001/b.htm")
        self.assertEqual(rag.parse_pages("3-4,1,3"), [1, 3, 4])
        for bad in ("0", "4-2", "1,", "-1", "1-1003"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rag.parse_pages(bad)

    def test_chunking_and_transactional_reindex(self):
        self.assertEqual(rag.chunks("<x_1><y_2><class_text>Revenue\n| Year | Total |"), ["Revenue\n| Year | Total |"])
        # Nemotron Parse emits decimal coordinates; those tags must be stripped too.
        self.assertEqual(rag.chunks("<x_0.0098><y_0.0023>Table of Contents<x_0.125><y_0.0125>"), ["Table of Contents"])
        with patch.object(rag, "embed", return_value=[1.0, 0.0]):
            rag.index_page(self.db, self.metadata, 3, "Revenue was 42.")
        with patch.object(rag, "embed", side_effect=ValueError("failed")):
            with self.assertRaises(ValueError):
                rag.index_page(self.db, self.metadata, 3, "Replacement")
        self.assertEqual(self.db.execute("SELECT text FROM chunks").fetchone()[0], "Revenue was 42.")

    def test_retrieval_citations_and_missing_context(self):
        self.assertIn("don't know", rag.answer(self.db, "Question?", 5))
        empty = rag.answer_structured(self.db, "Question?", 5)
        self.assertEqual((empty["status"], empty["matches"], empty["raw_answer"]), ("no_context", [], None))
        with patch.object(rag, "embed", return_value=[1.0, 0.0]):
            rag.index_page(self.db, self.metadata, 3, "Revenue was 42.")
            response = {"choices": [{"message": {"content": "Revenue was 42. [1]"}}]}
            with patch.object(rag, "api_post", return_value=response):
                result = rag.answer(self.db, "Revenue?", 5)
                structured = rag.answer_structured(self.db, "Revenue?", 5)
            self.assertIn("rendered page 3", result)
            self.assertIn(self.metadata["url"], result)
            self.assertEqual(result, structured["answer"] + "\n\nSources:\n" + "\n".join(structured["sources"]))
            self.assertEqual(structured["status"], "answered")
            self.assertEqual(structured["refs"], [1])
            self.assertEqual(structured["model"], "chat")
            match = structured["matches"][0]
            self.assertEqual((match["accession"], match["page"], match["part"], match["text"]),
                             (self.metadata["accession"], 3, 0, "Revenue was 42."))
            self.assertAlmostEqual(match["score"], 1.0)
            self.assertEqual(match["metadata"], self.metadata)
            response["choices"][0]["message"]["content"] = "Revenue was 42. [2]"
            with patch.object(rag, "api_post", return_value=response):
                self.assertIn("don't know", rag.answer(self.db, "Revenue?", 5))
                invalid = rag.answer_structured(self.db, "Revenue?", 5)
            self.assertEqual((invalid["status"], invalid["refs"], invalid["sources"]), ("invalid_citations", [], []))
            self.assertEqual(invalid["raw_answer"], "Revenue was 42. [2]")
        with patch.dict(os.environ, {"EMBEDDING_MODEL": "other"}):
            with self.assertRaisesRegex(ValueError, "different embedding model"):
                rag.retrieve(self.db, "Revenue?", 5)

    def test_ask_logs_and_feedback_becomes_example(self):
        prompts = []

        def chat(path, payload):
            prompts.append(payload["messages"])
            return {"choices": [{"message": {"content": "Revenue was 42. [1]"}}]}

        def run(*argv):
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = rag.main(list(argv))
            return code, out.getvalue(), err.getvalue()

        with patch.object(rag, "embed", return_value=[1.0, 0.0]):
            rag.index_page(self.db, self.metadata, 3, "Revenue was 42.")
            with patch.object(rag, "api_post", side_effect=chat):
                code, out, _ = run("ask", "Revenue?")
                self.assertEqual(code, 0)
                self.assertIn("rendered page 3", out)
                self.assertIn("Interaction #1 logged", out)
                self.assertNotIn("Reviewed", prompts[-1][1]["content"])

                self.assertEqual(run("feedback", "1", "--correct", "Revenue was 42 million. [1]")[0], 0)
                code, out, _ = run("ask", "What was revenue?")
                self.assertEqual(code, 0)
                self.assertIn("Reviewed examples used: #1 (corrected, similarity 1.00)", out)
                self.assertIn("A: Revenue was 42 million.\n", prompts[-1][1]["content"])
                self.assertIn("never cite them", prompts[-1][0]["content"])

                run("ask", "Revenue, no examples?", "--examples", "0")
                self.assertNotIn("Reviewed", prompts[-1][1]["content"])

        code, _, err = run("feedback", "99", "--approve")
        self.assertEqual(code, 1)
        self.assertIn("No interaction with id 99", err)
        with closing(rag.connect_ledger()) as ledger_db:
            rows = ledger_db.execute("SELECT id, example_ids FROM interactions ORDER BY id").fetchall()
        self.assertEqual(rows, [(1, "[]"), (2, "[1]"), (3, "[]")])
        self.assertTrue((Path(self.tmp.name) / "ledger.sqlite3").exists())

    def test_calculate_structured_and_cli(self):
        plan = {"operation": "percent_of", "label": "Net margin", "inputs": [
            {"role": "part", "name": "Net income", "value": 10.5, "scale": "million", "unit": "USD",
             "quote": "net income was $10.5 million", "ref": 1},
            {"role": "whole", "name": "Revenue", "value": 42, "scale": "million", "unit": "USD",
             "quote": "Revenue was $42 million", "ref": 1}]}
        replies = []

        def chat(path, payload):
            replies.append(payload)
            return {"choices": [{"message": {"content": "Sure.\n```json\n" + json.dumps(plan) + "\n```"}}]}

        self.assertEqual(rag.calculate_structured(self.db, "Margin?", 5)["status"], "no_context")
        with patch.object(rag, "embed", return_value=[1.0, 0.0]), patch.object(rag, "api_post", side_effect=chat):
            rag.index_page(self.db, self.metadata, 3, "Revenue was $42 million and net income was $10.5 million.")
            result = rag.calculate_structured(self.db, "Margin?", 5)
            self.assertEqual(replies[0]["messages"][0]["content"], rag.CALC_SYSTEM_PROMPT)
            self.assertIn('"percent_change": growth or decline', replies[0]["messages"][1]["content"])
            self.assertEqual((result["status"], result["answer"], result["refs"]), ("answered", "Net margin = 25% [1]", [1]))
            self.assertIn("rendered page 3", result["sources"][0])
            self.assertTrue(result["calculation"]["verified"])

            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(rag.main(["ask", "Margin?", "--calculate"]), 0)
            self.assertIn("CALCULATION RECEIPT [VERIFIED]", out.getvalue())
            self.assertIn("Interaction #1 logged", out.getvalue())
            with closing(rag.connect_ledger()) as ledger_db:
                stored = ledger.get_interaction(ledger_db, 1)
            self.assertEqual((stored["status"], stored["calculation"]["display"]), ("answered", "25%"))

            plan = {"operation": None, "reason": "No figures for 2024."}
            self.assertEqual(rag.calculate_structured(self.db, "2024?", 5)["answer"], "No calculation: No figures for 2024.")
            with patch.object(rag, "api_post", return_value={"choices": [{"message": {"content": "not json"}}]}):
                broken = rag.calculate_structured(self.db, "Margin?", 5)
            self.assertEqual(broken["status"], "unverified")
        self.assertEqual(rag.parse_json_object('x {"a": 1} y {"b": 2}'), {"a": 1})
        self.assertIsNone(rag.parse_json_object("[1, 2]"))
        self.assertIsNone(rag.parse_json_object("{broken"))

    def test_parse_request_and_cache(self):
        image = Path(self.tmp.name) / "page.png"
        image.write_bytes(b"png")
        response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"content": "table"})
        with patch.dict(os.environ, {"NEMOTRON_PARSE_URL": "http://localhost/v1/parse", "NVIDIA_API_KEY": "example"}):
            with patch.object(rag.requests, "post", return_value=response) as post:
                self.assertEqual(rag.parse_image(image), {"content": "table"})
                self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer " + "example")
            # parse_image() returns a truncated result as-is; validate_page() is what rejects it.
            truncated = {"content": "partial", "finish_reason": "length"}
            response.json = lambda: truncated
            with patch.object(rag.requests, "post", return_value=response):
                self.assertEqual(rag.parse_image(image), truncated)
            self.assertIn("truncated parse output", rag.validate_page(self.metadata, 1, truncated))

    def test_index_rejects_empty_and_dimension_mismatch(self):
        with self.assertRaisesRegex(ValueError, "No extracted text"):
            rag.index_page(self.db, self.metadata, 1, "<x_1>")
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            rag.cosine([1], [1, 2])
        self.assertEqual(rag.cosine([0], [1]), 0)

    def test_ingest_caches_render_and_parse(self):
        import pymupdf

        document = pymupdf.open()
        document.new_page().insert_text((72, 72), "Fixture filing")
        pdf = document.tobytes()
        document.close()
        args = SimpleNamespace(cik="320193", form="10-K", limit=1, pages="1", dpi=72)
        with patch.object(rag, "filings", return_value=[self.metadata]), \
             patch.object(rag, "sec_get", return_value=SimpleNamespace(content=pdf)) as download, \
             patch.object(rag, "parse_image", return_value={"content": "Revenue was 42."}) as parse, \
             patch.object(rag, "embed", return_value=[1.0, 0.0]):
            rag.ingest(args)
            rag.ingest(args)
        self.assertEqual(download.call_count, 1)
        self.assertEqual(parse.call_count, 1)
        directory = Path(self.tmp.name) / self.metadata["cik"] / self.metadata["accession"]
        self.assertTrue((directory / "page-1.png").exists())
        self.assertTrue((directory / "page-1.json").exists())
        self.assertEqual(self.db.execute("SELECT text FROM chunks").fetchone()[0], "Revenue was 42.")
        quarantine = Path(self.tmp.name) / "quarantine"
        self.assertEqual(len((quarantine / "passed.jsonl").read_text(encoding="utf-8").splitlines()), 2)

        # A truncated parse is quarantined and NOT cached, so the next run parses it again.
        truncated = {**self.metadata, "accession": "0000320193-25-000002"}
        args.pages = "1"
        with patch.object(rag, "filings", return_value=[truncated]), \
             patch.object(rag, "sec_get", return_value=SimpleNamespace(content=pdf)), \
             patch.object(rag, "parse_image", return_value={"content": "partial", "finish_reason": "length"}) as parse, \
             patch.object(rag, "embed", return_value=[1.0, 0.0]):
            rag.ingest(args)
            rag.ingest(args)
        self.assertEqual(parse.call_count, 2)
        self.assertFalse((Path(self.tmp.name) / truncated["cik"] / truncated["accession"] / "page-1.json").exists())
        self.assertIn("truncated parse output", (quarantine / "exceptions.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM chunks WHERE accession = ?",
                                         (truncated["accession"],)).fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
