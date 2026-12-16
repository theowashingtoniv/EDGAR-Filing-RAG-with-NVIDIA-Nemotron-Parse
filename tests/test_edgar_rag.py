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

    def test_ask_structured_combines_answer_and_receipt(self):
        plan = {"operation": "percent_of", "label": "Net margin", "inputs": [
            {"role": "part", "name": "Net income", "value": 10.5, "scale": "million", "unit": "USD",
             "quote": "net income was $10.5 million", "ref": 1},
            {"role": "whole", "name": "Revenue", "value": 42, "scale": "million", "unit": "USD",
             "quote": "Revenue was $42 million", "ref": 1}]}
        replies = {"answer": "Net margin was 25% [1].", "calc": None}
        calls = []

        def chat(path, payload):
            kind = "calc" if payload["messages"][0]["content"] == rag.CALC_SYSTEM_PROMPT else "answer"
            calls.append((kind, payload))
            content = replies["answer"] if kind == "answer" else replies["calc"] or "Sure.\n```json\n" + json.dumps(plan) + "\n```"
            return {"choices": [{"message": {"content": content}}]}

        empty = rag.ask_structured(self.db, "What was the margin?", 5)
        self.assertEqual((empty["status"], empty["calculation"]), ("no_context", None))
        with patch.object(rag, "embed", return_value=[1.0, 0.0]), patch.object(rag, "api_post", side_effect=chat):
            rag.index_page(self.db, self.metadata, 3, "Revenue was $42 million and net income was $10.5 million.")
            result = rag.ask_structured(self.db, "What was the net margin?", 5)
            self.assertEqual([kind for kind, _ in calls], ["answer", "calc"])
            calc_prompt = calls[1][1]["messages"][1]["content"]
            self.assertIn('"percent_change": growth or decline', calc_prompt)
            self.assertIn("Net margin was 25% [1].", calc_prompt)  # the receipt checks the answer that was written
            self.assertEqual((result["status"], result["answer"], result["refs"]), ("answered", "Net margin was 25% [1].", [1]))
            self.assertIn("rendered page 3", result["sources"][0])
            receipt = result["calculation"]
            self.assertTrue(receipt["verified"])
            self.assertEqual((receipt["display"], receipt["checks"][-1]["status"]), ("25%", "pass"))

            calls.clear()
            self.assertIsNone(rag.ask_structured(self.db, "What was revenue?", 5)["calculation"])  # plain lookup
            self.assertIsNotNone(rag.ask_structured(self.db, "What was revenue?", 5, calculate=True)["calculation"])
            self.assertIsNone(rag.ask_structured(self.db, "What was the margin?", 5, calculate=False)["calculation"])
            self.assertEqual([kind for kind, _ in calls], ["answer", "answer", "calc", "answer"])

            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(rag.main(["ask", "What was the net margin?"]), 0)
                self.assertEqual(rag.main(["ask", "What was the net margin?", "--no-calculate"]), 0)
            text = out.getvalue()
            self.assertLess(text.index("Net margin was 25% [1]."), text.index("CALCULATION RECEIPT [VERIFIED]"))
            self.assertEqual(text.count("CALCULATION RECEIPT"), 1)
            self.assertIn("Interaction #2 logged", text)
            with closing(rag.connect_ledger()) as ledger_db:
                first, second = ledger.get_interaction(ledger_db, 1), ledger.get_interaction(ledger_db, 2)
            self.assertEqual((first["status"], first["answer"], first["calculation"]["display"]),
                             ("answered", "Net margin was 25% [1].", "25%"))
            self.assertIsNone(second["calculation"])
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                rag.main(["ask", "x", "--calculate", "--no-calculate"])

            plan = {"operation": None, "reason": "No figures for 2024."}
            out = io.StringIO()
            with redirect_stdout(out):
                rag.main(["ask", "How did revenue change in 2024?"])
            self.assertIn("Calculation check: nothing to calculate (No figures for 2024.).", out.getvalue())

            replies["calc"] = "not json"
            broken = rag.ask_structured(self.db, "What was the net margin?", 5)
            self.assertEqual((broken["status"], broken["calculation"]["operation"]), ("answered", None))
            self.assertIn("not a usable calculation plan", broken["calculation"]["reason"])

            def calc_fails(path, payload):
                if payload["messages"][0]["content"] == rag.CALC_SYSTEM_PROMPT:
                    raise rag.requests.ConnectionError("model offline")
                return chat(path, payload)
            with patch.object(rag, "api_post", side_effect=calc_fails):
                offline = rag.ask_structured(self.db, "What was the net margin?", 5)
            self.assertEqual(offline["answer"], "Net margin was 25% [1].")  # the answer survives a failed check
            self.assertIn("could not run (model offline)", offline["calculation"]["reason"])

            calls.clear()
            replies["answer"] = "No citation here."
            uncited = rag.ask_structured(self.db, "What was the net margin?", 5)
            self.assertEqual((uncited["status"], uncited["calculation"], len(calls)), ("invalid_citations", None, 1))
        for question, expected in [("What was the gross margin?", True), ("How much did revenue grow?", True),
                                   ("Total capital returned to shareholders", True), ("Revenue vs. 2025", True),
                                   ("What % of sales was R&D?", True), ("What was revenue?", False),
                                   ("Who is the CEO?", False), ("Describe the risk factors", False)]:
            self.assertEqual(rag.wants_calculation(question), expected, question)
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

    def test_ingest_indexes_pdf_text_when_parse_changes_numbers(self):
        import pymupdf

        document = pymupdf.open()
        page = document.new_page()
        page.insert_text((72, 72), "Net income")
        page.insert_text((300, 72), "6,145,412")
        page.insert_text((72, 90), "Realized gains (246,832)")
        pdf = document.tobytes()
        document.close()
        args = SimpleNamespace(cik="320193", form="10-K", limit=1, pages="1", dpi=72)
        misread = {"content": "Net income 6,145,412 Realized gains (246,632)", "finish_reason": "stop"}
        with patch.object(rag, "filings", return_value=[self.metadata]), \
             patch.object(rag, "sec_get", return_value=SimpleNamespace(content=pdf)), \
             patch.object(rag, "parse_image", return_value=misread) as parse, \
             patch.object(rag, "embed", return_value=[1.0, 0.0]):
            rag.ingest(args)
            rag.ingest(args)
        self.assertEqual(parse.call_count, 1)  # the misread parse is kept, not paid for twice
        text, metadata = self.db.execute("SELECT text, metadata FROM chunks").fetchone()
        self.assertEqual(text, "Net income 6,145,412\nRealized gains (246,832)")
        self.assertEqual(json.loads(metadata)["source"], "pdf text")
        exceptions = (Path(self.tmp.name) / "quarantine" / "exceptions.jsonl").read_text(encoding="utf-8")
        self.assertIn("numbers not in the filing's text: 246632", exceptions)


if __name__ == "__main__":
    unittest.main()
