import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import edgar_rag as rag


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
        with patch.object(rag, "embed", return_value=[1.0, 0.0]):
            rag.index_page(self.db, self.metadata, 3, "Revenue was 42.")
        with patch.object(rag, "embed", side_effect=ValueError("failed")):
            with self.assertRaises(ValueError):
                rag.index_page(self.db, self.metadata, 3, "Replacement")
        self.assertEqual(self.db.execute("SELECT text FROM chunks").fetchone()[0], "Revenue was 42.")

    def test_retrieval_citations_and_missing_context(self):
        self.assertIn("don't know", rag.answer(self.db, "Question?", 5))
        with patch.object(rag, "embed", return_value=[1.0, 0.0]):
            rag.index_page(self.db, self.metadata, 3, "Revenue was 42.")
            response = {"choices": [{"message": {"content": "Revenue was 42. [1]"}}]}
            with patch.object(rag, "api_post", return_value=response):
                result = rag.answer(self.db, "Revenue?", 5)
            self.assertIn("rendered page 3", result)
            self.assertIn(self.metadata["url"], result)
            response["choices"][0]["message"]["content"] = "Revenue was 42. [2]"
            with patch.object(rag, "api_post", return_value=response):
                self.assertIn("don't know", rag.answer(self.db, "Revenue?", 5))
        with patch.dict(os.environ, {"EMBEDDING_MODEL": "other"}):
            with self.assertRaisesRegex(ValueError, "different embedding model"):
                rag.retrieve(self.db, "Revenue?", 5)

    def test_parse_request_and_cache(self):
        image = Path(self.tmp.name) / "page.png"
        image.write_bytes(b"png")
        response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"content": "table"})
        with patch.dict(os.environ, {"NEMOTRON_PARSE_URL": "http://localhost/v1/parse", "NVIDIA_API_KEY": "example"}):
            with patch.object(rag.requests, "post", return_value=response) as post:
                self.assertEqual(rag.parse_image(image), {"content": "table"})
                self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer " + "example")
            response.json = lambda: {"content": "partial", "finish_reason": "length"}
            with patch.object(rag.requests, "post", return_value=response), self.assertRaisesRegex(ValueError, "truncated"):
                rag.parse_image(image)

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


if __name__ == "__main__":
    unittest.main()
