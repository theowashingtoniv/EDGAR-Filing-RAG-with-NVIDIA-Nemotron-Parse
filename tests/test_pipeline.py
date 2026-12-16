"""Tests for whole-filing text indexing, batched embeddings, merged keyword + vector search and page facts."""

from contextlib import closing, redirect_stdout
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import edgar_rag as rag
from src import pages

ENV = {"MODEL_BASE_URL": "http://localhost:8000/v1", "EMBEDDING_MODEL": "embedding", "CHAT_MODEL": "chat"}
FILING = {"cik": "0000320193", "form": "10-K", "date": "2025-10-31", "accession": "0000320193-25-000001",
          "url": "https://www.sec.gov/example"}


def fixture_pdf():
    """Contents page linking to Items 1 and 8; page 2 prose; page 3 a numeric table in Item 8."""
    import pymupdf

    document = pymupdf.open()
    for _ in range(4):
        document.new_page()
    contents = document[0]
    document[1].insert_text((72, 72), "Business overview: we sell storage drives worldwide.")
    for row in range(10):
        y = 72 + row * 16
        document[2].insert_text((72, y), f"Line item {row}")
        document[2].insert_text((300, y), f"{1000 + row:,}")
        document[2].insert_text((400, y), f"({2000 + row:,})")
    document[3].insert_text((72, 72), "Revenue by geography: Singapore 1,234 Thailand 5,678")
    for i, (label, target) in enumerate([("Item 1. Business", 1), ("Item 1A. Risk Factors", 1),
                                         ("Item 7. Management's Discussion", 1), ("Item 8. Financial Statements", 2),
                                         ("Item 9. Changes in Accountants", 3)]):
        y = 100 + i * 20
        contents.insert_text((72, y), label)
        contents.insert_link({"kind": pymupdf.LINK_GOTO, "from": pymupdf.Rect(72, y - 10, 300, y + 2),
                              "page": target, "to": pymupdf.Point(0, 0)})
    data = document.tobytes()
    document.close()
    return pymupdf.open(stream=data, filetype="pdf"), data


class PageFactsTests(unittest.TestCase):
    def test_section_map_and_table_pages(self):
        document, _ = fixture_pdf()
        with document:
            starts = pages.section_starts(document)
            self.assertEqual(starts, [(2, "1"), (2, "1A"), (2, "7"), (3, "8"), (4, "9")])
            self.assertIsNone(pages.item_for_page(starts, 1))
            self.assertEqual(pages.item_for_page(starts, 3), "8")
            texts = [rag.page_text(page) for page in document]
            self.assertEqual([pages.is_table_page(t, pages.item_for_page(starts, n))
                              for n, t in enumerate(texts, 1)], [False, False, True, False])
            self.assertEqual(rag.select_pages("tables", document, starts, "x"), [3])
            self.assertEqual(rag.select_pages("all", document, starts, "x"), [1, 2, 3, 4])
            with self.assertRaisesRegex(ValueError, "invalid: \\[9\\]"):
                rag.select_pages("9", document, starts, "x")

    def test_contents_line_without_the_word_item(self):
        self.assertEqual(pages.ITEM_PATTERN.match("1A. Risk Factors 9").group(1), "1A")
        self.assertEqual(pages.ITEM_PATTERN.match("Item 7. Management's Discussion").group(1), "7")
        self.assertIsNone(pages.ITEM_PATTERN.match("2025 Annual Report"))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        for patcher in (patch.object(rag, "DATA", Path(self.tmp.name)), patch.dict(os.environ, ENV)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_embed_many_batches_and_orders(self):
        calls = []

        def api(path, payload):
            calls.append(len(payload["input"]))
            return {"data": [{"index": i, "embedding": [float(len(t))]} for i, t in reversed(list(enumerate(payload["input"])))]}

        with patch.object(rag, "api_post", side_effect=api):
            self.assertEqual(rag.embed_many(["a", "bb", "ccc"], "passage", batch_size=2), [[1.0], [2.0], [3.0]])
        self.assertEqual(calls, [2, 1])
        with patch.object(rag, "api_post", return_value={"data": []}), self.assertRaisesRegex(ValueError, "wrong number"):
            rag.embed_many(["a"], "passage")

    def test_post_retries_rate_limits(self):
        limited = SimpleNamespace(status_code=429, raise_for_status=lambda: None)
        ok = SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {"ok": True})
        with patch.object(rag.requests, "post", side_effect=[limited, ok]) as post, patch.object(rag.time, "sleep"):
            self.assertEqual(rag.post("http://x").json(), {"ok": True})
        self.assertEqual(post.call_count, 2)

    def test_index_text_indexes_every_page_once_with_items(self):
        _, data = fixture_pdf()
        args = SimpleNamespace(cik="320193", form="10-K", limit=1, pages="all", force=False)
        embedded = []

        def fake_embed_many(texts, kind):
            embedded.extend(texts)
            return [[1.0, float(i)] for i, _ in enumerate(texts)]

        with patch.object(rag, "filings", return_value=[FILING]), \
             patch.object(rag, "sec_get", return_value=SimpleNamespace(content=data)), \
             patch.object(rag, "embed_many", side_effect=fake_embed_many), redirect_stdout(io.StringIO()):
            rag.index_text(args)
            rag.index_text(args)  # second run: everything already indexed, no embedding calls
        self.assertEqual(len(embedded), 4)
        with closing(rag.connect()) as db:
            rows = db.execute("SELECT page, metadata FROM chunks ORDER BY page").fetchall()
            self.assertEqual([page for page, _ in rows], [1, 2, 3, 4])
            self.assertEqual([json.loads(m).get("item") for _, m in rows], [None, "1", "8", "9"])
            self.assertEqual({json.loads(m)["source"] for _, m in rows}, {"pdf text"})
            self.assertEqual(db.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0], 4)

    def test_keyword_search_rescues_exact_terms(self):
        with closing(rag.connect()) as db:
            vectors = {"Revenue by geography: Singapore and Thailand": [0.0, 1.0],
                       "Risk factors about competition": [1.0, 0.0], "Debt and notes": [0.9, 0.1]}
            for page, text in enumerate(vectors, 1):
                rag.write_chunks(db, FILING, page, [text], [vectors[text]])
            # The question's vector points away from page 1 (similarity 0), but its words match page 1 exactly:
            # vector search alone would return pages 2 and 3; the merged ranking brings page 1 into the top 2.
            with patch.object(rag, "embed", return_value=[1.0, 0.0]):
                _, matches = rag.search(db, "Which revenue came from Singapore?", 2)
            self.assertEqual([m["page"] for m in matches], [2, 1])
            self.assertEqual(matches[1]["keyword_rank"], 1)
            self.assertNotIn("vector_rank", matches[1])
            self.assertEqual(rag.keyword_query("What is Seagate's revenue?"), '"seagate" OR "revenue"')
            # Re-indexing a page replaces its keyword rows too.
            rag.write_chunks(db, FILING, 1, ["Something else"], [[0.0, 1.0]])
            self.assertEqual(db.execute("SELECT COUNT(*) FROM chunks_fts WHERE accession = ? AND page = 1",
                                        (FILING["accession"],)).fetchone()[0], 1)

    def test_connect_backfills_keyword_index_for_older_databases(self):
        with closing(rag.connect()) as db:
            rag.write_chunks(db, FILING, 1, ["Revenue was 42."], [[1.0, 0.0]])
            db.execute("DELETE FROM chunks_fts")
            db.commit()
        with closing(rag.connect()) as db:
            self.assertEqual(db.execute("SELECT text FROM chunks_fts").fetchone()[0], "Revenue was 42.")

    def test_agent_search_uses_planned_phrases_and_items(self):
        with closing(rag.connect()) as db:
            texts = {"Research costs were high this year": ([1.0, 0.0], "1A"),
                     "Product development expense was $684 million": ([0.0, 1.0], "7"),
                     "Product development risk factors": ([0.0, 1.0], "1A")}
            for page, (text, (vector, item)) in enumerate(texts.items(), 1):
                rag.write_chunks(db, {**FILING, "item": item}, page, [text], [vector])
            vectors = {"What was R&D spending?": [1.0, 0.0], "product development expense": [0.0, 1.0]}
            plan_reply = {"choices": [{"message": {"content": json.dumps(
                {"queries": ["product development expense"], "items": ["Item 7", "99"]})}}]}
            with patch.object(rag, "api_post", return_value=plan_reply) as api, \
                 patch.object(rag, "embed_many", side_effect=lambda qs, kind: [vectors[q] for q in qs]):
                _, matches, plan = rag.agent_search(db, "What was R&D spending?", 2, "chat")
            self.assertEqual(plan, {"queries": ["What was R&D spending?", "product development expense"], "items": ["7"]})
            self.assertEqual(api.call_args.args[1]["chat_template_kwargs"], {"enable_thinking": False})
            # Page 2 is found by the planned phrase and is in the planned Item, so it ranks first.
            self.assertEqual(matches[0]["page"], 2)
            # A failing planner falls back to the plain question.
            with patch.object(rag, "api_post", side_effect=rag.requests.ConnectionError("down")), \
                 patch.object(rag, "embed", return_value=[1.0, 0.0]):
                _, matches, plan = rag.agent_search(db, "What was R&D spending?", 1, "chat")
            self.assertEqual((plan["queries"], matches[0]["page"]), (["What was R&D spending?"], 1))

    def test_filing_focus(self):
        hits = [{"accession": "A"}] * 7 + [{"accession": "B"}] * 3
        self.assertEqual(rag.filing_focus(hits), "A")
        self.assertIsNone(rag.filing_focus([{"accession": "A"}] * 5 + [{"accession": "B"}] * 5))
        self.assertIsNone(rag.filing_focus([]))

    def test_chat_can_use_its_own_provider(self):
        ok = SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: {})
        chat_env = {"CHAT_BASE_URL": "https://api.fireworks.ai/inference/v1", "CHAT_API_KEY": "fw"}
        with patch.dict(os.environ, chat_env), patch.object(rag.requests, "post", return_value=ok) as post:
            rag.api_post("/chat/completions", {})
            self.assertEqual(post.call_args.args[0], "https://api.fireworks.ai/inference/v1/chat/completions")
            self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer fw")
            rag.api_post("/embeddings", {})
            self.assertEqual(post.call_args.args[0], "http://localhost:8000/v1/embeddings")

    def test_weak_match(self):
        self.assertTrue(rag.weak_match([]))
        self.assertTrue(rag.weak_match([{"score": 0.3}, {"score": 0.43}]))
        self.assertFalse(rag.weak_match([{"score": 0.3}, {"score": 0.5}]))


if __name__ == "__main__":
    unittest.main()
