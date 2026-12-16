from contextlib import closing
import importlib.util
import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import edgar_rag as rag
from src import ledger
from src.validate import record_result

HAS_STREAMLIT = importlib.util.find_spec("streamlit") is not None
APP = str(Path(__file__).resolve().parent.parent / "app.py")
ENV = {"MODEL_BASE_URL": "http://localhost:8000/v1", "EMBEDDING_MODEL": "embedding", "CHAT_MODEL": "chat"}
PAGE_TEXT = "<x_0.01>Revenue was $42 million and net income was $10.5 million.<x_0.99>"
CALCULATION = {"operation": "percent_of", "label": "Net margin", "stated_result": 25, "inputs": [
    {"role": "part", "name": "Net income", "value": 10.5, "scale": "million", "unit": "USD",
     "quote": "net income was $10.5 million", "ref": 1},
    {"role": "whole", "name": "Revenue", "value": 42, "scale": "million", "unit": "USD",
     "quote": "Revenue was $42 million", "ref": 1}]}


@unittest.skipUnless(HAS_STREAMLIT, "streamlit is not installed")
class AppTests(unittest.TestCase):
    def setUp(self):
        import pymupdf

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name)
        self.answer_text = "Revenue was $42 million <b>bold</b>. [1]"
        self.calculation = CALCULATION
        self.calls = []  # system prompt of each chat call, to count model calls per question
        for patcher in (patch.object(rag, "DATA", self.data), patch.dict(os.environ, ENV),
                        patch.object(rag, "embed", return_value=[1.0, 0.0]),
                        patch.object(rag, "api_post", side_effect=self.chat)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.metadata = {"cik": "0000320193", "form": "10-K", "date": "2025-10-31",
                         "accession": "0000320193-25-000001", "url": "https://www.sec.gov/example"}
        # Keep the layout tags in the stored chunk, like an index built before the tag pattern was fixed.
        with closing(rag.connect()) as db, patch.object(rag, "TOKEN_PATTERN", re.compile(r"(?!)")):
            rag.index_page(db, self.metadata, 3, PAGE_TEXT)
        page_dir = self.data / self.metadata["cik"] / self.metadata["accession"]
        page_dir.mkdir(parents=True)
        document = pymupdf.open()
        document.new_page().get_pixmap(dpi=10).save(str(page_dir / "page-3.png"))
        document.close()
        record_result(self.metadata, 3, [], quarantine_dir=self.data / "quarantine")
        record_result(self.metadata, 4, ["empty content"], quarantine_dir=self.data / "quarantine")

    def chat(self, path, payload):
        self.calls.append("calc" if payload["messages"][0]["content"] == rag.CALC_SYSTEM_PROMPT else "answer")
        if payload["messages"][0]["content"] == rag.CALC_SYSTEM_PROMPT:
            content = "Here you go:\n```json\n" + json.dumps(self.calculation) + "\n```"
        else:
            content = self.answer_text
        return {"choices": [{"message": {"content": content}}]}

    def app(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(APP, default_timeout=30)
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    def run_question(self, at, question):
        at.text_area(key="question").input(question)
        next(button for button in at.tabs[0].button if button.label == "Run").click()
        at.run()
        self.assertFalse(at.exception, at.exception)

    @staticmethod
    def html(container):
        return "".join(element.value for element in container.get("html"))

    def feedback(self, interaction_id=1):
        with closing(rag.connect_ledger()) as ledger_db:
            return [(f["verdict"], f["corrected_answer"], f["note"])
                    for f in ledger.get_interaction(ledger_db, interaction_id)["feedback"]]

    def test_answer_with_receipt_and_review_actions(self):
        self.answer_text = "Net margin was 25% [1]."
        at = self.app()
        self.assertNotIn("Mode", [radio.label for radio in at.radio])  # one flow: nothing to choose
        self.run_question(at, "What was the net margin?")
        self.assertEqual(self.calls, ["answer", "calc"])
        page = self.html(at.tabs[0])
        # The written answer and its receipt are one record, answer first.
        self.assertLess(page.index("Net margin was 25% [1]."), page.index("Calculation receipt"))
        for expected in ("Answer record", '<span class="chip ">Cited</span>', '<span class="chip ok">Verified</span>',
                         '<span class="v ok">25%</span>', "Formula &amp; substitution</span>",
                         "Audit steps &amp; verification &middot; 16 checks &middot; 16 pass &middot; 0 fail",
                         '<div class="grid2">', "Net margin\n  = Net income / Revenue \u00d7 100",
                         "\u2502 ----- \u2502 \u00d7 100", "  = 25%</code>",
                         "&ldquo;net income was $10.5 million&rdquo;", "10.5 million USD", "[1] p.3",
                         'class="bar-fill" style="width:25.00%"', "Net income = 25% of Revenue",
                         "The scale cancels out in a division.", "Net income [1] p.3 \u00b7 source checks",
                         "citation PASS \u00b7 quote PASS \u00b7 value PASS \u00b7 scale PASS",
                         '<td class="chk pass">PASS</td>', "Written answer states this result",
                         "answer says 25; Python got 25"):
            self.assertIn(expected, page)
        self.assertEqual(len(at.tabs[0].get("image")), 1)

        at.text_input(key="note-ask-1").input("checked against the filing")
        at.button(key="approve-ask-1").click()
        at.run()
        self.assertIn("Saved 'approved' for record #1.", at.success[0].value)
        self.assertEqual(self.feedback(), [("approved", None, "checked against the filing")])

        at.button(key="edit-ask-1").click()
        at.run()
        self.assertEqual(at.text_area(key="corrected-ask-1").value, "Net margin was 25% [1].")
        at.text_area(key="corrected-ask-1").input("Net margin was 25.0% [1].")
        next(button for button in at.tabs[0].button if button.label == "Save correction").click()
        at.run()
        self.assertFalse(at.exception, at.exception)
        self.assertEqual(self.feedback()[-1], ("corrected", "Net margin was 25.0% [1].", "checked against the filing"))

        at.button(key="reject-ask-1").click()
        at.run()
        self.assertEqual(self.feedback()[-1][0], "rejected")
        history = at.tabs[1].dataframe[0].value
        self.assertEqual((list(history["Answer"]), list(history["Calculation"]), list(history["Review"])),
                         (["answered"], ["verified"], ["rejected"]))

    def test_receipt_needs_review_and_plain_question_skips_check(self):
        self.calculation = {**CALCULATION, "inputs": [dict(CALCULATION["inputs"][0], quote="net income was $11 million"),
                                                      CALCULATION["inputs"][1]]}
        at = self.app()
        self.run_question(at, "What was the net margin?")
        page = self.html(at.tabs[0])
        self.assertIn('<span class="chip ">Cited</span>', page)  # the answer itself still passed its citation check
        self.assertIn('<span class="chip bad">Needs review</span>', page)
        self.assertIn('<li class="fail"><span class="mk">FAIL</span>', page)
        self.assertIn('<td class="chk fail">FAIL</td>', page)  # the failing input is flagged in the inputs table
        self.assertIn("quote FAIL", page)
        self.assertIn('<span class="v">25%</span>', page)  # computed, but not shown in the accent color
        with closing(rag.connect_ledger()) as ledger_db:
            stored = ledger.get_interaction(ledger_db, 1)
        self.assertEqual((stored["status"], stored["calculation"]["verified"]), ("answered", False))

        self.calls.clear()
        self.run_question(at, "Revenue?")  # a plain lookup: one model call, no receipt
        self.assertEqual(self.calls, ["answer"])
        page = self.html(at.tabs[0])
        self.assertIn("Answer record", page)
        self.assertNotIn("Calculation", page)
        self.assertIn("&lt;b&gt;bold&lt;/b&gt;", page)  # model text is escaped, never rendered as HTML
        self.assertNotIn("<b>bold</b>", page)
        self.assertIn("rendered page 3: https://www.sec.gov/example", page)

    def test_nothing_to_calculate_is_a_quiet_note(self):
        self.calculation = {"operation": None, "reason": "No figures for 2024."}
        at = self.app()
        self.run_question(at, "How did revenue change in 2024?")
        page = self.html(at.tabs[0])
        self.assertIn("Calculation check: nothing to calculate &middot; No figures for 2024.", page)
        self.assertNotIn("Calculation receipt", page)
        self.assertNotIn("Needs review", page)
        self.assertEqual(list(at.tabs[1].dataframe[0].value["Calculation"]), ["none"])

    def test_mark_excerpts_and_answer_page(self):
        at = self.app()
        self.run_question(at, "Revenue?")
        excerpt = ("0000320193-25-000001", 3, 0)
        control = at.segmented_control(key="mark-ask-1-1")
        self.assertIsNone(control.value)
        control.set_value("Good").run()
        self.assertFalse(at.exception, at.exception)
        with closing(rag.connect_ledger()) as ledger_db:
            self.assertEqual(ledger.excerpt_marks(ledger_db, 1), {excerpt: {"mark": "good", "reviewer": "you"}})
        # The same record open in the history tab shows the saved mark.
        self.assertEqual(at.segmented_control(key="mark-history-1-1").value, "Good")
        self.assertEqual(list(at.tabs[1].dataframe[0].value["Excerpts marked"]), [1])
        at.segmented_control(key="mark-ask-1-1").set_value(None).run()  # deselecting clears the mark
        with closing(rag.connect_ledger()) as ledger_db:
            self.assertEqual(ledger.excerpt_marks(ledger_db, 1), {})

        form_button = next(b for b in at.tabs[0].button if b.label == "Save answer page")
        form_button.click().run()
        self.assertIn("Enter the page number first.", at.warning[-1].value)
        self.assertEqual(at.selectbox(key="ap-filing-ask-1").value, excerpt[0])
        at.number_input(key="ap-page-ask-1").set_value(78)
        at.text_input(key="ap-note-ask-1").input("Note 15")
        next(b for b in at.tabs[0].button if b.label == "Save answer page").click().run()
        self.assertFalse(at.exception, at.exception)
        self.assertIn("Saved answer page 78 for record #1.", at.success[0].value)
        with closing(rag.connect_ledger()) as ledger_db:
            pages = ledger.get_interaction(ledger_db, 1)["answer_pages"]
        self.assertEqual([(p["accession"], p["page"], p["note"]) for p in pages], [(excerpt[0], 78, "Note 15")])
        self.assertIn("rendered page 78 &middot; Note 15", self.html(at.tabs[0]))

    def test_index_tab_and_missing_configuration(self):
        at = self.app()
        index = at.tabs[2]
        self.assertEqual(index.dataframe[0].value["Rendered pages"][0], "3")
        metrics = {metric.label: metric.value for metric in index.metric}
        self.assertEqual(metrics, {"Pages passing validation": "1", "Pages quarantined": "1"})
        self.assertEqual(index.dataframe[1].value["Problems"][0], "empty content")
        with patch.dict(os.environ, {"CHAT_MODEL": ""}):
            self.run_question(at, "Revenue?")
        self.assertIn("Set CHAT_MODEL", at.tabs[0].error[0].value)


if __name__ == "__main__":
    unittest.main()
