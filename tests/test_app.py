from contextlib import closing
import importlib.util
import os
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
ANSWER = "Revenue was $42 million and costs were $10 million. [1]"


@unittest.skipUnless(HAS_STREAMLIT, "streamlit is not installed")
class AppTests(unittest.TestCase):
    def setUp(self):
        import pymupdf

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name)
        for patcher in (patch.object(rag, "DATA", self.data), patch.dict(os.environ, ENV),
                        patch.object(rag, "embed", return_value=[1.0, 0.0])):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.chat = patch.object(rag, "api_post", return_value={"choices": [{"message": {"content": ANSWER}}]})
        self.chat.start()
        self.addCleanup(self.chat.stop)
        self.metadata = {"cik": "0000320193", "form": "10-K", "date": "2025-10-31",
                         "accession": "0000320193-25-000001", "url": "https://www.sec.gov/example"}
        with closing(rag.connect()) as db:
            rag.index_page(db, self.metadata, 3, "Revenue was 42 million.")
        page_dir = self.data / self.metadata["cik"] / self.metadata["accession"]
        page_dir.mkdir(parents=True)
        document = pymupdf.open()
        document.new_page().get_pixmap(dpi=10).save(str(page_dir / "page-3.png"))
        document.close()
        record_result(self.metadata, 3, [], quarantine_dir=self.data / "quarantine")
        record_result(self.metadata, 4, ["empty content"], quarantine_dir=self.data / "quarantine")

    def app(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(APP, default_timeout=30)
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    @staticmethod
    def click(container, label):
        next(button for button in container.button if button.label == label).click()

    def test_ask_review_and_history(self):
        at = self.app()
        ask, history, _ = at.tabs
        ask.text_area[0].input("Revenue?")
        self.click(ask, "Ask")
        at.run()
        self.assertFalse(at.exception, at.exception)
        markdown = " ".join(element.value for element in at.tabs[0].markdown)
        self.assertIn(r"Revenue was \$42 million and costs were \$10 million. [1]", markdown)
        self.assertIn("rendered page 3: https://www.sec.gov/example", markdown)
        self.assertEqual(len(at.tabs[0].get("image")), 1)

        at.radio(key="verdict-ask-1").set_value("Correct")
        at.text_area(key="corrected-ask-1").input("Revenue was 42 million dollars. [1]")
        at.text_input(key="note-ask-1").input("units")
        self.click(at.tabs[0], "Save review")
        at.run()
        self.assertFalse(at.exception, at.exception)
        self.assertIn("Saved 'corrected' for interaction #1.", at.success[0].value)
        with closing(rag.connect_ledger()) as ledger_db:
            feedback = ledger.get_interaction(ledger_db, 1)["feedback"]
        self.assertEqual([(f["verdict"], f["corrected_answer"], f["note"]) for f in feedback],
                         [("corrected", "Revenue was 42 million dollars. [1]", "units")])

        # The history tab lists the interaction with its latest review.
        history_table = at.tabs[1].dataframe[0].value
        self.assertEqual(list(history_table["Review"]), ["corrected"])
        at.checkbox(key="history-unreviewed").check()
        at.run()
        self.assertIn("Nothing to show yet", at.tabs[1].info[0].value)

    def test_index_tab_and_missing_configuration(self):
        at = self.app()
        index = at.tabs[2]
        self.assertEqual(index.dataframe[0].value["Rendered pages"][0], "3")
        metrics = {metric.label: metric.value for metric in index.metric}
        self.assertEqual(metrics, {"Pages passing validation": "1", "Pages quarantined": "1"})
        self.assertEqual(index.dataframe[1].value["Problems"][0], "empty content")

        with patch.dict(os.environ, {"CHAT_MODEL": ""}):
            at.tabs[0].text_area[0].input("Revenue?")
            self.click(at.tabs[0], "Ask")
            at.run()
        self.assertFalse(at.exception, at.exception)
        self.assertIn("Set CHAT_MODEL", at.tabs[0].error[0].value)


if __name__ == "__main__":
    unittest.main()
