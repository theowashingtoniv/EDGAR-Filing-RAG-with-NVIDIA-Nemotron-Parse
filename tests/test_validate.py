import unittest

from src import validate

FILING = {"cik": "0001404912", "form": "10-K", "date": "2026-02-27", "accession": "0001404912-26-000007"}
# Rows as the PDF stores them (KKR 10-K, cash flow statement) and as Nemotron Parse read them.
FILED = """Net Income (Loss) $ 6,145,412 $ 4,906,037 $ 5,357,086
Net Realized (Gains) Losses on Investments (1,198,520) (246,832) 776,473
Note 2 and footnote (1)"""
PARSED = """<x_0.1><y_0.2>\\begin{tabular}{lll} Net Realized (Gains) Losses on Investments & (1,198,520) & (246,632) & 776,479
\\end{tabular} Note 2 and footnote (1)(2)"""


class NumberCheckTests(unittest.TestCase):
    def test_significant_numbers_ignore_small_markers_and_layout(self):
        self.assertEqual(validate.significant_numbers("<x_0.0098> Note 15 (1) 12.5% $ 1,234.5 \\$2,000"),
                         {"1234.5", "2000"})

    def test_changed_and_dropped_digits_are_reported(self):
        problems = validate.number_problems(PARSED, FILED)
        self.assertEqual(problems, [
            "number check: numbers not in the filing's text: 246632, 776479",
            "number check: filing numbers missing from parse: 246832, 776473, 4906037, 5357086, 6145412",
        ])
        self.assertTrue(validate.only_number_problems(problems))

    def test_matching_page_passes_and_no_reference_skips(self):
        self.assertEqual(validate.number_problems("Net income $ 6,145,412 (note 3)", "Net income 6,145,412"), [])
        self.assertEqual(validate.number_problems(PARSED, ""), [])
        self.assertEqual(validate.validate_page(FILING, 169, {"content": PARSED}), [])

    def test_validate_page_adds_number_problems(self):
        problems = validate.validate_page(FILING, 169, {"content": PARSED, "finish_reason": "stop"}, reference_text=FILED)
        self.assertEqual(len(problems), 2)
        truncated = validate.validate_page(FILING, 169, {"content": PARSED, "finish_reason": "length"},
                                           reference_text=FILED)
        self.assertFalse(validate.only_number_problems(truncated))
        self.assertFalse(validate.only_number_problems([]))

    def test_long_lists_are_shortened(self):
        filed = " ".join(str(1000 + i) for i in range(10))
        self.assertIn("(+4 more)", validate.number_problems("nothing here", filed)[0])


if __name__ == "__main__":
    unittest.main()
