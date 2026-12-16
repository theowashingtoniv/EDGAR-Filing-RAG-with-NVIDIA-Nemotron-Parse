import unittest

from src import validation

ACCESSION = "0000320193-25-000079"
FACTS = {"entityName": "Apple Inc.", "facts": {"us-gaap": {
    "NetIncomeLoss": {"units": {"USD": [
        {"start": "2023-10-01", "end": "2024-09-28", "val": 93736000000, "accn": ACCESSION},   # prior year, same filing
        {"start": "2024-09-29", "end": "2025-09-27", "val": 112010000000, "accn": ACCESSION},  # this year
        {"start": "2025-06-29", "end": "2025-09-27", "val": 27466000000, "accn": ACCESSION},   # a quarter: skipped
        {"start": "2024-09-29", "end": "2025-09-27", "val": 1, "accn": "other-filing"}]}},
    "Assets": {"units": {"USD": [{"end": "2025-09-27", "val": 359241000000, "accn": ACCESSION},
                                 {"end": "2024-09-28", "val": 364980000000, "accn": ACCESSION}]}},
    "EarningsPerShareDiluted": {"units": {"USD/shares": [{"start": "2024-09-29", "end": "2025-09-27", "val": 7.46,
                                                          "accn": ACCESSION}]}},
    "Revenues": {"units": {"USD": [{"start": "2024-09-29", "end": "2025-09-27", "val": 416161000000, "accn": ACCESSION}]}},
    "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [
        {"start": "2024-09-29", "end": "2025-09-27", "val": 416161000000, "accn": ACCESSION}]}},
}}}
PAGES = ["Net income $ 112,010 $ 93,736",            # 1: this year's net income (in millions)
         "Total assets 359,241 and 1,112,010 shares",   # 2: assets; 112,010 here is inside a longer number
         "Diluted earnings per share $ 7.46",           # 3
         "Net sales 416,161",                           # 4
         "Nothing useful"]


class ValidationSetTests(unittest.TestCase):
    def test_facts_are_this_years_annual_or_year_end_values(self):
        facts = validation.filing_facts(FACTS, ACCESSION)
        self.assertEqual(facts["NetIncomeLoss"], 112010000000)
        self.assertEqual(facts["Assets"], 359241000000)
        self.assertEqual(facts["EarningsPerShareDiluted"], 7.46)

    def test_printed_forms_and_whole_number_matching(self):
        self.assertIn("112,010", validation.printed_forms(112010000000))
        self.assertEqual(validation.printed_forms(7.46), {"7.46"})
        self.assertEqual(validation.pages_with(PAGES, {"112,010"}), [1])
        self.assertEqual(validation.pages_with(PAGES, {"7.46"}), [3])

    def test_questions_one_per_meaning_with_pages(self):
        facts = validation.filing_facts(FACTS, ACCESSION)
        questions = validation.build_questions("Apple", ACCESSION, "2025", facts, PAGES)
        by_tag = {q["tag"]: q for q in questions}
        self.assertEqual(set(by_tag), {"RevenueFromContractWithCustomerExcludingAssessedTax", "NetIncomeLoss",
                                       "EarningsPerShareDiluted", "Assets"})  # Revenues is the same meaning
        self.assertEqual(by_tag["NetIncomeLoss"]["pages"], [1])
        self.assertEqual(by_tag["NetIncomeLoss"]["question"], "What was Apple's net income in fiscal 2025?")
        self.assertEqual(validation.build_questions("Apple", ACCESSION, "2025", facts, PAGES * 2, max_pages=1), [])

    def test_company_name_and_test_set_guard(self):
        self.assertEqual(validation.company_name({"entityName": "Coca-Cola Co"}), "Coca-Cola")
        self.assertEqual(validation.company_name(FACTS), "Apple")
        self.assertEqual(validation.main(["--ciks", "1137789"]), 1)


if __name__ == "__main__":
    unittest.main()
