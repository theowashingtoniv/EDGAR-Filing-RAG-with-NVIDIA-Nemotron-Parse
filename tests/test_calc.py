import unittest

from src import calc

TEXT = ("<x_0.01><y_0.12>During fiscal year 2026 we generated revenue of approximately $12.2 billion "
        "and net income of $3.2 billion.<x_0.99><y_0.16>\n| Revenue (in millions) | 11,000 | 12,200 |\n"
        "Costs were $0 million in the test year.")
MATCHES = [{"accession": "0000000001-26-000001", "page": 38, "part": 0, "score": 0.9, "text": TEXT,
            "metadata": {"cik": "0000000001", "form": "10-K", "date": "2026-08-04", "accession": "0000000001-26-000001",
                         "url": "https://www.sec.gov/example"}}]


def item(role, name, value, quote, scale="billion", unit="USD", ref=1):
    return {"role": role, "name": name, "value": value, "scale": scale, "unit": unit, "quote": quote, "ref": ref}


NET_INCOME = item("part", "Net income", 3.2, "net income of $3.2 billion")
REVENUE = item("whole", "Revenue", 12.2, "revenue of approximately $12.2 billion")


def failed(receipt):
    return [check["label"] for check in receipt["checks"] if check["status"] == "fail"]


class CalcTests(unittest.TestCase):
    def test_percent_of_verified_with_ascii_inputs_and_bar(self):
        receipt = calc.build_receipt({"operation": "percent_of", "label": "Net margin", "stated_result": 26.2,
                                      "inputs": [REVENUE, NET_INCOME]}, MATCHES)  # roles, not order, decide
        self.assertTrue(receipt["verified"], failed(receipt))
        self.assertEqual((receipt["display"], receipt["rounded"]), ("26.23%", 26.23))
        lines = receipt["ascii"].splitlines()
        self.assertEqual(lines, [
            "Net margin",
            "  = Net income / Revenue \u00d7 100",
            "",
            "  \u250c       \u2510",
            "  \u2502  3.2  \u2502",
            "  \u2502 ----- \u2502 \u00d7 100",
            "  \u2502 12.2  \u2502",
            "  \u2514       \u2518",
            "",
            "  = 0.262295 \u00d7 100",
            "  = 26.2295%",
            "  = 26.23%"])
        self.assertEqual([(e["name"], e["used_display"], e["citation"]) for e in receipt["inputs"]],
                         [("Net income", "3.2 billion USD", "[1] p.38"), ("Revenue", "12.2 billion USD", "[1] p.38")])
        self.assertAlmostEqual(receipt["bar"]["fraction"], 3.2 / 12.2)
        self.assertEqual(receipt["bar"]["caption"], "Net income = 26.23% of Revenue")
        self.assertIn("[PASS] Net income [1] p.38: quote found word-for-word in the excerpt", calc.format_text(receipt))

    def test_percent_change_converts_scales(self):
        receipt = calc.build_receipt({"operation": "percent_change", "label": "Revenue growth", "inputs": [
            item("new", "Revenue FY2026", 12.2, "revenue of approximately $12.2 billion"),
            item("old", "Revenue FY2025", "11,000", "| 11,000 |", scale="millions")]}, MATCHES)
        self.assertTrue(receipt["verified"], failed(receipt))
        self.assertEqual(receipt["display"], "+10.91%")
        self.assertEqual(receipt["inputs"][0]["used_display"], "12,200 million USD")
        self.assertIn("Scales converted to one common scale", [c["label"] for c in receipt["checks"]])
        self.assertIn("12,200 - 11,000", receipt["ascii"])
        self.assertIn("  = 1,200 / 11,000 \u00d7 100", receipt["ascii"].splitlines())
        self.assertEqual(receipt["ascii"].splitlines()[-1], "  = +10.91%")
        # A long definition is stacked so it fits half of the two-column receipt.
        self.assertEqual(receipt["ascii"].splitlines()[1:3],
                         ["  = (Revenue FY2026 - Revenue FY2025)", "    / Revenue FY2025 \u00d7 100"])
        self.assertIn("  \u2502 ---------------- \u2502 \u00d7 100", receipt["ascii"].splitlines())
        self.assertIn("10.91% increase", receipt["bar"]["caption"])
        note = [c for c in receipt["checks"] if c["status"] == "note"]
        self.assertEqual(note[0]["detail"], "not provided; nothing to compare")

    def test_ratio_difference_and_sum(self):
        ratio = calc.build_receipt({"operation": "ratio", "label": "Revenue to net income", "inputs": [
            item("numerator", "Revenue", 12.2, "$12.2 billion"), item("denominator", "Net income", 3.2, "$3.2 billion")]}, MATCHES)
        self.assertEqual(ratio["display"], "3.81\u00d7")
        self.assertEqual(ratio["ascii"].splitlines()[-1], "  = 3.81\u00d7")
        self.assertNotIn("\u00d7 100", ratio["ascii"])
        difference = calc.build_receipt({"operation": "difference", "label": "Revenue less net income", "inputs": [
            item("minuend", "Revenue", 12.2, "$12.2 billion"), item("subtrahend", "Net income", 3.2, "$3.2 billion")]}, MATCHES)
        self.assertEqual(difference["display"], "9 billion USD")
        total = calc.build_receipt({"operation": "sum", "label": "Total", "inputs": [
            item("item", "Revenue", 12.2, "$12.2 billion"), item("item", "Net income", 3.2, "$3.2 billion")]}, MATCHES)
        self.assertEqual(total["display"], "15.4 billion USD")
        # Flat operations: no brackets, no blank spacer lines, evaluation steps indented past the definition.
        self.assertEqual(total["ascii"].splitlines(), ["Total", "  = Revenue + Net income",
                                                       "     = 12.2 + 3.2", "     = 15.4 billion USD"])
        self.assertEqual(difference["ascii"].splitlines()[2:], ["     = 12.2 - 3.2", "     = 9 billion USD"])
        self.assertFalse(any(ch in total["ascii"] + difference["ascii"] for ch in "\u250c\u2502"))
        for receipt in (ratio, difference, total):
            self.assertTrue(receipt["verified"], failed(receipt))

    def test_failed_checks_block_verification(self):
        cases = {
            "quote found word-for-word": item("part", "Net income", 3.2, "net income of $3.3 billion"),
            "value appears in the quote": item("part", "Net income", 3.3, "net income of $3.2 billion"),
            "citation points to a retrieved excerpt": item("part", "Net income", 3.2, "net income of $3.2 billion", ref=4),
            "All inputs use the same unit": item("part", "Net income", 3.2, "net income of $3.2 billion", unit="%"),
            "scale is understood": item("part", "Net income", 3.2, "net income of $3.2 billion", scale="lakh"),
        }
        for expected, part in cases.items():
            with self.subTest(expected=expected):
                receipt = calc.build_receipt({"operation": "percent_of", "label": "Net margin",
                                              "inputs": [part, REVENUE]}, MATCHES)
                self.assertFalse(receipt["verified"])
                self.assertTrue(any(expected in label for label in failed(receipt)), failed(receipt))
        same = calc.build_receipt({"operation": "ratio", "inputs": [
            item("numerator", "A", 3.2, "$3.2 billion"), item("denominator", "B", 3.2, "$3.2 billion")]}, MATCHES)
        self.assertIn("Inputs are different figures", failed(same))
        zero = calc.build_receipt({"operation": "percent_of", "inputs": [
            NET_INCOME, item("whole", "Costs", 0, "Costs were $0 million", scale="million")]}, MATCHES)
        self.assertEqual((zero["verified"], zero["result"], zero["reason"]), (False, None, "Division by zero."))
        self.assertIn("Inputs match the operation",
                      failed(calc.build_receipt({"operation": "percent_of", "inputs": [NET_INCOME]}, MATCHES)))
        self.assertIn("Operation is supported", failed(calc.build_receipt({"operation": "cagr", "inputs": []}, MATCHES)))
        self.assertIn("Model returned a calculation plan", failed(calc.build_receipt(None, MATCHES)))

    def test_no_calculation_and_model_disagreement(self):
        none = calc.build_receipt({"operation": None, "reason": "No figures for 2024."}, MATCHES)
        self.assertEqual((none["verified"], none["checks"], none["reason"]), (False, [], "No figures for 2024."))
        self.assertIn("No calculation: No figures for 2024.", calc.format_text(none))
        off = calc.build_receipt({"operation": "percent_of", "stated_result": 30, "inputs": [NET_INCOME, REVENUE]}, MATCHES)
        self.assertTrue(off["verified"])  # Python's arithmetic wins; the disagreement is only noted.
        self.assertEqual([c["status"] for c in off["checks"] if "agrees" in c["label"]], ["note"])

    def test_number_helpers(self):
        self.assertEqual(calc.parse_number("(1,234)"), -1234)
        self.assertEqual(calc.parse_number("$12.5"), 12.5)
        for bad in ("abc", True, None, float("nan"), [1]):
            self.assertIsNone(calc.parse_number(bad))
        self.assertEqual(calc.fmt(12195.0), "12,195")
        self.assertEqual(calc.fmt(0.2622950819, 6), "0.262295")
        self.assertEqual(calc.normalize_text("Net<x_0.5> Income of  $3.2"), "net income of $3.2")


if __name__ == "__main__":
    unittest.main()
