"""Build a validation question set from other companies' filings, with answers checked against SEC XBRL data.

The 35 hand-written questions in benchmarks/questions.json (Seagate, KKR) are the TEST set: only for final scores.
Anything tuned (prompts, weights, thresholds, a trained reranker) is tuned on this validation set instead.

How each question is made, with no model involved:
  1. SEC's XBRL "company facts" give each reported figure's exact value for the filing (e.g. NetIncomeLoss).
  2. The figure is looked up in the filing PDF's own text, as it would be printed (e.g. 93,736 in millions).
  3. Every page where it is printed becomes an expected answer page. Figures printed on no page, or on too many
     pages to be a useful target, are dropped.

Run:  python -m src.validation [--ciks 320193,18230,...] [--out benchmarks/validation.json]
Uses SEC requests only (submissions, company facts, the filing); renders each filing to PDF once (cached).
"""

import argparse
import datetime
import json
from pathlib import Path
import re
import sys

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "benchmarks" / "validation.json"
# Large companies from different industries; none of them is in the test set (Seagate 1137789, KKR 1404912).
DEFAULT_CIKS = ["320193", "18230", "21344", "78003", "104169", "19617"]  # Apple, Caterpillar, Coca-Cola, Pfizer, Walmart, JPMorgan
TEST_CIKS = {"1137789", "1404912"}
MAX_PAGES = 6   # a figure printed on more pages than this is too common to be a useful target
# Tags that mean the same thing as an earlier tag: a company gets at most one question per meaning.
SAME_AS = {"Revenues": "RevenueFromContractWithCustomerExcludingAssessedTax",
           "PaymentsOfDividendsCommonStock": "PaymentsOfDividends"}

# us-gaap tag -> (topic, question template). {company} and {year} are filled in. Several tags can share a topic
# (companies use different tags for the same idea); only the first one found for a company is used.
CONCEPTS = [
    ("RevenueFromContractWithCustomerExcludingAssessedTax", "revenue", "What were {company}'s total net sales or revenue in fiscal {year}?"),
    ("Revenues", "revenue", "What were {company}'s total revenues in fiscal {year}?"),
    ("NetIncomeLoss", "earnings", "What was {company}'s net income in fiscal {year}?"),
    ("EarningsPerShareDiluted", "earnings", "What were {company}'s diluted earnings per share in fiscal {year}?"),
    ("OperatingIncomeLoss", "earnings", "What was {company}'s operating income in fiscal {year}?"),
    ("Assets", "balance sheet", "What were {company}'s total assets at the end of fiscal {year}?"),
    ("CashAndCashEquivalentsAtCarryingValue", "balance sheet", "How much cash and cash equivalents did {company} hold at the end of fiscal {year}?"),
    ("InventoryNet", "balance sheet", "What was {company}'s inventory at the end of fiscal {year}?"),
    ("StockholdersEquity", "balance sheet", "What was {company}'s total shareholders' equity at the end of fiscal {year}?"),
    ("NetCashProvidedByUsedInOperatingActivities", "cash flow", "How much cash did {company} generate from operating activities in fiscal {year}?"),
    ("PaymentsOfDividends", "capital return", "How much did {company} pay in dividends in fiscal {year}?"),
    ("PaymentsOfDividendsCommonStock", "capital return", "How much did {company} pay in common stock dividends in fiscal {year}?"),
    ("PaymentsForRepurchaseOfCommonStock", "capital return", "How much did {company} spend repurchasing its own shares in fiscal {year}?"),
    ("ResearchAndDevelopmentExpense", "expenses", "How much did {company} spend on research and development in fiscal {year}?"),
    ("IncomeTaxExpenseBenefit", "tax", "What was {company}'s provision for income taxes in fiscal {year}?"),
    ("LongTermDebtNoncurrent", "debt", "How much long-term debt did {company} report at the end of fiscal {year}?"),
]


def _days(start, end):
    return (datetime.date.fromisoformat(end) - datetime.date.fromisoformat(start)).days


def filing_facts(company_facts, accession):
    """{tag: value} for the filing's own fiscal year: annual (~1 year) figures, or balance-sheet figures at year end."""
    us_gaap = company_facts.get("facts", {}).get("us-gaap", {})
    found = {}
    for tag, _, _ in CONCEPTS:
        units = us_gaap.get(tag, {}).get("units", {})
        entries = [e for unit in ("USD", "USD/shares") for e in units.get(unit, []) if e.get("accn") == accession]
        if not entries:
            continue
        year_end = max(e["end"] for e in entries)
        current = [e for e in entries if e["end"] == year_end and ("start" not in e or 350 <= _days(e["start"], e["end"]) <= 380)]
        if current:
            found[tag] = current[0]["val"]
    return found


def printed_forms(value):
    """How a figure can appear in a filing's tables: in units, thousands or millions, with commas; EPS as 6.08."""
    if isinstance(value, float) and not value.is_integer():
        return {f"{abs(value):.2f}"}
    value = abs(int(value))
    return {f"{round(value / divisor):,}" for divisor in (1, 1_000, 1_000_000) if round(value / divisor) >= 100}


def pages_with(page_texts, forms):
    """1-based pages whose text contains any printed form as a whole number (not part of a longer number)."""
    patterns = [re.compile(r"(?<![\d,.])" + re.escape(form) + r"(?![\d]|,\d|\.\d)") for form in forms]
    return [n for n, text in enumerate(page_texts, 1) if any(p.search(text) for p in patterns)]


def build_questions(company, accession, year, facts, page_texts, max_pages=MAX_PAGES):
    """One question per figure that is printed on 1..max_pages pages of the filing."""
    questions, meanings = [], set()
    for tag, topic, template in CONCEPTS:
        meaning = SAME_AS.get(tag, tag)
        if tag not in facts or meaning in meanings:
            continue
        pages = pages_with(page_texts, printed_forms(facts[tag]))
        if not pages or len(pages) > max_pages:
            continue
        meanings.add(meaning)
        questions.append({"id": f"{company.split()[0].lower().strip(',.')}-{tag}", "accession": accession, "topic": topic,
                          "pages": pages, "question": template.format(company=company, year=year),
                          "tag": tag, "value": facts[tag]})
    return questions


def company_name(company_facts):
    name = company_facts.get("entityName", "").strip()
    short = re.sub(r"\b(inc|corp|corporation|co|company)\b\.?", "", name, flags=re.IGNORECASE).strip(" ,.&") or name
    return short.title() if short.isupper() else short


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ciks", default=",".join(DEFAULT_CIKS), help="Comma-separated company CIKs")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)

    import pymupdf
    import requests

    import edgar_rag as rag

    ciks = [c.strip().lstrip("0") for c in args.ciks.split(",") if c.strip()]
    overlap = TEST_CIKS & set(ciks)
    if overlap:
        print(f"Error: {', '.join(overlap)} belong to the test set; pick other companies", file=sys.stderr)
        return 1
    data = {"about": "VALIDATION set: tune here, never on benchmarks/questions.json (the test set). Questions and "
                     "answer pages are generated from SEC XBRL facts by src/validation.py; 'value' is the reported figure.",
            "filings": {}, "questions": []}
    try:
        for cik in ciks:
            filing = rag.filings(cik, "10-K", 1)[0]
            facts_json = rag.sec_get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json").json()
            company = company_name(facts_json)
            pdf = rag.filing_pdf(filing)
            with pymupdf.open(pdf) as document:
                texts = [rag.page_text(page) for page in document]
            facts = filing_facts(facts_json, filing["accession"])
            year = filing["date"][:4]
            fiscal_years = {e.get("fy") for t in facts_json.get("facts", {}).get("us-gaap", {}).values()
                            for u in t.get("units", {}).values() for e in u if e.get("accn") == filing["accession"]}
            year = str(max((fy for fy in fiscal_years if fy), default=year))
            questions = build_questions(company, filing["accession"], year, facts, texts)
            data["filings"][filing["accession"]] = {"cik": filing["cik"], "label": f"{company} 10-K FY{year}"}
            data["questions"].extend(questions)
            print(f"{company:24} FY{year} {len(texts):4} pages  {len(facts):2} XBRL figures  {len(questions):2} questions",
                  flush=True)
    except (ValueError, KeyError, IndexError, OSError, requests.RequestException) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    Path(args.out).write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {len(data['questions'])} questions for {len(data['filings'])} filings to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
