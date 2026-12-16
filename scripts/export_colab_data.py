"""Export what the Colab notebook needs: every page's text for the benchmark filings, plus the questions.

Output: colab/edgar_pages.json.gz with
  pages:      [{accession, label, page, item, text}]   every page of every filing in the two question sets
  validation: benchmarks/validation.json questions (tune here)
  test:       benchmarks/questions.json questions (final score only)
  filings:    {accession: {cik, label}}
No API calls: page text comes from the cached PDFs in data/ (run `index-text` / `src.validation` first).

Run:  python scripts/export_colab_data.py
"""

import gzip
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pymupdf  # noqa: E402

import edgar_rag as rag  # noqa: E402
from src import pages as page_facts  # noqa: E402


def main():
    sets = {name: json.loads((ROOT / "benchmarks" / file).read_text(encoding="utf-8"))
            for name, file in (("validation", "validation.json"), ("test", "questions.json"))}
    filings = {**sets["validation"]["filings"], **sets["test"]["filings"]}
    pages = []
    for accession, filing in filings.items():
        pdf = rag.DATA / filing["cik"] / accession / "filing.pdf"
        with pymupdf.open(pdf) as document:
            starts = page_facts.section_starts(document)
            for number, page in enumerate(document, 1):
                pages.append({"accession": accession, "label": filing["label"], "page": number,
                              "item": page_facts.item_for_page(starts, number), "text": rag.page_text(page)})
        print(f"{filing['label']:28} {number:4} pages")
    out = ROOT / "colab" / "edgar_pages.json.gz"
    out.parent.mkdir(exist_ok=True)
    data = {"pages": pages, "filings": filings,
            "validation": sets["validation"]["questions"], "test": sets["test"]["questions"]}
    with gzip.open(out, "wt", encoding="utf-8") as f:
        json.dump(data, f)
    print(f"Wrote {len(pages)} pages, {len(data['validation'])} validation and {len(data['test'])} test questions "
          f"to {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
