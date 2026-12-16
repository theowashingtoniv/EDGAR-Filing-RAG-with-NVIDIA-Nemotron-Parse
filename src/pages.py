"""Free page-level facts from a filing PDF: which 10-K/10-Q Item a page belongs to and whether it is a table page.

Nothing here calls an API. The section map comes from the contents page's links (the filing's own
table of contents), which point at the first page of each Item.
"""

import re

# "Item 7. Management's..." or, in contents tables without the word, "7. Management's..." / "1A. Risk Factors".
ITEM_PATTERN = re.compile(r"^(?:part\s+[iv]+\W*)?(?:item\s+)?(\d{1,2}[a-c]?)\.?\s+[a-z]", re.IGNORECASE)
# A "number cell": a figure with 3+ digits (optionally $ or negative in parentheses) or a decimal like 12.5%.
NUMBER_CELL = re.compile(r"\(?\$?\d{1,3}(?:,\d{3})+(?:\.\d+)?\)?|\(?\$?\d{3,}(?:\.\d+)?\)?|\b\d+\.\d+%?")
TABLE_ROWS = 8          # a page with at least this many numeric rows counts as a table page
TABLE_ITEMS = {"7", "7A", "8"}   # MD&A, market risk, financial statements (10-K); 10-Q uses Part I Items 1-3


def section_starts(document, contents_pages=8, min_links=5):
    """[(first_page, item)] from the contents page links, sorted by page. Pages are 1-based. [] if none found."""
    import pymupdf

    starts = {}
    for index in range(min(contents_pages, document.page_count)):
        page = document[index]
        links = [link for link in page.get_links()
                 if link.get("kind") in (pymupdf.LINK_GOTO, pymupdf.LINK_NAMED) and link.get("page", -1) >= 0]
        if len(links) < min_links:
            continue
        for link in links:
            area = link["from"]
            line = pymupdf.Rect(0, area.y0 - 1, page.rect.width, area.y1 + 1)
            match = ITEM_PATTERN.match(" ".join(page.get_textbox(line).split()))
            if match:
                item = match.group(1).upper()
                starts[item] = min(starts.get(item, link["page"] + 1), link["page"] + 1)
    return sorted((first, item) for item, first in starts.items())


def item_for_page(starts, page):
    """The Item a 1-based page falls in, or None before the first Item (cover, contents).

    When several Items start on the same page (short ones like Items 2-4), the page gets the first of them.
    """
    current, current_first = None, None
    for first, item in starts:
        if first > page:
            break
        if first != current_first:
            current, current_first = item, first
    return current


def numeric_rows(text):
    """How many lines carry at least two number cells (table rows, not prose that mentions a figure)."""
    return sum(len(NUMBER_CELL.findall(line)) >= 2 for line in text.splitlines())


def is_table_page(text, item=None, items=TABLE_ITEMS, min_rows=TABLE_ROWS):
    """A page worth sending to Nemotron Parse: many numeric rows, inside the financial Items when known."""
    if item is not None and items and item not in items:
        return False
    return numeric_rows(text) >= min_rows
