import datetime
import json
from pathlib import Path
import re

# Parser layout tags like <x_1>, <x_0.0098>, <y_2>, <class_text>. Same pattern as TOKEN_PATTERN in edgar_rag.py.
TAG_PATTERN = re.compile(r"<(?:x|y)_\d+(?:\.\d+)?>|<class_[^>]+>")
# LaTeX bits Parse writes inside tables that would otherwise glue onto numbers.
LATEX_NOISE = re.compile(r"\\linebreak\{\}|\\\$|\\%")
NUMBER_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?")
# Only numbers with at least this many digits are compared: footnote markers, note numbers and
# small percentages differ harmlessly between Parse and the PDF text; financial figures do not.
SIGNIFICANT_DIGITS = 4
NUMBER_CHECK = "number check"
SHOWN_NUMBERS = 6

REQUIRED_FIELDS = ["cik", "form", "date", "accession"]

# Used only when no folder is passed in. edgar_rag.ingest() passes DATA / "quarantine",
# so the logs follow edgar_rag.DATA (and tests that patch it write to a temp folder).
DEFAULT_QUARANTINE_DIR = Path("data") / "quarantine"
EXCEPTIONS_FILENAME = "exceptions.jsonl"
PASSED_FILENAME = "passed.jsonl"


def significant_numbers(text):
    """The set of numbers with SIGNIFICANT_DIGITS or more digits, commas removed ('246,832' -> '246832')."""
    text = LATEX_NOISE.sub(" ", TAG_PATTERN.sub(" ", str(text)))
    found = set()
    for match in NUMBER_PATTERN.findall(text):
        number = match.replace(",", "")
        if sum(ch.isdigit() for ch in number) >= SIGNIFICANT_DIGITS:
            found.add(number)
    return found


def _shown(numbers):
    numbers = sorted(numbers, key=lambda n: (len(n), n))
    extra = len(numbers) - SHOWN_NUMBERS
    return ", ".join(numbers[:SHOWN_NUMBERS]) + (f" (+{extra} more)" if extra > 0 else "")


def number_problems(content, reference_text):
    """Compare Parse's numbers with the PDF's own text for the same page (the filed digits).

    Returns problems, each starting with NUMBER_CHECK. No reference text (e.g. a scanned page) = no check.
    """
    if not reference_text or not str(reference_text).strip():
        return []
    parsed, filed = significant_numbers(content), significant_numbers(reference_text)
    problems = []
    if parsed - filed:
        problems.append(f"{NUMBER_CHECK}: numbers not in the filing's text: {_shown(parsed - filed)}")
    if filed - parsed:
        problems.append(f"{NUMBER_CHECK}: filing numbers missing from parse: {_shown(filed - parsed)}")
    return problems


def only_number_problems(problems):
    """True when a page failed only the number check (its PDF text can be indexed instead)."""
    return bool(problems) and all(problem.startswith(NUMBER_CHECK) for problem in problems)


def validate_page(filing, page_number, result, reference_text=None):
    """Check one parsed page. Return a list of problems; an empty list means the page passed.

    reference_text is the PDF's own text for the page; when given, Parse's numbers are checked against it.
    """
    problems = []

    # 1. Content must be real text, not empty and not just layout tags.
    content = result.get("content") or ""
    text = TAG_PATTERN.sub("", content).strip()
    if not text:
        problems.append("empty content")

    # 2. The filing labels must all be present (no ticker in this repo; cik identifies the company).
    for field in REQUIRED_FIELDS:
        if not filing.get(field):
            problems.append(f"missing {field}")

    # 3. Page number must be a positive whole number.
    if not isinstance(page_number, int) or page_number < 1:
        problems.append("missing or invalid page number")

    # 4. No truncated output: Parse sets finish_reason to "length" when it ran out of room mid-page.
    if result.get("finish_reason") == "length":
        problems.append("truncated parse output")

    # 5. Every significant number must match the PDF's own text: Parse can change or drop digits.
    if text:
        problems.extend(number_problems(content, reference_text))

    return problems


def _append(path, record):
    """Add one JSON line to a file. Append-only: never overwrite history."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def latest_results(quarantine_dir=None):
    """Latest logged outcome per (accession, page), read from both log files, newest first."""
    folder = Path(quarantine_dir) if quarantine_dir is not None else DEFAULT_QUARANTINE_DIR
    latest = {}
    for name in (PASSED_FILENAME, EXCEPTIONS_FILENAME):
        path = folder / name
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            key = (record.get("accession"), record.get("page"))
            if key not in latest or record.get("ts", "") >= latest[key].get("ts", ""):
                latest[key] = record
    return sorted(latest.values(), key=lambda record: record.get("ts", ""), reverse=True)


def record_result(filing, page_number, problems, quarantine_dir=None):
    """Log one page's outcome to <quarantine_dir>/exceptions.jsonl or passed.jsonl."""
    folder = Path(quarantine_dir) if quarantine_dir is not None else DEFAULT_QUARANTINE_DIR
    record = {
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "cik": filing.get("cik"),
        "accession": filing.get("accession"),
        "form": filing.get("form"),
        "page": page_number,
        "status": "quarantined" if problems else "passed",
        "problems": problems,
    }
    _append(folder / (EXCEPTIONS_FILENAME if problems else PASSED_FILENAME), record)
    return record
