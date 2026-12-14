# EDGAR Filing RAG with NVIDIA Nemotron Parse

A small, page-oriented prototype for fetching SEC 10-K/10-Q filings, parsing
page images with NVIDIA Nemotron Parse, and asking questions against a local
vector index. This is not financial advice or a substitute for checking the
original filings.

## Setup

Requires Python 3.10+, network access to SEC EDGAR, a Nemotron Parse endpoint,
and an OpenAI-compatible embedding and chat endpoint. Install Chromium's OS
dependencies as described by [Playwright](https://playwright.dev/python/docs/browsers)
if necessary.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium
```

Set a descriptive SEC user agent with your real name/organization and contact
email, per the [SEC fair access policy](https://www.sec.gov/about/developer-resources).
The following are examples; replace the values with your own configuration:

```bash
export SEC_USER_AGENT="Example Research contact@example.com"
# Full endpoint, not just its base URL:
export NEMOTRON_PARSE_URL="http://localhost:8000/v1/parse"
# Optional for a hosted Parse endpoint:
export NVIDIA_API_KEY="your-key"
export MODEL_BASE_URL="http://localhost:8001/v1"
export MODEL_API_KEY="your-key" # omit for an unauthenticated local server
export EMBEDDING_MODEL="your-embedding-model"
export CHAT_MODEL="your-chat-model"
```

For NVIDIA embedding models that require `input_type`, also set
`EMBEDDING_INPUT_TYPE=1`; the index uses `passage` and queries use `query`.
The embedding service must return float vectors. Parse uses the
[Nemotron Parse multipart API](https://docs.nvidia.com/nim/ingestion/parse/latest/use-the-api.html),
not the older chat-completions API. For NVIDIA's hosted 3.5 Parse API, use
`https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-parse/parse`
as `NEMOTRON_PARSE_URL` and set `NVIDIA_API_KEY`.

## Usage

Run commands from the same working directory; the local cache and SQLite index
live under `data/`. Select high-value pages yourself after inspecting the filing,
for example financial statements, notes, or management discussion:

```bash
python edgar_rag.py ingest --cik 320193 --form 10-K --limit 1 --pages 1,5-7
python edgar_rag.py ask "What does the filing say about revenue?"
```

`--limit` is capped at five filings and searches only the SEC's recent
submissions. `--pages` is a comma-separated list of **one-based rendered PDF
page numbers**, applied to each filing, not the page numbers printed in the
document. The downloaded filing PDF is cached at
`data/<cik>/<accession>/filing.pdf`; inspect it to choose pages. HTML is printed
to letter-sized PDF by Chromium with scripts and external resources disabled.
Pages are rendered at 300 DPI by default (`--dpi` changes this). Requests to
the SEC are sequential and spaced at least 0.2 seconds apart; run only one
ingestion process at a time and account for other applications sharing your
SEC request budget.

PNG images and raw Parse JSON (including layout tokens and table markup) are
cached alongside the PDF. Re-ingestion reuses the cached parse and replaces the
corresponding page's chunks in SQLite. To re-render or re-parse a page, remove
its `page-N.json` first; to refresh the PDF, remove it too. Existing indexed
pages remain until re-ingested or the index is removed. If you change the
embedding model or endpoint, delete `data/index.sqlite3` and re-ingest all
desired pages; do the same if changing the model's embedding configuration.
Keep the cache and index private if the model endpoints or questions are
sensitive.

Retrieval uses cosine similarity over locally stored embedding vectors. The chat
model is instructed to answer only from retrieved chunks and cite them; the CLI
rejects missing or invalid citation labels and prints source filing URLs and
rendered page numbers. No retrieved context yields an explicit "I don't know".
Citation labels and model instructions do **not** prove that an answer is
supported: verify each claim against the source. Extraction, rendering, and
retrieval can miss context, split large tables, or misread figures and footnotes.
External images/styles are not loaded, which can affect page layout; embeddings,
parse requests, and questions are sent to the configured services. This prototype
has no automatic section detection, historical submission pagination, retries,
or production-scale indexing.

## Feedback ledger

Every `ask` is logged to `data/ledger.sqlite3` (question, retrieved chunks,
model answer, citations, and the models used) and prints an interaction number.
Review an answer with one of:

```bash
python edgar_rag.py feedback 12 --approve
python edgar_rag.py feedback 12 --reject --note "wrong fiscal year"
python edgar_rag.py feedback 12 --correct 'Revenue was $9.1 billion in fiscal 2026. [1]'
```

The latest feedback on an interaction wins. On later questions, up to three
approved or corrected answers to *similar* past questions (question-embedding
similarity of at least 0.5, same embedding model and endpoint) are added to the
prompt as reviewed examples; their old `[n]` labels are stripped, and the model
is told they are guidance only, not evidence, so citations must still come from
the current excerpts. Use `ask --examples 0` to turn this off, or `--examples N`
to change the limit. Approvals of "I don't know" answers are not reused.

The ledger is separate from `data/index.sqlite3`, so rebuilding the index keeps
your feedback. Like the rest of `data/`, it stays local and git-ignored; keep it
private if your questions are sensitive.

## Calculation check

There is one way to ask. When the question involves arithmetic (a margin,
growth, change, ratio, difference, total, percentage, or comparison), `ask`
first writes the cited answer as usual, then runs a **calculation check** on the
same retrieved excerpts and prints a calculation receipt under the answer:

```bash
python edgar_rag.py ask "What was the net margin in fiscal 2026?"
```

For the check, the chat model only *chooses the inputs*: for each figure it
returns the exact quote from an excerpt, the number, its scale (thousand,
million, billion), unit, and `[n]` citation (the same numbering as the answer).
Python then checks every input (the citation exists, the quote appears
word-for-word in the cited excerpt, the number appears in the quote, the scale
is understood, units match, inputs are distinct, no division by zero), converts
scales, and does the arithmetic itself. A receipt is **verified** only when every
check passes; otherwise it is marked **needs review** and shows which check
failed. Two notes never block verification: whether the model's own result
agrees with Python, and whether the written answer states the same number.
Supported operations: `percent_of`, `percent_change`, `ratio`, `difference`,
`sum`. If none fits, a one-line note says there was nothing to calculate.

The answer and its receipt are logged as one ledger record and reviewed
together. The check costs a second chat-model call, so it runs only for
questions that look numeric and only when the answer passed its citation check;
`--calculate` forces it for any question and `--no-calculate` skips it.
Verification proves the figures were quoted and the arithmetic is right, not
that they were the right figures to use: check the period and line item against
the page.

## Web UI

A Streamlit page wraps the same pipeline. Start it from the repository root,
with the same environment variables as the CLI, then open http://localhost:8501:

```bash
streamlit run app.py
```

- **Ask**: type a question and press **Run**. You get the cited answer and its
  sources and, for numeric questions, the calculation receipt underneath; then
  review the record with **Approve**, **Edit Correction**, or **Reject**.
  Questions asked here are logged to the feedback ledger like `ask`. The
  calculation receipt shows, top to bottom: the result; a two-column box with
  the formula and substitution in plain-text math on the left and the numbered
  audit checks on the right; an audited-inputs table (item, value used, the
  quote as written in the filing, `[n]` citation with page, and PASS/FAIL); a
  proportion bar; and the cited page image beside the review buttons. All
  retrieved excerpts are in an expander below.
- **Review history**: every logged question (from the UI or the CLI) with its
  answer status, calculation check (verified, needs review, none, or blank when
  no check ran), and latest review; filter to unreviewed ones and review them.
- **Index**: indexed filings, their rendered pages and chunk counts, and pages
  that passed or were quarantined by validation (latest result per page).

The sidebar sets how many excerpts to retrieve and how many reviewed examples
to include. Ingestion stays on the CLI because it is slow and pages are chosen
by hand. Model and user text is HTML-escaped before display.

The look (dark background, thin borders, square corners, one muted green accent
reserved for verified results and primary buttons) is set in
`.streamlit/config.toml` and the `CSS` block at the top of `app.py`.

By default everything lives in `data/` under the working directory. Set
`EDGAR_DATA_DIR` to use another folder (for example a Docker volume); the CLI
and the UI both honor it.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests use local fixtures and mocked services (the UI tests run `app.py` headlessly and are skipped if Streamlit is not installed); a live SEC/NVIDIA run requires
the configuration and credentials above.
