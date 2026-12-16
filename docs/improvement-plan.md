# Improvement plan: from 6/35 to most of 35

> **In one line:** the answers are missing because the pages are missing. Index every page from the PDF's free text, check Parse's numbers, then add keyword search.

## Results (2026-12-14)

| Stage | App finds an answer page (top 5) | Cost |
|---|---|---|
| Start: 14 hand-picked pages | **6 / 35** | — |
| Steps 2–6: free text for all 333 pages + keyword/vector search | **28 / 35** | 37 s, batched embedding calls |
| Step 7: Parse on 139 table pages, each number-checked | **28 / 35** (no change) | 2.5 min, 4 Parse calls at a time |

| Step 7 detail | Seagate | KKR |
|---|---|---|
| Table pages sent to Parse | 24 | 115 |
| Passed the number check (Parse version kept) | 24 | 33 |
| Failed (PDF's own text kept instead) | 0 | 82 |

**Takeaway:** the free PDF text did the work. Parse adds nothing to finding answers, and on KKR's dense tables 7 in 10 pages had changed or dropped digits. Keep Parse optional (`ingest --pages tables`), not the default.

**LLM query planner (step 8): NO VALID SCORE.** Every planner number reported on 2026-12-14 (27/35 and 53/66 for nemotron-3.5-lightning; 47/66 for nemotron-3.5-bolt and gemma-3-12b) is invalid. NVIDIA's free API rate-limited the planner (HTTP 429), and failed calls silently fell back to plain search: 26 of 66 validation and 13 of 35 test questions in the lightning runs, and all 66 for bolt and gemma. Planner failures are now counted and printed by the benchmark. Model comparisons move to `colab/edgar_reranker.ipynb` (open models on a Colab GPU, no rate limits).

The 7 remaining misses retrieve the right filing but the wrong page (for example "R&D" when the filing says "product development"). The next step is an agent loop: when a match is weak, re-search with better words or jump to the right Item via the section map.

Rerun anytime:

```bash
source .venv/bin/activate
set -a; source .env; set +a
python edgar_rag.py index-text --cik 1137789          # free text, every page (skips pages already indexed)
python edgar_rag.py ingest --cik 1137789 --pages tables   # optional: Parse table pages, number-checked
python -m src.benchmark --embed                       # 35 embedding calls
```

## Target pipeline

```mermaid
flowchart TD
    A[SEC filing PDF] --> B[Section map<br/>from contents-page links]
    B --> C[Free text, every page<br/>exact digits, no Parse cost]
    B --> D[Nemotron Parse<br/>table pages in Items 7 and 8]
    D --> E{Number check<br/>Parse vs free text}
    C -. reference .-> E
    E -- match --> F[(Chunk store<br/>item, page, source, company, period)]
    E -- mismatch --> Q[Quarantine]
    C --> F
    F --> G[Keyword search, SQLite FTS5]
    F --> H[Vector search, embeddings]
    G --> R[Merge rankings, RRF]
    H --> R
    R --> S[Answer + citations + calculation receipt]

    classDef free fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef paid fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    classDef check fill:#FAEEDA,stroke:#854F0B,color:#633806
    class B,C,G,R free
    class D,H paid
    class E check
```

Green = free, purple = paid API, amber = Python check.

## The steps, in order

| # | Step | Cost | Expected benchmark effect | Done when |
|---|---|---|---|---|
| ✅ 1 | Benchmark (`benchmarks/questions.json`, `src/benchmark.py`) | free | baseline: 6/35 | done |
| ✅ 2 | **Number check**: keep a Parse page only if its numbers match the free text (built; dry run flags KKR p126 and p169, the other 12 pass) | free | fixes KKR net income (p169) | KKR p126 and p169 re-ingested from their free text (a few embedding calls) |
| ✅ 3 | **Low-score warning** in the app: best match below about 0.44 means "this is probably not indexed" | free | none (shows users when an answer page is missing) | UI shows the warning on the Seagate revenue question |
| ✅ 4 | **Section map** from contents-page links; `--sections 7,8` instead of page numbers | free | none yet (makes step 5 targeted) | Items found for both filings |
| ✅ 5 | **Free text for every page**, embeddings sent in batches | about 1,170 embedding calls (245 Seagate + 923 KKR), your OK | expected around 25–30 of 35 found | benchmark re-run |
| ✅ 6 | **Keyword + vector search** merged (SQLite FTS5 + RRF) | free | catches exact terms vectors miss ("Note 15", "K-Series") | benchmark found count rises again |
| ✅ 7 | **Parse table pages only** (about 25 Seagate, 110 KKR), each through the number check | Parse calls, your OK | cleaner table rows for the calculation receipts | calculation receipts verify on table questions |
| ❌ 8 | **LLM query planner** (`ask --agent`) | 1 chat call per question | no valid score (rate-limited, silent fallbacks) | re-test only when failures are 0 |
| next | **Colab notebook** `colab/edgar_reranker.ipynb`: BM25 vs dense vs hybrid vs reranker on validation; fine-tune the reranker on ~40 other companies (XBRL questions); one test run | free T4 GPU | measured, not claimed | step 7 table + one test row |
| next | **Validation set** from other companies' filings (XBRL-based questions), so tuning stops touching the 35 test questions | free + embedding calls | honest tuning | agent and settings tuned there, then one clean test run |
| later | Vectors as binary instead of JSON, filter by company, 10-Q sections, `sync` for new filings | free | speed and scale | — |

```mermaid
flowchart LR
    S1[1 Benchmark ✅] --> S2[2 Number check] --> S3[3 Low-score warning] --> S4[4 Section map]
    S4 --> S5[5 Free text, every page] --> S6[6 Keyword + vector] --> S7[7 Parse table pages]
    classDef done fill:#C0DD97,stroke:#3B6D11,color:#173404
    classDef free fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef paid fill:#EEEDFE,stroke:#534AB7,color:#3C3489
    class S1,S2,S3,S4,S5,S6,S7 done
```

## Why step 2 comes first: Parse changed real numbers

KKR 10-K, page 169 (cash flow statement). These wrong values are in the index today:

| Line | Filed (free text) | Nemotron Parse |
|---|---|---|
| Realized gains, 2024 | (246,**8**32) | (246,**6**32) ❌ |
| Realized gains, 2023 | 776,47**3** | 776,47**9** ❌ |
| Unrealized gains, 2025 | (4,598,58**9**) | (4,598,58**8**) ❌ |
| Investing cash, 2023 | (3,8**8**2,936) | (3,8**6**2,936) ❌ |
| Net income, 2025–2023 | 6,145,412 · 4,906,037 · 5,357,086 | dropped ❌ |

The PDF's free text came from the company's own filing, so it's the reference. The other 13 parsed pages matched apart from footnote markers.

## Where the answer pages are (Seagate, 96 pages)

```
Item:    1──────  1A───────────────────  1B-6───  7────────  7A  8─────────────────────────────────
Pages:   4-9      10-30                  31-36    37-44     45  47-81
Indexed: ·        ·                      ·        38 41 42 43    51 62               (+ cover p1)
Needed:  8        14                     32 33    39 40 44      49 50 59 65 67 75 78
```

Revenue by channel and geography sits on **39** (percent) and **78** (dollars, Note 15). Neither is indexed, which is why that question only got total revenue.

## Words used here

- **Free text (text layer)**: the text stored inside the PDF, readable at no cost and exactly as the company filed it.
- **Embedding call**: one request to NVIDIA that turns text into numbers for meaning-based search; it uses your API key.
- **Keyword search (BM25, FTS5)**: ranking pages by shared rare words. FTS5 is the search engine built into SQLite.
- **RRF**: merging two ranked lists so anything high on either list ends up near the top.
- **Top 5 / "found"**: an answer page is among the 5 best results for the question.
