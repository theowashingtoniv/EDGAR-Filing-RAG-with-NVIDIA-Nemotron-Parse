"""Streamlit UI in a "Dark Terminal Audit" style: ask or calculate, audit the receipt, review into the ledger.

Run from the repository root, with the same environment variables as the CLI:

    streamlit run app.py

Theme colors live in .streamlit/config.toml; the receipt layout is the CSS below. Ingestion stays on the
CLI (python edgar_rag.py ingest ...): it is slow and pages are chosen by hand.
"""

from contextlib import closing
import html
import json
import sqlite3

import requests
import streamlit as st

import edgar_rag as rag
from src import ledger
from src.validate import latest_results

ERRORS = (ValueError, KeyError, requests.RequestException, OSError, sqlite3.Error)
CSS = """
<style>
:root {
  --panel: #1c1f23; --panel-2: #202429; --line: #30353b; --line-2: #262a2f;
  --text: #d6d9dd; --muted: #8b929a; --strong: #eef0f2; --sage: #5e7b62; --sage-text: #9db79f;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
}
.audit-head { font-family: var(--mono); border-bottom: 1px solid var(--line); padding-bottom: .7rem; }
.audit-head .t { font-size: 1.05rem; letter-spacing: .16em; text-transform: uppercase; color: var(--strong); }
.audit-head .s { font-size: .76rem; color: var(--muted); margin-top: .3rem; }
.rc { background: var(--panel); border: 1px solid var(--line); border-radius: 2px; font-family: var(--mono);
      color: var(--text); font-size: .82rem; }
.rc-bar { display: flex; justify-content: space-between; align-items: center; gap: 1rem; flex-wrap: wrap;
          padding: .55rem .85rem; border-bottom: 1px solid var(--line); background: var(--panel-2); }
.rc-bar.sub { border-top: 1px solid var(--line); background: #1a1d20; }
.quiet { padding: .55rem .85rem; color: var(--muted); font-size: .74rem; border-top: 1px solid var(--line-2); }
.rc-title { letter-spacing: .16em; text-transform: uppercase; color: var(--strong); font-size: .76rem; }
.rc-meta { color: var(--muted); font-size: .7rem; margin-left: .8rem; }
.chip { border: 1px solid #4a5057; padding: .12rem .55rem; font-size: .68rem; letter-spacing: .14em;
        text-transform: uppercase; white-space: nowrap; color: var(--text); }
.chip.ok { border-color: var(--sage); color: var(--sage-text); }
.chip.bad { border-color: #7a8088; color: var(--strong); font-weight: 700; }
.chip.muted { color: var(--muted); border-color: var(--line); }
.k { display: block; color: var(--muted); font-size: .66rem; letter-spacing: .14em; text-transform: uppercase;
     margin-bottom: .3rem; }
.rc-q, .sec { padding: .7rem .85rem; border-bottom: 1px solid var(--line-2); }
.rc-q { color: var(--strong); }
.sec:last-child { border-bottom: 0; }
.rc-result { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; flex-wrap: wrap;
             padding: .75rem .85rem; border-bottom: 1px solid var(--line-2); }
.rc-result .v { font-size: 1.55rem; color: var(--strong); letter-spacing: .02em; }
.rc-result .v.ok { color: var(--sage-text); }
.rc-result .why { color: var(--muted); font-size: .76rem; max-width: 42rem; }
.grid2 { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); border-bottom: 1px solid var(--line-2); }
.grid2 > section { padding: .75rem .85rem; min-width: 0; }
.grid2 > section + section { border-left: 1px solid var(--line-2); }
@media (max-width: 760px) {
  .grid2 { grid-template-columns: minmax(0, 1fr); }
  .grid2 > section + section { border-left: 0; border-top: 1px solid var(--line-2); }
}
/* The formula box hugs its math (no empty band above or below); the math is centered across the box,
   while its lines stay left-aligned with each other so fraction lines and "=" steps line up. */
/* line-height 1.05 keeps steps tight and lets the box-drawing brackets join into one tall bracket.
   white-space: pre never wraps a line; overflow-x scrolls a long line on narrow screens instead of clipping it. */
pre.ascii { margin: 0; padding: .9rem 1rem; background: #191b1e; border: 1px solid var(--line-2);
            font-family: var(--mono); font-size: .95rem; line-height: 1.05; color: var(--strong);
            white-space: pre; overflow-x: auto; max-width: 100%; }
pre.ascii > code { display: block; width: fit-content; margin: 0 auto; font: inherit; color: inherit;
                   background: none; padding: 0; }
.units { color: var(--muted); font-size: .72rem; margin-top: .45rem; text-align: center; }
ol.steps { list-style: none; margin: 0; padding: 0; counter-reset: step; }
ol.steps li { display: grid; grid-template-columns: 1.6rem 3rem minmax(0, 1fr); gap: .4rem; padding: .32rem 0;
              margin: 0; font-size: .78rem; line-height: 1.45; border-bottom: 1px dashed var(--line-2);
              counter-increment: step; }
ol.steps li:last-child { border-bottom: 0; }
ol.steps li::before { content: counter(step, decimal-leading-zero); color: #5d636b; font-size: .7rem; padding-top: .1rem; }
.mk { font-size: .66rem; letter-spacing: .1em; padding-top: .12rem; }
li.pass .mk { color: var(--sage-text); }
li.fail .mk { color: var(--strong); font-weight: 700; }
li.fail .lb { color: var(--strong); text-decoration: underline dotted #7a8088; }
li.note .mk { color: var(--muted); }
.lb { color: var(--text); }
.dt { display: block; color: var(--muted); font-size: .72rem; word-break: break-word; margin-top: .1rem; }
table.inp { width: 100%; border-collapse: collapse; font-size: .78rem; }
table.inp th { text-align: left; color: var(--muted); font-weight: 400; font-size: .64rem; letter-spacing: .14em;
               text-transform: uppercase; border-bottom: 1px solid var(--line); padding: .35rem .5rem; }
table.inp td { border-bottom: 1px solid var(--line-2); padding: .45rem .5rem; vertical-align: top; font-size: .78rem; }
td.chk { font-size: .66rem; letter-spacing: .1em; white-space: nowrap; }
td.chk.pass { color: var(--sage-text); }
td.chk.fail { color: var(--strong); font-weight: 700; }
table.inp tr:last-child td { border-bottom: 0; }
table.inp .role { display: block; color: var(--muted); font-size: .66rem; letter-spacing: .1em; text-transform: uppercase; }
td.num { white-space: nowrap; color: var(--strong); text-align: right; }
td.q { color: var(--text); }
td.cite { white-space: nowrap; color: var(--sage-text); }
td.cite small { display: block; color: var(--muted); font-size: .66rem; }
.bar-track { height: .6rem; background: #2a2e33; border: 1px solid var(--line); margin: .35rem 0 .25rem; }
.bar-fill { height: 100%; background: var(--sage); }
.bar-scale { display: flex; justify-content: space-between; color: #5d636b; font-size: .64rem; }
.bar-cap { color: var(--text); font-size: .76rem; }
.ans { white-space: pre-wrap; line-height: 1.6; color: var(--strong); }
ul.src { list-style: none; margin: 0; padding: 0; }
ul.src li { padding: .18rem 0; margin: 0; font-size: .78rem; color: var(--text); word-break: break-word; }
.rv { font-family: var(--mono); font-size: .76rem; color: var(--muted); line-height: 1.5; }
.rv b { color: var(--strong); font-weight: 400; letter-spacing: .08em; text-transform: uppercase; }
.rv .okv { color: var(--sage-text); }
.quotes { font-family: var(--mono); font-size: .74rem; color: var(--muted); margin-top: .4rem; }
.quotes div { padding: .15rem 0; }
.quotes span { color: var(--sage-text); }
</style>
"""


def esc(value):
    return html.escape("" if value is None else str(value), quote=True)


def when(ts):
    return (ts or "")[:16].replace("T", " ")


def flash(message):
    st.session_state["flash"] = message


def show_flash():
    message = st.session_state.pop("flash", None)
    if message:
        st.success(message)


# ----------------------------------------------------------------------------- status chips

def answer_chip(interaction):
    # A written answer only passed a citation-format check, so it is never shown as "verified".
    label, tone = {"answered": ("Cited", ""), "invalid_citations": ("Citation check failed", "bad"),
                   "no_context": ("No context", "muted"),
                   # statuses of records from the former separate Calculate mode
                   "unverified": ("Not verified", "bad"), "not_calculable": ("No calculation", "muted"),
                   "search_only": ("Search only", "muted")}.get(
        interaction["status"], (interaction["status"], ""))
    return f'<span class="chip {tone}">{esc(label)}</span>'


def check_chip(receipt):
    return ('<span class="chip ok">Verified</span>' if receipt["verified"]
            else '<span class="chip bad">Needs review</span>')


def header_bar(title, interaction):
    meta = f"#{interaction['id']} &middot; {esc(when(interaction['ts']))} UTC &middot; {esc(interaction['chat_model'] or 'no model call')}"
    return (f'<div class="rc-bar"><div><span class="rc-title">{esc(title)}</span>'
            f'<span class="rc-meta">{meta}</span></div>{answer_chip(interaction)}</div>'
            f'<div class="rc-q"><span class="k">Question</span>{esc(interaction["question"])}</div>')


# ----------------------------------------------------------------------------- receipt

# Short names for the four per-input checks in src/calc.py, used to fold them into one audit row.
INPUT_CHECKS = {"citation points to a retrieved excerpt": "citation", "quote found word-for-word in the excerpt": "quote",
                "value appears in the quote": "value", "scale is understood": "scale"}


def _input_tag(entry):
    return f"{entry['name']} {entry['citation']}"


def audit_steps(receipt):
    """Receipt checks as display rows, with each input's source checks folded into one row."""
    tags = {_input_tag(entry) for entry in receipt["inputs"]}
    steps, grouped = [], {}
    for item in receipt["checks"]:
        tag, _, what = item["label"].partition(": ")
        if tag in tags and what in INPUT_CHECKS:
            if tag not in grouped:
                grouped[tag] = {"status": "pass", "label": f"{tag} · source checks", "parts": [], "details": []}
                steps.append(grouped[tag])
            step = grouped[tag]
            step["parts"].append(f"{INPUT_CHECKS[what]} {item['status'].upper()}")
            if item["status"] == "fail":
                step["status"] = "fail"
                step["details"].append(f"{INPUT_CHECKS[what]}: {item['detail']}" if item["detail"] else "")
        else:
            steps.append({"status": item["status"], "label": item["label"], "details": [item["detail"]]})
    for step in grouped.values():
        step["details"].insert(0, " · ".join(step.pop("parts")))
    return steps


def input_statuses(receipt):
    """'pass' or 'fail' per input, from that input's source checks."""
    failed = {item["label"].partition(": ")[0] for item in receipt["checks"] if item["status"] == "fail"}
    return ["fail" if _input_tag(entry) in failed else "pass" for entry in receipt["inputs"]]


def receipt_html(receipt):
    """The calculation check: sub-header, result, formula and audit columns, audited inputs, proportion bar."""
    verified = receipt["verified"]
    parts = ['<div class="rc-bar sub"><div><span class="rc-title">Calculation receipt</span>'
             '<span class="rc-meta">validates the answer &middot; figures picked by the model, math done in Python</span>'
             f'</div>{check_chip(receipt)}</div>']

    label = receipt["label"] or "Result"
    value = receipt["display"] if receipt["result"] is not None else "&mdash;"
    why = "" if verified else f'<div class="why">{esc(receipt["reason"])}</div>'
    parts.append(f'<div class="rc-result"><div><span class="k">{esc(label)}</span>'
                 f'<span class="v{" ok" if verified else ""}">{esc(value) if receipt["result"] is not None else value}</span>'
                 f'</div>{why}</div>')

    if receipt["ascii"]:
        scales = {entry["scale"] for entry in receipt["inputs"]}
        units = {entry["unit"] for entry in receipt["inputs"]}
        unit_note = ("Inputs in " + ", ".join(sorted(" ".join(p for p in (s, u) if p) for s in scales for u in units))
                     + (". The scale cancels out in a division." if receipt["operation"] in ("percent_of", "percent_change", "ratio") else "."))
        math_block = f'<pre class="ascii"><code>{esc(receipt["ascii"])}</code></pre><div class="units">{esc(unit_note)}</div>'
    else:
        math_block = f'<div class="rv">No arithmetic was performed. {esc(receipt["reason"])}</div>'
    steps = "".join(
        f'<li class="{esc(step["status"])}"><span class="mk">{esc(step["status"].upper())}</span>'
        f'<span><span class="lb">{esc(step["label"])}</span>'
        + "".join(f'<span class="dt">{esc(detail)}</span>' for detail in step["details"] if detail) + "</span></li>"
        for step in audit_steps(receipt)) or '<li class="note"><span class="mk">NOTE</span><span class="lb">No checks ran.</span></li>'
    passed = sum(item["status"] == "pass" for item in receipt["checks"])
    failed = sum(item["status"] == "fail" for item in receipt["checks"])
    parts.append('<div class="grid2">'
                 f'<section class="math"><span class="k">Formula &amp; substitution</span>{math_block}</section>'
                 f'<section><span class="k">Audit steps &amp; verification &middot; {len(receipt["checks"])} checks '
                 f'&middot; {passed} pass &middot; {failed} fail</span>'
                 f'<ol class="steps">{steps}</ol></section></div>')

    if receipt["inputs"]:
        statuses = input_statuses(receipt)
        rows = "".join(
            f'<tr><td>{esc(entry["name"])}<span class="role">{esc(entry["role"])}</span></td>'
            f'<td class="num">{esc(entry["used_display"] or "n/a")}</td>'
            f'<td class="q">&ldquo;{esc(entry["quote"])}&rdquo;</td>'
            f'<td class="cite">{esc(entry["citation"])}'
            + (f'<small>{esc(entry["metadata"]["form"])} {esc(entry["accession"])}</small>' if entry.get("metadata") else "")
            + f'</td><td class="chk {statuses[i]}">{statuses[i].upper()}</td></tr>'
            for i, entry in enumerate(receipt["inputs"]))
        parts.append('<div class="sec"><span class="k">Audited inputs</span><table class="inp"><thead><tr>'
                     '<th>Item</th><th style="text-align:right">Used value</th><th>Source quote (as written)</th>'
                     f'<th>Citation</th><th>Check</th></tr></thead><tbody>{rows}</tbody></table></div>')

    bar = receipt.get("bar")
    if bar:
        pct = max(0.0, min(bar["fraction"], 1.0)) * 100
        parts.append(f'<div class="sec"><span class="k">Proportion</span>'
                     f'<div class="bar-track" role="img" aria-label="{esc(bar["caption"])}">'
                     f'<div class="bar-fill" style="width:{pct:.2f}%"></div></div>'
                     '<div class="bar-scale"><span>0%</span><span>50%</span><span>100%</span></div>'
                     f'<div class="bar-cap">{esc(bar["caption"])}</div></div>')
    return "".join(parts)


def record_html(interaction):
    """One record: the written answer and its sources, then the calculation receipt that validates it."""
    parts = ['<div class="rc">', header_bar("Answer record", interaction)]
    parts.append(f'<div class="sec"><span class="k">Answer</span><div class="ans">{esc(interaction["answer"])}</div></div>')
    if interaction["raw_answer"] and interaction["status"] != "answered":
        parts.append(f'<div class="sec"><span class="k">Model output that failed the citation check</span>'
                     f'<div class="ans">{esc(interaction["raw_answer"])}</div></div>')
    if interaction["sources"]:
        items = "".join(f"<li>{esc(source)}</li>" for source in interaction["sources"])
        parts.append(f'<div class="sec"><span class="k">Sources</span><ul class="src">{items}</ul></div>')
    receipt = interaction["calculation"]
    if receipt is not None and receipt["operation"] is not None:
        parts.append(receipt_html(receipt))
    elif receipt is not None:
        parts.append(f'<div class="quiet">Calculation check: nothing to calculate &middot; {esc(receipt["reason"])}</div>')
    parts.append("</div>")
    return "".join(parts)


# ----------------------------------------------------------------------------- evidence & review strip

def cited_pages(interaction):
    """(citation label, chunk, quotes on that page) for each distinct cited page, in citation order."""
    retrieved, pages = interaction["retrieved"], {}
    refs = [(ref, None) for ref in interaction["refs"]]
    if interaction["calculation"] is not None:
        refs += [(entry["ref"], entry["quote"]) for entry in interaction["calculation"]["inputs"]]
    for ref, quote in refs:
        if not isinstance(ref, int) or not 1 <= ref <= len(retrieved):
            continue
        chunk = retrieved[ref - 1]
        key = (chunk["accession"], chunk["page"])
        if key not in pages:
            pages[key] = {"label": f"[{ref}] p.{chunk['page']}", "chunk": chunk, "quotes": []}
        if quote:
            pages[key]["quotes"].append((ref, quote))
    return list(pages.values())


def render_evidence(interaction, prefix):
    st.html('<span class="k">Source document &middot; page preview</span>')
    pages = cited_pages(interaction)
    if not pages:
        st.html('<div class="rv">No cited page to preview.</div>')
        return
    labels = [page["label"] for page in pages]
    choice = st.radio("Cited page", labels, horizontal=True, key=f"page-{prefix}", label_visibility="collapsed")
    page = pages[labels.index(choice)]
    chunk = page["chunk"]
    metadata = chunk["metadata"]
    image = rag.page_image(metadata, chunk["page"])
    caption = f"{metadata['form']} filed {metadata['date']} · accession {chunk['accession']} · rendered page {chunk['page']}"
    if image:
        st.image(str(image), caption=caption)
    else:
        st.html(f'<div class="rv">{esc(caption)}: page image is not cached locally.</div>')
    if page["quotes"]:
        st.html('<div class="quotes">' + "".join(f'<div><span>[{ref}]</span> &ldquo;{esc(quote)}&rdquo;</div>'
                                                 for ref, quote in page["quotes"]) + "</div>")
    st.markdown(f"[Open the filing on SEC.gov]({metadata['url']})")


def save_feedback(interaction, verdict, corrected=None, note=None):
    try:
        with closing(rag.connect_ledger()) as ledger_db:
            ledger.add_feedback(ledger_db, interaction["id"], verdict, corrected_answer=corrected, note=note)
    except ERRORS as exc:
        st.error(f"Error: {exc}")
        return False
    flash(f"Saved '{verdict}' for record #{interaction['id']}.")
    return True


def render_actions(interaction, prefix):
    st.html('<span class="k">Review</span>')
    history = interaction["feedback"]
    if history:
        latest = history[-1]
        tone = "okv" if latest["verdict"] == "approved" else ""
        line = (f'<b>Latest</b> <span class="{tone}">{esc(latest["verdict"])}</span> &middot; {esc(when(latest["ts"]))} UTC'
                + (f'<br>note: {esc(latest["note"])}' if latest["note"] else "")
                + (f'<br>correction: {esc(latest["corrected_answer"])}' if latest["corrected_answer"] else ""))
    else:
        line = "<b>Latest</b> not reviewed yet"
    st.html(f'<div class="rv">{line}</div>')

    note = st.text_input("Reviewer note (optional)", key=f"note-{prefix}", placeholder="e.g. wrong fiscal year")
    approve_col, edit_col, reject_col = st.columns([1, 1.45, 1], gap="small")
    if approve_col.button("Approve", type="primary", key=f"approve-{prefix}", width="stretch"):
        if save_feedback(interaction, "approved", note=note):
            st.rerun()
    if edit_col.button("Edit Correction", key=f"edit-{prefix}", width="stretch"):
        st.session_state[f"editing-{prefix}"] = True
    if reject_col.button("Reject", key=f"reject-{prefix}", width="stretch"):
        if save_feedback(interaction, "rejected", note=note):
            st.rerun()

    if st.session_state.get(f"editing-{prefix}"):
        with st.form(f"correct-{prefix}"):
            default = interaction["answer"] if interaction["status"] == "answered" else ""
            corrected = st.text_area("Corrected answer (keep [n] citations if you can)", value=default,
                                     key=f"corrected-{prefix}", height=110)
            save_col, cancel_col = st.columns(2)
            save = save_col.form_submit_button("Save correction", type="primary", width="stretch")
            cancel = cancel_col.form_submit_button("Cancel", width="stretch")
        if cancel:
            st.session_state[f"editing-{prefix}"] = False
            st.rerun()
        if save and save_feedback(interaction, "corrected", corrected=corrected, note=note):
            st.session_state[f"editing-{prefix}"] = False
            st.rerun()

    if len(history) > 1:
        with st.expander(f"Review log ({len(history)})"):
            st.html('<div class="rv">' + "<br>".join(
                f'{esc(when(item["ts"]))} &middot; {esc(item["verdict"])}' + (f' &middot; {esc(item["note"])}' if item["note"] else "")
                for item in history) + "</div>")


def render_interaction(interaction_id, key):
    with closing(rag.connect_ledger()) as ledger_db:
        interaction = ledger.get_interaction(ledger_db, interaction_id)
    if interaction is None:
        st.warning(f"Record #{interaction_id} was not found in the ledger.")
        return
    prefix = f"{key}-{interaction['id']}"
    if interaction["retrieved"] and rag.weak_match(interaction["retrieved"]):
        st.warning("Weak match: even the closest excerpts fit this question poorly, so the answer may not be "
                   "in the index. Check the filing, or index more pages.")
    st.html(record_html(interaction))
    if interaction["example_ids"]:
        st.caption("Reviewed examples used in the prompt: " + ", ".join(f"#{i}" for i in interaction["example_ids"]))
    evidence, actions = st.columns([1.3, 1], gap="medium", border=True)
    with evidence:
        render_evidence(interaction, prefix)
    with actions:
        render_actions(interaction, prefix)
    render_excerpt_marks(interaction, prefix)


# ----------------------------------------------------------------------------- excerpt-level feedback

MARK_LABELS = {"good": "Good", "wrong": "Wrong"}


def save_mark(interaction_id, chunk, key):
    """on_change for an excerpt's Good / Wrong control; deselecting clears the mark."""
    mark = {label: mark for mark, label in MARK_LABELS.items()}.get(st.session_state.get(key), "cleared")
    try:
        with closing(rag.connect_ledger()) as ledger_db:
            ledger.mark_excerpt(ledger_db, interaction_id, chunk["accession"], chunk["page"], chunk["part"], mark)
    except ERRORS as exc:
        st.error(f"Error: {exc}")


def filing_labels(interaction):
    """{accession: label} for the filings this question retrieved from, then every other indexed filing."""
    labels = {}
    entries = [(chunk["accession"], chunk["metadata"]) for chunk in interaction["retrieved"]]
    try:
        with closing(rag.connect()) as db:
            entries += [(accession, json.loads(metadata)) for accession, metadata in
                        db.execute("SELECT accession, metadata FROM chunks GROUP BY accession ORDER BY accession")]
    except ERRORS:
        pass  # the retrieved filings are still offered
    for accession, metadata in entries:
        labels.setdefault(accession, f"{metadata.get('form', '?')} filed {metadata.get('date', '?')} · "
                                     f"CIK {metadata.get('cik', '?')} · {accession}")
    return labels


def render_excerpt_marks(interaction, prefix):
    retrieved = interaction["retrieved"]
    if not retrieved:
        return
    marks = interaction["marks"]
    # A fixed label and expanded state: changing either would make Streamlit redraw (and collapse) it on every mark.
    with st.expander(f"Mark the {len(retrieved)} retrieved excerpts", expanded=True):
        st.caption(f"Good: this excerpt helps answer the question. Wrong: it does not. {len(marks)} of "
                   f"{len(retrieved)} marked. Marks save as you click and are used to improve search ranking.")
        for number, chunk in enumerate(retrieved, 1):
            key = f"mark-{prefix}-{number}"
            # Show the ledger's latest mark (the same record can be open in two tabs).
            current = marks.get((chunk["accession"], chunk["page"], chunk["part"])) or {}
            st.session_state[key] = MARK_LABELS.get(current.get("mark"))
            by_claude = " · marked by Claude (click to override)" if current.get("reviewer") == "claude" else ""
            label_col, mark_col = st.columns([3, 2], vertical_alignment="center")
            label_col.caption(f"[{number}] {chunk['metadata']['form']} {chunk['accession']} · rendered page {chunk['page']}"
                              f" · part {chunk['part']} · similarity {chunk['score']:.3f}{by_claude}")
            mark_col.segmented_control(f"Mark excerpt {number}", list(MARK_LABELS.values()), key=key,
                                       label_visibility="collapsed", on_change=save_mark,
                                       args=(interaction["id"], chunk, key))
            st.code(rag.excerpt_text(chunk), language=None, wrap_lines=True)

        st.html('<span class="k">Answer is on a page not shown here?</span>')
        for item in interaction["answer_pages"]:
            st.html(f'<div class="rv">{esc(when(item["ts"]))} &middot; {esc(item["accession"])} rendered page '
                    f'{esc(item["page"])}' + (f' &middot; {esc(item["note"])}' if item["note"] else "")
                    + (" &middot; by Claude" if item["reviewer"] == "claude" else "") + "</div>")
        labels = filing_labels(interaction)
        with st.form(f"answer-page-{prefix}", clear_on_submit=True):
            filing_col, page_col = st.columns([3, 1])
            accession = filing_col.selectbox("Filing", list(labels), format_func=labels.get, key=f"ap-filing-{prefix}")
            page = page_col.number_input("Rendered page", min_value=1, step=1, value=None, key=f"ap-page-{prefix}",
                                         help="The page number in the page preview (the PDF page), not the printed one.")
            note = st.text_input("Note (optional)", key=f"ap-note-{prefix}", placeholder="e.g. revenue by region table")
            submitted = st.form_submit_button("Save answer page")
        if submitted:
            if page is None:
                st.warning("Enter the page number first.")
                return
            try:
                with closing(rag.connect_ledger()) as ledger_db:
                    ledger.add_answer_page(ledger_db, interaction["id"], accession, int(page), note)
            except ERRORS as exc:
                st.error(f"Error: {exc}")
                return
            flash(f"Saved answer page {int(page)} for record #{interaction['id']}.")
            st.rerun()


# ----------------------------------------------------------------------------- tabs

def ask_tab(top_k, max_examples):
    with st.form("ask"):
        question = st.text_area("Question", key="question",
                                placeholder="e.g. What was Seagate's net margin in fiscal 2026?")
        submitted = st.form_submit_button("Run", type="primary")
    st.caption("Every answer must cite the excerpts it uses. When the question involves arithmetic (a margin, "
               "growth, ratio, difference or total), a calculation receipt below the answer re-checks the figures "
               "against the filing and redoes the math in Python.")
    if submitted:
        if not question.strip():
            st.warning("Type a question first.")
        else:
            try:
                with st.spinner("Retrieving excerpts, answering, and checking any calculation..."):
                    with closing(rag.connect()) as db, closing(rag.connect_ledger()) as ledger_db:
                        result = rag.ask_structured(db, question.strip(), top_k,
                                                    ledger_db=ledger_db, max_examples=max_examples)
                        st.session_state["last_interaction"] = ledger.log_interaction(ledger_db, result)
            except ERRORS as exc:
                st.error(f"Error: {exc}")
    if "last_interaction" in st.session_state:
        render_interaction(st.session_state["last_interaction"], "ask")


def history_tab():
    with closing(rag.connect_ledger()) as ledger_db:
        rows = ledger.recent_interactions(ledger_db, limit=200)
    if st.checkbox("Only show unreviewed", key="history-unreviewed"):
        rows = [row for row in rows if row["verdict"] is None]
    if not rows:
        st.info("Nothing to show yet. Questions asked here or with `python edgar_rag.py ask` appear in this list.")
        return
    st.dataframe([{"ID": row["id"], "Asked (UTC)": when(row["ts"]), "Question": row["question"],
                   "Answer": row["status"], "Calculation": row["check"] or "", "Review": row["verdict"] or "not reviewed",
                   "Excerpts marked": row["marked"]} for row in rows],
                 hide_index=True)
    questions = {row["id"]: row["question"] for row in rows}
    selected = st.selectbox("Open a record to review", list(questions), key="history-pick",
                            format_func=lambda i: f"#{i}: {questions[i][:90]}")
    render_interaction(selected, "history")


def index_tab():
    with closing(rag.connect()) as db:
        filings = rag.index_summary(db)
    st.html('<span class="k">Indexed filings</span>')
    if filings:
        st.dataframe([{"CIK": f["cik"], "Form": f["form"], "Filed": f["date"], "Accession": f["accession"],
                       "Rendered pages": ", ".join(str(page) for page in f["pages"]), "Chunks": f["chunks"],
                       "Filing": f["url"]} for f in filings],
                     hide_index=True, column_config={"Filing": st.column_config.LinkColumn(display_text="SEC link")})
    else:
        st.info("The index is empty. Ingest pages from the command line, for example: "
                "`python edgar_rag.py ingest --cik 1137789 --form 10-K --pages 1,38`")
    results = latest_results(rag.DATA / "quarantine")
    quarantined = [record for record in results if record["status"] == "quarantined"]
    passed, failed = st.columns(2, border=True)
    passed.metric("Pages passing validation", len(results) - len(quarantined))
    failed.metric("Pages quarantined", len(quarantined))
    if quarantined:
        st.html('<span class="k">Quarantined pages (latest result per page)</span>')
        st.dataframe([{"Accession": r["accession"], "Form": r["form"], "Rendered page": r["page"],
                       "Problems": "; ".join(r["problems"]), "Logged (UTC)": when(r["ts"])}
                      for r in quarantined], hide_index=True)
        st.caption("Re-ingest a page to retry it; if a page-N.json was cached for it before validation existed, "
                   "delete that file first.")
    st.caption(f"Data folder: {rag.DATA.resolve()}")


def main():
    st.set_page_config(page_title="EDGAR Filing Audit", layout="wide")
    st.html(CSS)
    st.html('<div class="audit-head"><div class="t">EDGAR Filing Audit</div>'
            '<div class="s">Cited answers from indexed SEC filing pages &middot; citations checked, '
            'any arithmetic re-checked in Python &middot; verify against the source &middot; not financial advice</div></div>')
    show_flash()
    with st.sidebar:
        st.html('<span class="k">Settings</span>')
        top_k = st.slider("Excerpts to retrieve (top-k)", 1, 10, 5)
        max_examples = st.slider("Reviewed examples in prompt", 0, 5, rag.DEFAULT_EXAMPLES,
                                 help="Approved or corrected answers to similar past questions. 0 turns this off.")
    # key + on_change="rerun" make the selected tab persist when saving a review reruns the app.
    ask, history, index = st.tabs(["Ask", "Review history", "Index"], key="tab", on_change="rerun")
    with ask:
        ask_tab(top_k, max_examples)
    with history:
        history_tab()
    with index:
        index_tab()


main()
