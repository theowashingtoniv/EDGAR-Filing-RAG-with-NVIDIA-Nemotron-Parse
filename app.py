"""Streamlit UI: ask questions, review answers into the feedback ledger, and check the index.

Run from the repository root, with the same environment variables as the CLI:

    streamlit run app.py

Ingestion stays on the CLI (python edgar_rag.py ingest ...): it is slow and pages are chosen by hand.
"""

from contextlib import closing
import sqlite3

import requests
import streamlit as st

import edgar_rag as rag
from src import ledger
from src.validate import latest_results

ERRORS = (ValueError, KeyError, requests.RequestException, OSError, sqlite3.Error)
VERDICT_CHOICES = {"Approve": "approved", "Reject": "rejected", "Correct": "corrected"}


def md(text):
    """Escape $ so dollar amounts are not rendered as LaTeX math by st.markdown."""
    return text.replace("$", r"\$")


def flash(message):
    st.session_state["flash"] = message


def show_flash():
    message = st.session_state.pop("flash", None)
    if message:
        st.success(message)


def render_feedback(interaction, key):
    history = interaction["feedback"]
    if history:
        latest = history[-1]
        summary = f"Latest review: **{latest['verdict']}** ({latest['ts'][:19].replace('T', ' ')} UTC)"
        if latest["note"]:
            summary += f" · note: {latest['note']}"
        st.info(md(summary))
        if latest["corrected_answer"]:
            st.markdown("**Corrected answer**")
            st.markdown(md(latest["corrected_answer"]))
        if len(history) > 1:
            with st.expander(f"All {len(history)} reviews"):
                for item in history:
                    st.markdown(md(f"- {item['ts'][:19].replace('T', ' ')}: **{item['verdict']}**"
                                   + (f" · {item['note']}" if item["note"] else "")))
    else:
        st.caption("Not reviewed yet.")

    prefix = f"{key}-{interaction['id']}"
    with st.form(f"feedback-{prefix}"):
        choice = st.radio("Your review", list(VERDICT_CHOICES), horizontal=True, key=f"verdict-{prefix}")
        default = interaction["answer"] if interaction["status"] == "answered" else ""
        corrected = st.text_area("Corrected answer (used only with Correct; keep [n] citations if you can)",
                                 value=default, key=f"corrected-{prefix}")
        note = st.text_input("Note (optional)", key=f"note-{prefix}")
        if st.form_submit_button("Save review"):
            verdict = VERDICT_CHOICES[choice]
            try:
                with closing(rag.connect_ledger()) as ledger_db:
                    ledger.add_feedback(ledger_db, interaction["id"], verdict,
                                        corrected_answer=corrected if verdict == "corrected" else None, note=note)
            except ERRORS as exc:
                st.error(f"Error: {exc}")
            else:
                flash(f"Saved '{verdict}' for interaction #{interaction['id']}.")
                st.rerun()


def render_interaction(interaction_id, key):
    with closing(rag.connect_ledger()) as ledger_db:
        interaction = ledger.get_interaction(ledger_db, interaction_id)
    if interaction is None:
        st.warning(f"Interaction #{interaction_id} was not found in the ledger.")
        return
    st.subheader(md(f"#{interaction['id']}: {interaction['question']}"))
    st.caption(f"Asked {interaction['ts'][:19].replace('T', ' ')} UTC · chat model {interaction['chat_model'] or 'n/a'}"
               f" · embedding model {interaction['embedding_model']}")
    if interaction["status"] == "answered":
        st.markdown(md(interaction["answer"]))
    else:
        st.warning(interaction["answer"])
        if interaction["raw_answer"]:
            with st.expander("Model output that failed the citation check"):
                st.text(interaction["raw_answer"])
    if interaction["sources"]:
        st.markdown("**Sources**")
        for source in interaction["sources"]:
            st.markdown(md(f"- {source}"))
    if interaction["example_ids"]:
        st.caption("Reviewed examples used in the prompt: "
                   + ", ".join(f"#{example_id}" for example_id in interaction["example_ids"]))

    retrieved = interaction["retrieved"]
    cited, seen = [], set()
    for ref in interaction["refs"]:
        if 1 <= ref <= len(retrieved):
            chunk = retrieved[ref - 1]
            page_key = (chunk["accession"], chunk["page"])
            if page_key not in seen:
                seen.add(page_key)
                cited.append((ref, chunk))
    if cited:
        with st.expander(f"Cited pages ({len(cited)})", expanded=True):
            columns = st.columns(min(len(cited), 3))
            for i, (ref, chunk) in enumerate(cited):
                image = rag.page_image(chunk["metadata"], chunk["page"])
                caption = f"[{ref}] {chunk['metadata']['form']} {chunk['accession']}, rendered page {chunk['page']}"
                with columns[i % len(columns)]:
                    if image:
                        st.image(str(image), caption=caption)
                    else:
                        st.caption(f"{caption}: page image not cached")
    if retrieved:
        with st.expander(f"All {len(retrieved)} retrieved excerpts"):
            for i, chunk in enumerate(retrieved, 1):
                st.markdown(f"**[{i}]** {chunk['metadata']['form']} {chunk['accession']}, rendered page {chunk['page']},"
                            f" part {chunk['part']} · similarity {chunk['score']:.3f}")
                st.text(chunk["text"])
    st.divider()
    render_feedback(interaction, key)


def ask_tab(top_k, max_examples):
    with st.form("ask"):
        question = st.text_area("Question", placeholder="What was Seagate's revenue in its latest fiscal year?")
        submitted = st.form_submit_button("Ask", type="primary")
    if submitted:
        if not question.strip():
            st.warning("Type a question first.")
        else:
            try:
                with st.spinner("Retrieving excerpts and asking the model..."):
                    with closing(rag.connect()) as db, closing(rag.connect_ledger()) as ledger_db:
                        result = rag.answer_structured(db, question.strip(), top_k,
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
    st.dataframe([{"ID": row["id"], "Asked (UTC)": row["ts"][:19].replace("T", " "), "Question": row["question"],
                   "Status": row["status"], "Review": row["verdict"] or "not reviewed"} for row in rows],
                 hide_index=True)
    questions = {row["id"]: row["question"] for row in rows}
    selected = st.selectbox("Open an interaction to review", list(questions), key="history-pick",
                            format_func=lambda i: f"#{i}: {questions[i][:90]}")
    render_interaction(selected, "history")


def index_tab():
    with closing(rag.connect()) as db:
        filings = rag.index_summary(db)
    st.markdown("**Indexed filings**")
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
    passed, failed = st.columns(2)
    passed.metric("Pages passing validation", len(results) - len(quarantined))
    failed.metric("Pages quarantined", len(quarantined))
    if quarantined:
        st.markdown("**Quarantined pages** (latest result per page). Re-ingest a page to retry it; if a "
                    "`page-N.json` was cached for it before validation existed, delete that file first.")
        st.dataframe([{"Accession": r["accession"], "Form": r["form"], "Rendered page": r["page"],
                       "Problems": "; ".join(r["problems"]), "Logged (UTC)": r["ts"][:19].replace("T", " ")}
                      for r in quarantined], hide_index=True)
    st.caption(f"Data folder: {rag.DATA.resolve()}")


def main():
    st.set_page_config(page_title="EDGAR Filing RAG", layout="wide")
    st.title("EDGAR Filing RAG")
    st.caption("Answers come only from indexed filing pages and are checked for citations, which does not prove "
               "they are right. Verify every claim against the source filing. Not financial advice.")
    show_flash()
    with st.sidebar:
        st.header("Settings")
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
