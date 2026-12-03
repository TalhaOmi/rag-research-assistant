"""Streamlit front end. It only talks to the FastAPI service; it contains no RAG logic.

Run:  streamlit run src/paper_assistant/ui.py
"""

from __future__ import annotations

import os

import httpx
import streamlit as st

from paper_assistant.perf import format_cost, format_ms, summarise

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Research Paper Assistant", page_icon="📄")
st.title("Research Paper Assistant")
st.caption(
    "Ask about the indexed papers. Every answer cites paper and page; "
    "if the papers do not contain the answer, it says so."
)

if "history" not in st.session_state:
    st.session_state["history"] = []


def api_error(error: Exception) -> str:
    if isinstance(error, httpx.HTTPStatusError):
        try:
            detail = error.response.json().get("detail", error.response.text)
        except ValueError:
            detail = error.response.text
        return f"API error {error.response.status_code}: {detail}"
    return f"Could not reach the API: {error}"


# --- sidebar: retrieval setting + document management ---------------------------------------
k = st.sidebar.slider("Passages to retrieve", 1, 10, 5)

st.sidebar.header("Documents")
try:
    documents = httpx.get(f"{API_URL}/documents", timeout=30).json()
except (httpx.HTTPError, ValueError):
    documents = []
st.sidebar.caption(f"{len(documents)} indexed")
with st.sidebar.expander("List"):
    for doc in documents:
        st.write(f"{doc['title'] or doc['doc_id']} ({doc['n_chunks']} chunks)")

with st.sidebar.expander("Upload or remove (admin)"):
    # The token lives only in this browser session; it is sent as a header, never stored.
    token = st.text_input("Admin token", type="password")
    headers = {"X-Admin-Token": token}
    upload = st.file_uploader("PDF to add", type=["pdf"])
    if st.button("Upload and index", disabled=upload is None or not token) and upload:
        with st.spinner("Parsing and embedding..."):
            try:
                response = httpx.post(
                    f"{API_URL}/documents",
                    files={"file": (upload.name, upload.getvalue(), "application/pdf")},
                    headers=headers,
                    timeout=600,
                )
                response.raise_for_status()
                result = response.json()
                st.success(f"{result['doc_id']}: {result['status']} ({result['n_chunks']} chunks)")
            except httpx.HTTPError as error:
                st.error(api_error(error))

    if documents:
        target = st.selectbox("Remove", [d["doc_id"] for d in documents])
        if st.button("Delete document", disabled=not token):
            try:
                httpx.delete(
                    f"{API_URL}/documents/{target}", headers=headers, timeout=60
                ).raise_for_status()
                st.success(f"Removed {target}")
            except httpx.HTTPError as error:
                st.error(api_error(error))

    if st.button("Sync with storage", disabled=not token):
        with st.spinner("Syncing..."):
            try:
                response = httpx.post(f"{API_URL}/documents/sync", headers=headers, timeout=3600)
                response.raise_for_status()
                st.json(response.json())
            except httpx.HTTPError as error:
                st.error(api_error(error))

# --- ask ------------------------------------------------------------------------------------
question = st.text_input("Question", placeholder="What metrics are used to evaluate explanations?")

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Searching the papers..."):
        try:
            response = httpx.post(
                f"{API_URL}/ask", json={"question": question, "k": k}, timeout=300
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as error:
            st.error(api_error(error))
            st.stop()

    if data["answerable"]:
        st.markdown(data["answer"])
        st.subheader("Citations")
        for c in data["citations"]:
            label = f"{c['title'] or c['paper_id']} (p.{c['page']})"
            st.markdown(f"- [{label}]({c['url']})" if c["url"] else f"- {label}")
    else:
        st.warning("Not in the sources. The papers I have do not answer this question.")

    usage = data.get("usage", {})
    st.session_state["history"].append(
        {
            "latency_ms": data["latency_ms"],
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "cost_usd": data.get("cost_usd"),
        }
    )
    cols = st.columns(4)
    cols[0].metric("Total", format_ms(data["latency_ms"]))
    cols[1].metric("Retrieval / generation", f"{data['retrieval_ms']} / {data['generation_ms']} ms")
    cols[2].metric(
        "Tokens in / out", f"{usage.get('input_tokens', 0)} / {usage.get('output_tokens', 0)}"
    )
    cols[3].metric("Cost", format_cost(data.get("cost_usd")))
    st.caption(f"{data.get('provider', '?')} / {data.get('model', '?')}")

    with st.expander("Retrieved passages"):
        for s in data["sources"]:
            st.markdown(f"**{s['title'] or s['paper_id']}**, p.{s['page']}")
            st.text(s["text"][:600])

if st.session_state["history"]:
    summary = summarise(st.session_state["history"])
    with st.expander(f"Session performance ({summary['n']} questions)"):
        st.write(
            f"Latency p50 {format_ms(summary['latency_p50_ms'])}, "
            f"p95 {format_ms(summary['latency_p95_ms'])}. "
            f"Mean tokens in/out {summary['mean_input_tokens']:.0f} / "
            f"{summary['mean_output_tokens']:.0f}. "
            f"Total cost {format_cost(summary['total_cost_usd'])}."
        )
