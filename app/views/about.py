"""About: the problem, the pipeline, and the limits."""

import streamlit as st

from legal2a import config

REPO = "https://github.com/Break-Through-Tech/Legal-2A-multimodal-document-understanding"

st.title("About")
st.markdown(
    "Law firms and in-house teams handle large volumes of scanned documents in due diligence, litigation and "
    "lease review, and the documents look alike. People decide what each page is, route it and retype its fields. "
    "This project automates that first pass and says when a person is still needed. It also tests whether "
    "vision embeddings separate document types well."
)

st.subheader("How it works")
st.graphviz_chart("""digraph {
    rankdir=TB; bgcolor="transparent"; node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", color="#C9C3B6",
    fontname="Helvetica", fontsize=11]; edge [color="#8A8780"];
    page [label="Scanned page"]; embed [label="SigLIP embedding\\n4 rotations"];
    clf [label="Logistic regression\\nbest rotation"]; unk [label="NEEDS REVIEW\\n(Unknown)", fillcolor="#F6DEDB"];
    llm [label="Vision language model\\nfills class schema"]; check [label="Check JSON\\nagainst schema"];
    rule [label="Review rule", shape=diamond]; auto [label="AUTO", fillcolor="#E3EFDF"];
    rev [label="NEEDS REVIEW", fillcolor="#F6DEDB"];
    page -> embed -> clf; clf -> unk [label=" Unknown"]; clf -> llm [label=" 18 types"]; llm -> check -> rule;
    rule -> auto [label=" no reason"]; rule -> rev [label=" any reason"]; }""")
st.markdown(
    f"A page goes to a person when it is predicted Unknown, when classifier confidence is below "
    f"**{config.THRESHOLD:.2f}**, for the free-form types (CHART, NUTRITION), when the model output was cut off, "
    "unreadable, invalid against the schema, or less than 30% filled."
)

st.subheader("Limitations")
st.markdown(
    "- **Wrong values can pass as AUTO.** Strict accuracy was 0.51 on a small check, and nothing checks for "
    "invented or misread values.\n"
    "- **Free-tier limits.** Requests are rate limited and capped in size.\n"
    "- **Long tables get cut.** The page is flagged, but the missing rows are not recovered.\n"
    "- **Very tall pages** (credit card statements) extract poorly.\n"
    "- **Thin evidence.** Extraction was run on 49 of 150 test pages.\n"
    "- **Not a legal corpus.** The dataset is general business documents, only part of them legal."
)

st.subheader("Project")
st.markdown(
    f"Built in the Break Through Tech AI Studio, Fall 2026, with Harvey as challenge partner. "
    f"Code and documentation: [{REPO.split('github.com/')[1]}]({REPO})."
)
