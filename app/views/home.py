"""Home: what the app does, headline numbers, and sample pages to try."""

import streamlit as st
from ui import sample_label, samples, stat_card, svg

from legal2a import config

STEPS = [("Scan", "scan"), ("Classify", "classify"), ("Extract", "extract"), ("Review", "review")]
# shortcut: typed in from README.md "Results"; update them when those numbers change
STATS = [
    ("classify", "Document classes", "19", "18 types + Unknown"),
    ("chart", "Macro-F1, new layouts", "0.893", "template-aware, 4 rotations"),
    ("target", "Macro-F1, fixed split", "0.993", "optimistic"),
    ("sliders", "Review threshold", f"{config.THRESHOLD:.2f}", "classifier confidence"),
]
FEATURES = [
    (
        "Know what it is",
        "A frozen SigLIP model reads the page in 4 rotations. A classifier picks 1 of 18 types, or Unknown.",
    ),
    (
        "Pull out the fields",
        "A vision language model fills the schema for that type, and the JSON is checked against it.",
    ),
    (
        "Say when to look",
        "Low confidence, cut-off tables or empty answers send the page to a person. Nothing fails silently.",
    ),
]

chips = "".join(f'<div class="chip">{svg(icon)}{name}</div>' for name, icon in STEPS)
st.html(f"""<div class="hero"><div>
    <div class="eyebrow">Harvey × Break Through Tech AI Studio</div>
    <h1>Legal Document Intake</h1>
    <p>Turn a scanned page into a document type, structured fields and one clear decision: handle it
    automatically, or send it to a person.</p></div>
    <div class="flow">{chips}</div></div>""")
st.write("")
if st.button("Review a page", type="primary", icon=":material/upload_file:"):
    st.switch_page("views/review.py")

st.subheader("At a glance")
for column, stat in zip(st.columns(len(STATS)), STATS, strict=True):
    column.html(stat_card(*stat))

st.subheader("What it does")
for column, (title, text) in zip(st.columns(len(FEATURES)), FEATURES, strict=True):
    column.html(f'<div class="feat"><h4>{title}</h4><p>{text}</p></div>')

pages = samples()
if pages:
    st.subheader("Try a sample page")
    for column, path in zip(st.columns(len(pages[:4])), pages[:4], strict=False):
        with column, st.container(border=True, key=f"sample_{path.stem}"):
            st.image(str(path), width="stretch")
            st.caption(sample_label(path))
            if st.button("Open", key=f"open_{path.stem}", width="stretch"):
                st.session_state["sample"] = path.name
                st.switch_page("views/review.py")
