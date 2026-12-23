# ruff: noqa: E501  (long lines are CSS and copy)
"""Web app: upload a scanned page -> type, confidence, AUTO or NEEDS REVIEW, extracted fields.

Start it with: python -m legal2a app
Optional logos: put harvey.(svg|png) and breakthrough.(svg|png) in app/assets/ and they replace the text wordmarks.
"""

import json

import streamlit as st
from PIL import Image

from legal2a import config
from legal2a.data import load_schema
from legal2a.extract import extract, short_error
from legal2a.pipeline import predict
from legal2a.review import freeform_classes, review_reasons

ASSETS = config.ROOT / "app" / "assets"
HOME, REVIEW, ABOUT = "Home", "Review a page", "About"
# shortcut: typed in from README.md "Results"; update them when the README numbers change
SNAPSHOT = [
    ("Document classes", "19", "18 types + Unknown"),
    ("Macro-F1, new layouts", "0.89", "template-aware CV"),
    ("Macro-F1, fixed split", "0.99", "optimistic"),
    ("Review threshold", f"{config.THRESHOLD:.0%}", "classifier confidence"),
]
STEPS = [
    ("Scan", ":material/description:"),
    ("Classify", ":material/category:"),
    ("Extract", ":material/data_object:"),
    ("Review", ":material/fact_check:"),
]
FEATURES = [
    (
        "Know what it is",
        "A frozen SigLIP model reads the page in 4 rotations; a classifier picks 1 of 18 types or Unknown.",
    ),
    (
        "Pull out the fields",
        "A vision language model fills the schema for that type and the JSON is checked against it.",
    ),
    (
        "Say when to look",
        "Low confidence, cut-off tables or empty answers send the page to a person. Nothing is silent.",
    ),
]

CSS = """<style>
:root { --ink:#111111; --muted:#6B6A66; --line:#E4E0D8; --paper:#FFFFFF; --accent:#111111; }
.stApp { background:#F7F5F0; color:var(--ink); }
h1, h2, h3, .hero h1 { font-family: Georgia, 'Times New Roman', serif; font-weight:500; letter-spacing:-0.02em; color:var(--ink); }
.block-container { padding-top:2rem; max-width:1180px; }
[data-testid="stSidebar"] { background:#EFECE4; border-right:1px solid var(--line); }
.brand { display:flex; align-items:center; gap:.6rem; padding:.2rem 0 1rem; border-bottom:1px solid var(--line); margin-bottom:1rem; }
.brand b { font-family:Georgia,serif; font-size:1.5rem; font-weight:600; letter-spacing:-0.02em; }
.brand span { color:var(--muted); font-size:.72rem; letter-spacing:.08em; text-transform:uppercase; }
.hero { background:var(--paper); border:1px solid var(--line); border-radius:20px; padding:2.2rem 2.4rem;
        display:flex; justify-content:space-between; align-items:center; gap:2rem; flex-wrap:wrap; }
.eyebrow { font-size:.72rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; color:#8A6D2F; }
.hero h1 { font-size:2.6rem; margin:.3rem 0 .6rem; line-height:1.1; }
.hero p { color:var(--muted); font-size:1.02rem; max-width:34rem; margin:0; }
.flow { display:flex; align-items:center; gap:.5rem; background:#F3F1EA; border-radius:16px; padding:1.1rem; }
.chip { background:var(--paper); border:1px solid var(--line); border-radius:12px; padding:.8rem 1rem; text-align:center;
        font-size:.8rem; font-weight:600; min-width:78px; box-shadow:0 1px 2px rgba(0,0,0,.04); }
.chip i { display:block; font-style:normal; font-size:1.3rem; margin-bottom:.15rem; }
.arrow { color:var(--muted); }
.stat { background:var(--paper); border:1px solid var(--line); border-radius:14px; padding:1rem 1.2rem; }
.stat small { color:var(--muted); text-transform:uppercase; letter-spacing:.08em; font-size:.68rem; font-weight:600; }
.stat div { font-family:Georgia,serif; font-size:2rem; line-height:1.2; }
.stat em { color:var(--muted); font-style:normal; font-size:.78rem; }
.feat { background:var(--paper); border:1px solid var(--line); border-radius:14px; padding:1.2rem 1.3rem; height:100%; }
.feat h4 { font-family:Georgia,serif; font-weight:500; margin:0 0 .4rem; font-size:1.15rem; }
.feat p { color:var(--muted); font-size:.92rem; margin:0; }
.stButton > button[kind="primary"], .stDownloadButton > button { background:var(--accent); color:#fff; border:0; border-radius:10px; }
[data-testid="stFileUploaderDropzone"] { border:2px dashed #B9B3A5; background:var(--paper); border-radius:14px; }
[data-testid="stImage"] img { border-radius:10px; border:1px solid var(--line); }
</style>"""


def logo(name: str, fallback: str) -> str:
    """Inline <img> for app/assets/<name>.svg|png if present, else a text wordmark."""
    import base64

    for ext, mime in (("svg", "image/svg+xml"), ("png", "image/png")):
        path = ASSETS / f"{name}.{ext}"
        if path.exists():
            return f'<img src="data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}" height="28">'
    return f"<b>{fallback}</b>"


def home() -> None:
    flow = '<span class="arrow">→</span>'.join(f'<div class="chip"><i>{i}</i>{n}</div>' for n, i in STEPS)
    st.html(f"""<div class="hero"><div>
        <div class="eyebrow">Harvey × Break Through Tech AI Studio</div>
        <h1>Legal Document Intake</h1>
        <p>Turn a scanned page into a document type, structured fields and a clear decision: handle it automatically
        or send it to a person. Built for the review queue in due diligence, litigation and lease work.</p></div>
        <div class="flow">{flow}</div></div>""")
    st.write("")
    if st.button("Review a page", type="primary"):
        st.session_state["page"] = REVIEW
        st.rerun()
    st.subheader("Project snapshot")
    for column, (label, value, note) in zip(st.columns(len(SNAPSHOT)), SNAPSHOT, strict=True):
        column.html(f'<div class="stat"><small>{label}</small><div>{value}</div><em>{note}</em></div>')
    st.subheader("What it does")
    for column, (title, text) in zip(st.columns(len(FEATURES)), FEATURES, strict=True):
        column.html(f'<div class="feat"><h4>{title}</h4><p>{text}</p></div>')


def review() -> None:
    st.title("Review a page")
    st.caption("Upload one scanned page to get its type, confidence, extracted fields and a review decision.")
    upload = st.file_uploader(
        "Scanned document", type=["png", "jpg", "jpeg", "tif", "tiff"], label_visibility="collapsed"
    )
    if not upload:
        st.info("Drop a PNG, JPEG or TIFF page above. Sample pages are in `test_docs/`.")
        return
    image = Image.open(upload)
    try:
        prediction = predict(image)
        freeform = freeform_classes()
    except config.SetupError as error:
        st.error(str(error))
        st.stop()
    document_type = prediction["type"]
    left, right = st.columns(2, gap="large")
    left.image(image, width="stretch")
    # for Unknown all 4 rotations score about the same, so the angle means nothing
    angle = "n/a" if document_type == "Unknown" else f"{prediction['angle']}°"
    right.subheader(document_type)
    status = right.empty()  # filled once, after extraction, so there is ONE final status
    right.progress(prediction["confidence"])
    right.caption(f"confidence {prediction['confidence']:.2f} · rotation {angle}")

    extraction = failure = None
    if document_type == "Unknown":
        right.info("Out of scope: no extraction.")
    else:
        try:
            with st.spinner("Extracting..."):
                extraction = extract(image, load_schema(document_type), max_wait=config.APP_MAX_WAIT)
        except Exception as error:
            failure = short_error(error)
    if extraction:
        if document_type in freeform:
            right.markdown("**Unreliable extraction:** this document type has no fixed structure.")
        if extraction["valid"]:
            right.write(f"✅ JSON valid · filled {extraction['filled']:.0%}")
        else:
            right.write(f"❌ JSON invalid {extraction['errors'][:1]}")
        right.json(extraction["data"], expanded=2)
        right.download_button(
            "Download JSON", json.dumps(extraction["data"], indent=2), f"{document_type}.json", "application/json"
        )

    reasons = review_reasons(prediction, extraction) + ([failure] if failure else [])
    if reasons:
        status.error("NEEDS REVIEW\n\n" + "\n".join(f"- {reason}" for reason in reasons))
    else:
        status.success("AUTO")


def about() -> None:
    st.title("About")
    st.warning("**AUTO does not mean the values are correct.** It means none of the review checks fired.")
    st.markdown(
        f"Pages below **{config.THRESHOLD:.0%}** classifier confidence, free-form types (CHART, NUTRITION), cut-off or "
        "unreadable model answers, schema failures and near-empty extractions all go to a person."
    )
    st.markdown(
        "**Known limits:** strict field accuracy was 0.51 on a small check; extraction was run on 49 of 150 test pages; "
        "long tables and very tall pages (credit card statements) extract poorly. Details are in the README."
    )
    st.caption("Break Through Tech AI Studio, Fall 2026. Classifier: frozen SigLIP + logistic regression.")


st.set_page_config(page_title="Legal Document Intake", page_icon="⚖️", layout="wide")
st.html(CSS)
with st.sidebar:
    st.html(
        f'<div class="brand">{logo("harvey", "Harvey")}<span>× {logo("breakthrough", "Break Through Tech")}</span></div>'
    )
    page = st.radio(
        "Workspace",
        [HOME, REVIEW, ABOUT],
        format_func=lambda name: {
            HOME: ":material/home: ",
            REVIEW: ":material/upload_file: ",
            ABOUT: ":material/info: ",
        }[name]
        + name,
        key="page",
    )
    st.caption("Legal 2A · multimodal document understanding")
{HOME: home, REVIEW: review, ABOUT: about}[page]()
