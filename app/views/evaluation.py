"""Evaluation: the measured numbers from README.md and docs/PROJECT.md. Nothing here is computed live."""

import pandas as pd
import streamlit as st
from ui import stat_card

# shortcut: typed in from README.md and docs/PROJECT.md; update them when those documents change
PARTIAL_RUN = [  # class, pages scored, accuracy on all answer-key values, pages cut off (49-page partial test run)
    ("ACCOUNT_STATEMENT", 2, 0.35, 2),
    ("BANK_CHECK", 3, 0.62, 1),
    ("COMMERCIAL_LEASE_AGREEMENT", 2, 0.72, 0),
    ("CREDIT_CARD_STATEMENT", 4, 0.06, 4),
    ("DELIVERY_NOTE", 3, 0.84, 2),
    ("EQUIPMENT_INSPECTION", 1, 0.75, 1),
    ("FORM_1040", 2, 0.69, 0),
    ("GLOSSARY", 1, 0.05, 0),
    ("PATENT", 3, 1.00, 0),
    ("PATIENT_INTAKE", 1, 0.28, 0),
    ("PAY_IN_SHEET", 3, 0.45, 3),
    ("PETITION_FORM", 1, 0.39, 1),
    ("PROXY_VOTING", 2, 0.34, 2),
    ("REAL_ESTATE", 6, 0.91, 0),
    ("SHIFT_SCHEDULE", 4, 0.10, 4),
    ("SHIPPING_INVOICE", 1, 0.86, 0),
]

st.title("Evaluation")
st.caption(
    "Measured results from the project repository. Treat the extraction numbers as a first look, not a final test."
)

st.subheader("Classification")
first, second = st.columns(2)
first.html(stat_card("chart", "Macro-F1, new layouts", "0.893", "template-aware cross-validation, 4 rotations"))
second.html(stat_card("target", "Macro-F1, fixed split", "0.993", "150 test pages. Optimistic"))
st.dataframe(
    pd.DataFrame(
        [
            ("Template-aware cross-validation, 10 folds (the realistic number)", 0.835, 0.893),
            ("Fixed test split, 150 pages (optimistic)", 0.980, 0.993),
        ],
        columns=["How it was measured", "No rotation", "Try 4 rotations"],
    ),
    hide_index=True,
    width="stretch",
)
st.info(
    "Many pages of one type share a template, so a random split puts near-copies in both train and test. "
    "That is why the fixed-split score is higher than you should expect on new layouts."
)

st.subheader("Extraction")
st.warning(
    "**Partial run: 49 of 150 test pages (2026-12-01).** It stopped because of Groq free-tier limits. "
    "The pages are the first ones by id, not a stratified sample, so every number below is rough.",
    icon=":material/info:",
)
cards = st.columns(3)
cards[0].html(stat_card("scan", "Pages with extraction", "44 / 49", "5 predicted Unknown go to review"))
cards[1].html(stat_card("extract", "JSON valid", "44 / 44", "against the class schema"))
cards[2].html(stat_card("review", "Sent to review", "30 / 49", "61% of pages"))
st.markdown(
    "Review reasons (a page can have more than one): output cut off 20, predicted Unknown 5, free-form class 5, "
    "extraction empty 4, low confidence 1. Accuracy on all answer-key values was **0.55 per page** and "
    "**0.53 averaged over 16 classes** (39 scored pages; CHART and NUTRITION excluded)."
)
table = pd.DataFrame(PARTIAL_RUN, columns=["Class", "Pages scored", "Accuracy on all values", "Pages cut off"])
st.dataframe(
    table,
    hide_index=True,
    width="stretch",
    column_config={
        "Accuracy on all values": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f")
    },
)
st.caption(
    "With 1 to 6 pages per class, per-class numbers are rough. Many weak classes are the ones cut off at the "
    "token limit (CREDIT_CARD_STATEMENT, SHIFT_SCHEDULE, PAY_IN_SHEET). Coverage, strict accuracy and order-free "
    "recall were not computed for this run."
)
with st.expander("Older check: one validation page per class (16 classes)"):
    st.markdown(
        "Schema coverage **0.92**, strict accuracy **0.51**, order-free recall **0.62**, accuracy on all values "
        "**0.45**, JSON valid 100%. Strong: PATENT, FORM_1040, ACCOUNT_STATEMENT, EQUIPMENT_INSPECTION, "
        "COMMERCIAL_LEASE_AGREEMENT. Weak: CREDIT_CARD_STATEMENT, GLOSSARY, SHIFT_SCHEDULE, SHIPPING_INVOICE, "
        "BANK_CHECK, DELIVERY_NOTE, PETITION_FORM. Per-class numbers are in docs/PROJECT.md."
    )
