"""Web app: upload a scanned page -> type, confidence, AUTO or NEEDS REVIEW, extracted fields.

Start it with: python -m legal2a app
"""

import streamlit as st
from PIL import Image

from legal2a import config
from legal2a.data import load_schema
from legal2a.extract import extract, short_error
from legal2a.pipeline import predict
from legal2a.review import freeform_classes, review_reasons

st.title("Document intake")
upload = st.file_uploader("Scanned document", type=["png", "jpg", "jpeg", "tif", "tiff"])
if upload:
    image = Image.open(upload)
    try:
        prediction = predict(image)
        freeform = freeform_classes()
    except config.SetupError as error:
        st.error(str(error))
        st.stop()
    document_type = prediction["type"]
    left, right = st.columns(2)
    left.image(image, width="stretch")
    # for Unknown all 4 rotations score about the same, so the angle means nothing
    angle = "n/a" if document_type == "Unknown" else f"{prediction['angle']}°"
    right.subheader(document_type)
    right.write(f"confidence {prediction['confidence']:.2f} · rotation {angle}")
    status = right.empty()  # filled once, after extraction, so there is ONE final status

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
            right.write(f"JSON valid ✅ · filled {extraction['filled']:.0%}")
        else:
            right.write(f"JSON invalid ❌ {extraction['errors'][:1]}")
        right.json(extraction["data"])

    reasons = review_reasons(prediction, extraction) + ([failure] if failure else [])
    if reasons:
        status.error("NEEDS REVIEW\n\n" + "\n".join(f"- {reason}" for reason in reasons))
    else:
        status.success("AUTO")
