"""Review: upload or pick a page, see its type, confidence, review decision and extracted fields."""

import json
import time

import limits
import pandas as pd
import streamlit as st
from PIL import Image
from ui import (
    confidence_bar,
    dropzone_html,
    field_tables,
    fields_html,
    flatten,
    preview_html,
    sample_label,
    samples,
    steps_html,
    thumbnails_css,
)

from legal2a import config
from legal2a.data import load_schema
from legal2a.extract import extract, short_error
from legal2a.pipeline import predict
from legal2a.review import freeform_classes, review_reasons


@st.cache_resource(show_spinner="Loading the models (first page only)...")
def load_models() -> None:
    from legal2a import embed, pipeline

    pipeline._classifier()  # first, so a missing classifier is reported before the large model loads
    embed._load()


def review_page(image: Image.Image, progress) -> dict:
    """Classify, extract and apply the review rules. `progress(step, skipped)` is called as each step starts."""
    progress(0)
    load_models()
    progress(1)
    prediction = predict(image)
    freeform = freeform_classes()
    document_type = prediction["type"]
    extraction = failure = None
    if document_type == "Unknown":
        progress(3, (2,))
    else:
        progress(2)
        failure = limits.try_reserve()
        if not failure:
            try:
                extraction = extract(image, load_schema(document_type), max_wait=config.APP_MAX_WAIT)
            except Exception as error:
                failure = short_error(error)
        progress(3)
    reasons = review_reasons(prediction, extraction) + ([failure] if failure else [])
    return dict(prediction=prediction, extraction=extraction, reasons=reasons, freeform=document_type in freeform)


def show_result(image: Image.Image, result: dict) -> None:
    prediction, extraction = result["prediction"], result["extraction"]
    document_type = prediction["type"]
    unknown = document_type == "Unknown"
    # for Unknown all 4 rotations score about the same, so the angle means nothing
    angle = "n/a" if unknown else f"{prediction['angle']}°"
    left, right = st.columns([5, 6], gap="large")  # side by side on wide screens, stacked on phones
    with left:
        st.image(image if unknown else image.rotate(prediction["angle"], expand=True), width="stretch")
        if not unknown and prediction["angle"]:
            st.caption(f"Turned {prediction['angle']}° so it reads upright.")
    with right:
        st.subheader(document_type)
        st.html(confidence_bar(prediction["confidence"], config.THRESHOLD))
        st.caption(f"confidence {prediction['confidence']:.2f} · rotation {angle}")
        with st.container(key="banner"):
            if result["reasons"]:
                st.error("NEEDS REVIEW\n\n" + "\n".join(f"- {reason}" for reason in result["reasons"]))
            else:
                st.success("AUTO")
        st.caption("AUTO does not mean the values are correct. It means none of the review checks fired.")
        if unknown:
            st.info("Out of scope: no extraction.")
        if extraction:
            if result["freeform"]:
                st.markdown("**Unreliable extraction:** this document type has no fixed structure.")
            if extraction["valid"]:
                st.write(f":material/check_circle: JSON valid · filled {extraction['filled']:.0%}")
            else:
                st.write(f":material/cancel: JSON invalid {extraction['errors'][:1]}")
            st.subheader("Extracted fields")
            st.html(fields_html(*field_tables(extraction["data"])))
            with st.expander("Raw JSON"):
                st.json(extraction["data"], expanded=2)
            csv = pd.DataFrame(flatten(extraction["data"]), columns=["field", "value"]).to_csv(index=False)
            json_column, csv_column = st.columns(2)
            json_column.download_button(
                "Download JSON", json.dumps(extraction["data"], indent=2), f"{document_type}.json", "application/json"
            )
            csv_column.download_button("Download CSV", csv, f"{document_type}.csv", "text/csv")


st.title("Review a page")
st.caption("Upload one scanned page to get its type, confidence, extracted fields and a review decision.")
st.warning(
    "Uploaded pages are sent to a third-party model service (Groq) for extraction. "
    "Do not upload confidential or personal documents.",
    icon=":material/shield:",
)
loaded = bool(st.session_state.get("page_upload") or st.session_state.get("sample"))
with st.container(key="uploader"):
    st.html(dropzone_html(loaded))
    upload = st.file_uploader(
        "Scanned page", type=["png", "jpg", "jpeg", "tif", "tiff"], key="page_upload", label_visibility="collapsed"
    )
pages = {path.name: path for path in samples()}
if pages and not upload:
    st.html(thumbnails_css(tuple(str(path) for path in pages.values())))
    # once a sample is loaded the thumbnails fold away, so the result gets the space
    with st.expander("Other sample pages") if loaded else st.container():
        if not loaded:
            st.caption("Or try a sample page")
        with st.container(key="thumbs", horizontal=True, gap="small"):
            for name, path in pages.items():
                st.button(
                    sample_label(path),
                    key=f"thumb_{path.stem}",
                    type="primary" if st.session_state.get("sample") == name else "secondary",
                    on_click=st.session_state.__setitem__,
                    args=("sample", name),
                )

source = (("upload", upload.name, upload.size, upload) if upload else None) or (
    ("sample", st.session_state.get("sample"), 0, pages.get(st.session_state.get("sample"))) if pages else None
)
if not source or not source[3]:
    st.info("Add a page above to start. The result shows its type, a review decision and the extracted fields.")
    st.stop()

kind, name, size, file = source
if size > limits.MAX_UPLOAD_MB * 1024 * 1024:
    st.error(f"That file is larger than {limits.MAX_UPLOAD_MB} MB.")
    st.stop()
try:
    image = Image.open(file)
    image.load()
except Exception:
    st.error("That file could not be read as an image. Try a PNG, JPEG or TIFF.")
    st.stop()

key = (kind, name, size)
results = st.session_state.setdefault("results", {})
# Always created, in the same place, so the results below keep their position (and do not replay their animation)
working = st.empty()
if key not in results:  # a rerun (a download click, a tab change) must not call the model again
    with working.container():
        preview, stepper = st.columns(2, gap="large")
        preview.html(preview_html(image))
        steps = stepper.empty()

    def progress(step, skipped=()):
        steps.html(steps_html(step, skipped))

    try:
        results[key] = review_page(image, progress)
    except config.SetupError as error:
        working.empty()
        st.error(str(error))
        st.stop()
    working.empty()
    for old in list(results)[:-5]:
        del results[old]
    prediction = results[key]["prediction"]
    st.session_state.setdefault("history", []).append(
        {
            "Time": time.strftime("%H:%M:%S"),
            "Page": name,
            "Type": prediction["type"],
            "Confidence": round(prediction["confidence"], 2),
            "Status": "NEEDS REVIEW" if results[key]["reasons"] else "AUTO",
            "Reasons": "; ".join(results[key]["reasons"]),
        }
    )
show_result(image, results[key])
