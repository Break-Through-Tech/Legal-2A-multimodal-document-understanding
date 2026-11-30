"""streamlit run app.py  -- upload a scan -> type, confidence, auto/review badge, extracted fields."""
import json
from pathlib import Path
import streamlit as st
from PIL import Image
from legal2a.pipeline import predict, review_reasons, freeform_classes
from legal2a.extract import extract, short_error

MAX_WAIT = 60   # seconds the page will wait on a rate limit before giving up

st.title("Document intake")
f = st.file_uploader("Scanned document", type=["png", "jpg", "jpeg", "tif", "tiff"])
if f:
    img = Image.open(f); p = predict(img)
    left, right = st.columns(2); left.image(img, use_container_width=True)
    angle = "n/a" if p["type"] == "Unknown" else f"{p['angle']}°"   # for Unknown all 4 rotations score about the same
    right.subheader(p["type"]); right.write(f"confidence {p['confidence']:.2f} · rotation {angle}")
    status = right.empty()   # filled once, after extraction, so there is ONE final status
    e = failure = None
    if p["type"] == "Unknown": right.info("Out of scope: no extraction.")
    else:
        try:
            with st.spinner("Extracting..."):
                e = extract(img, json.loads(Path(f"schemas/{p['type']}.json").read_text()), max_wait=MAX_WAIT)
        except Exception as ex:
            failure = short_error(ex)
    if e:
        if p["type"] in freeform_classes(): right.markdown("**Unreliable extraction:** this document type has no fixed structure.")
        right.write(f"JSON valid ✅ · filled {e['filled']:.0%}" if e["valid"] else f"JSON invalid ❌ {e['errors'][:1]}"); right.json(e["data"])
    reasons = review_reasons(p, e) + ([failure] if failure else [])
    if reasons: status.error("NEEDS REVIEW\n\n" + "\n".join(f"- {r}" for r in reasons))
    else: status.success("AUTO")
