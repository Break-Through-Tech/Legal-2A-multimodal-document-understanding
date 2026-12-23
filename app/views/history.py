"""History: pages reviewed in this browser session. Kept in memory only; nothing is written to disk."""

import pandas as pd
import streamlit as st

st.title("History")
st.caption(
    "Pages reviewed in this session. This list is kept in memory and disappears when you close or reload the tab."
)
history = st.session_state.get("history", [])
if not history:
    st.info("Nothing reviewed yet. Pages you review will be listed here with their status and reasons.")
    if st.button("Review a page", type="primary"):
        st.switch_page("views/review.py")
    st.stop()

frame = pd.DataFrame(history[::-1])
auto = (frame.Status == "AUTO").sum()
first, second, third = st.columns(3)
first.metric("Pages reviewed", len(frame))
second.metric("AUTO", int(auto))
third.metric("Needs review", len(frame) - int(auto))
st.dataframe(
    frame,
    hide_index=True,
    width="stretch",
    column_config={"Confidence": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.2f")},
)
if st.button("Clear history", icon=":material/delete:"):
    st.session_state["history"] = []
    st.session_state["results"] = {}
    st.rerun()
