"""Caps on model calls, because the deployed app is public and uses one API key.

Set LEGAL2A_SESSION_CAP and LEGAL2A_DAILY_CAP (environment variable or Cloud secret) to change them.
"""

import datetime
import os
import threading

import streamlit as st

SESSION_CAP = int(os.environ.get("LEGAL2A_SESSION_CAP", "10"))
DAILY_CAP = int(os.environ.get("LEGAL2A_DAILY_CAP", "200"))
MAX_UPLOAD_MB = 10  # keep in step with server.maxUploadSize in .streamlit/config.toml


@st.cache_resource
def _daily() -> dict:
    # shortcut: the counter lives in this process, so a restart resets it; use a database if that matters
    return {"day": None, "count": 0, "lock": threading.Lock()}


def try_reserve() -> str | None:
    """Count one extraction call. Returns None if allowed, else the reason it is not."""
    used = st.session_state.get("extractions", 0)
    if used >= SESSION_CAP:
        return f"Session limit reached ({SESSION_CAP} extractions per visit). Reload the page to start a new session."
    daily = _daily()
    with daily["lock"]:
        today = datetime.date.today()
        if daily["day"] != today:
            daily.update(day=today, count=0)
        if daily["count"] >= DAILY_CAP:
            return "The daily extraction limit for this demo is used up. Try again tomorrow."
        daily["count"] += 1
    st.session_state["extractions"] = used + 1
    return None
