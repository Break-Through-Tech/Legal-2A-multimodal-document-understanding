"""Web app entrypoint: navigation and shared look. Start it with: python -m legal2a app"""

import streamlit as st
from ui import ASSETS, CSS

st.set_page_config(page_title="Legal Document Intake", page_icon=str(ASSETS / "favicon.png"), layout="wide")
st.logo(str(ASSETS / "lockup.png"), icon_image=str(ASSETS / "favicon.png"), size="large")
st.html(CSS)

navigation = st.navigation(
    {
        "WORKSPACE": [
            st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
            st.Page("views/review.py", title="Review", icon=":material/upload_file:"),
            st.Page("views/history.py", title="History", icon=":material/history:"),
        ],
        "QUALITY": [
            st.Page("views/evaluation.py", title="Evaluation", icon=":material/bar_chart:"),
            st.Page("views/about.py", title="About", icon=":material/info:"),
        ],
    }
)
navigation.run()
