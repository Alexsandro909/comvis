import streamlit as st

st.set_page_config(page_title="Street Change Detection", layout="wide")
st.navigation([
    st.Page("pages/inspect.py", title="Inspect", default=True),
    st.Page("pages/evaluate.py", title="Evaluate"),
]).run()
