"""AquaSense AI Streamlit entry point and explicit page navigation."""

import streamlit as st


st.set_page_config(
    page_title="AquaSense AI | Water Intelligence",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page("src/home.py", title="Home Dashboard", icon="🏠", default=True),
    st.Page("pages/1_Water_Prediction.py", title="Water Quality Prediction", icon="💧"),
    st.Page("pages/2_Analytics.py", title="Analytics Dashboard", icon="📊"),
    st.Page("pages/3_Clustering.py", title="Clustering Analysis", icon="🫧"),
    st.Page("pages/4_About.py", title="About the Project", icon="ℹ️"),
]

st.navigation(pages, position="sidebar").run()
