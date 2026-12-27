"""Shared AquaSense page styling and safety notice."""

from pathlib import Path

import streamlit as st


DISCLAIMER = (
    "Machine learning predictions are not a substitute for certified laboratory water testing or "
    "regulatory drinking-water quality standards. Never rely solely on this model to decide whether water is safe to drink."
)


def apply_styles():
    css_path = Path(__file__).resolve().parents[1] / "assets" / "style.css"
    if css_path.is_file():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def page_intro(eyebrow, title, subtitle):
    st.markdown(
        f'<div class="page-heading"><div class="eyebrow">{eyebrow}</div>'
        f"<h1>{title}</h1><p>{subtitle}</p></div>",
        unsafe_allow_html=True,
    )


def show_disclaimer():
    st.markdown(f'<div class="safety-note">⚠️ <strong>Important:</strong> {DISCLAIMER}</div>', unsafe_allow_html=True)
