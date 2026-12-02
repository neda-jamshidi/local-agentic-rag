"""Keep document-controlled labels literal in Streamlit Markdown widgets."""
import re


def literal_label(value):
    # In particular, an uploaded title/heading must not become a remote image
    # request. Source bodies continue to use st.text; static UI markup is intact.
    return re.sub(r"([\\`*_\[\]()!<>])", r"\\\1", str(value))
