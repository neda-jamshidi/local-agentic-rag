"""Streamlit entry point; run with .venv/bin/python -m streamlit run scripts/dashboard.py."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from local_rag.core.observability import configure_logging
from local_rag.ui.app import main

configure_logging(ROOT)

main()
