"""Local PDF/DOCX extraction and shared provenance-preserving chunking."""

from .extract import PARSER_CONFIG_ID, extract_document
from .chunk import chunk_document

__all__ = ["PARSER_CONFIG_ID", "extract_document", "chunk_document"]
