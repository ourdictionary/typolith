"""Storage backends: canonical PAGE XML 2019-07-15, SQLite WAL/FTS5 index, and Project manager."""

from .index import ProjectIndex
from .pagexml import PAGE_NS, read_page_xml, write_page_xml
from .processing_log import (
    ProcessingLogEntry,
    append_processing_log,
    make_log_entry,
    processing_log_path,
    read_processing_log,
    summarize_processing_log,
)
from .project import TypolithProject

__all__ = [
    "PAGE_NS",
    "ProcessingLogEntry",
    "ProjectIndex",
    "TypolithProject",
    "append_processing_log",
    "make_log_entry",
    "processing_log_path",
    "read_page_xml",
    "read_processing_log",
    "summarize_processing_log",
    "write_page_xml",
]
