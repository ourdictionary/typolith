"""Storage backends: canonical PAGE XML 2019-07-15, SQLite WAL/FTS5 index, and Project manager."""

from .index import ProjectIndex
from .pagexml import PAGE_NS, read_page_xml, write_page_xml
from .project import TypolithProject

__all__ = [
    "PAGE_NS",
    "ProjectIndex",
    "TypolithProject",
    "read_page_xml",
    "write_page_xml",
]
