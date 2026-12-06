"""Tests for the standalone EPUB 3.3 exporter."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

from PIL import Image

from typolith.exporters.epub3 import export_epub3, language_for_profile
from typolith.ir.models import ColorSpan, Page, TextLine, TextRegion
from typolith.storage.project import TypolithProject

NS = {
    "x": "http://www.w3.org/1999/xhtml",
    "epub": "http://www.idpf.org/2007/ops",
    "opf": "http://www.idpf.org/2007/opf",
    "dc": "http://purl.org/dc/elements/1.1/",
    "c": "urn:oasis:names:tc:opendocument:xmlns:container",
}
EPUB_TYPE = "{http://www.idpf.org/2007/ops}type"


def _box(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _line(lid: str, order: int, text: str, y: int = 100, styles=None, x0: int = 100, x1: int = 900) -> TextLine:
    return TextLine(
        id=lid,
        reading_order=order,
        polygon=_box(x0, y, x1, y + 30),
        baseline=[(x0, y + 25), (x1, y + 25)],
        text=text,
        styles=styles or [],
    )


def _region(rid: str, order: int, rtype: str, lines: list[TextLine]) -> TextRegion:
    return TextRegion(id=rid, reading_order=order, region_type=rtype, lines=lines)


def _project(tmp_path: Path, pages: list[list[TextRegion]], profile: str = "cu-synodal") -> TypolithProject:
    proj = TypolithProject.create_project(tmp_path / "book", name="Тест Book", script_profile=profile)
    for i, regions in enumerate(pages):
        pid = f"p{i + 1:03d}"
        Image.new("RGB", (1000, 1200), (255, 255, 255)).save(proj.pages_dir / f"{pid}.png")
        proj.save_page(
            Page(id=pid, index=i, image_filename=f"{pid}.png", width=1000, height=1200, regions=regions)
        )
    return proj


def _read(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as zf:
        return {n: zf.read(n) for n in zf.namelist()}


def _chapters(files: dict[str, bytes]) -> list[str]:
    return [n for n in sorted(files) if re.fullmatch(r"OEBPS/chap_\d{3}\.xhtml", n)]


def _parse_all(files: dict[str, bytes]) -> dict[str, ET.Element]:
    return {n: ET.fromstring(d) for n, d in files.items() if n.endswith((".xml", ".opf", ".xhtml"))}


def _text(files: dict[str, bytes], name: str) -> str:
    return files[name].decode("utf-8")


def _basic_pages() -> list[list[TextRegion]]:
    return [
        [
            _region("h1", 0, "heading", [_line("hl", 0, "Глава первая")]),
            _region(
                "r1",
                1,
                "paragraph",
                [
                    _line(
                        "l1",
                        0,
                        "Въ началѣ бѣ Слово красное и курсивъ",
                        y=200,
                        styles=[
                            ColorSpan(offset=0, length=6, color="#B22222", kind="rubric"),
                            ColorSpan(offset=3, length=8, color="#000000", kind="bold"),
                            ColorSpan(offset=28, length=7, color="#000000", kind="italic"),
                        ],
                    )
                ],
            ),
            _region("pn", 2, "page-number", [_line("pnl", 0, "7", y=1100)]),
        ],
        [
            _region("h2", 0, "heading", [_line("hl2", 0, "Глава вторая")]),
            _region("r2", 1, "paragraph", [_line("l2", 0, "Второй абзацъ.", y=200)]),
        ],
    ]


def test_zip_layout_mimetype_and_wellformedness(tmp_path: Path) -> None:
    proj = _project(tmp_path, _basic_pages())
    out = tmp_path / "out" / "book.epub"
    info = export_epub3(proj, out)
    with zipfile.ZipFile(out) as zf:
        first = zf.infolist()[0]
        assert first.filename == "mimetype"
        assert first.compress_type == zipfile.ZIP_STORED
        assert zf.read("mimetype") == b"application/epub+zip"
        assert first.extra == b""
    files = _read(out)
    for required in (
        "META-INF/container.xml",
        "OEBPS/content.opf",
        "OEBPS/nav.xhtml",
        "OEBPS/styles/book.css",
        "OEBPS/chap_001.xhtml",
        "OEBPS/chap_002.xhtml",
    ):
        assert required in files
    parsed = _parse_all(files)
    assert len(parsed) >= 5
    rootfile = parsed["META-INF/container.xml"].find(".//c:rootfile", NS)
    assert rootfile is not None and rootfile.get("full-path") == "OEBPS/content.opf"
    assert info["pages"] == 2 and info["chapters"] == 2
    assert info["bytes"] == out.stat().st_size
    assert info["language"] == "cu"


def test_opf_metadata_manifest_and_spine(tmp_path: Path) -> None:
    proj = _project(tmp_path, _basic_pages())
    out = tmp_path / "b.epub"
    export_epub3(proj, out)
    files = _read(out)
    opf = ET.fromstring(files["OEBPS/content.opf"])
    assert opf.get("version") == "3.0"
    assert opf.find(".//dc:title", NS).text == "Тест Book"
    assert opf.find(".//dc:language", NS).text == "cu"
    ident = opf.find(".//dc:identifier", NS)
    assert ident.get("id") == opf.get("unique-identifier")
    assert ident.text.startswith("urn:uuid:")
    modified = [m for m in opf.findall(".//opf:meta", NS) if m.get("property") == "dcterms:modified"]
    assert modified and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", modified[0].text)
    items = {i.get("id"): i for i in opf.findall(".//opf:item", NS)}
    navs = [i for i in items.values() if "nav" in (i.get("properties") or "").split()]
    assert len(navs) == 1 and navs[0].get("href") == "nav.xhtml"
    refs = [r.get("idref") for r in opf.findall(".//opf:itemref", NS)]
    assert refs == ["chap_001", "chap_002"]
    for item in items.values():
        assert "OEBPS/" + item.get("href") in files


def test_nav_toc_and_page_list(tmp_path: Path) -> None:
    proj = _project(tmp_path, _basic_pages())
    out = tmp_path / "b.epub"
    info = export_epub3(proj, out)
    files = _read(out)
    nav = ET.fromstring(files["OEBPS/nav.xhtml"])
    navs = {n.get(EPUB_TYPE): n for n in nav.iter("{%s}nav" % NS["x"])}
    assert {"toc", "page-list"} <= set(navs)
    toc_links = [(a.get("href"), a.text) for a in navs["toc"].iter("{%s}a" % NS["x"])]
    assert toc_links == [("chap_001.xhtml", "Глава первая"), ("chap_002.xhtml", "Глава вторая")]
    pl = [(a.get("href"), a.text) for a in navs["page-list"].iter("{%s}a" % NS["x"])]
    assert len(pl) == 2 == info["pagebreaks"]
    assert pl[0] == ("chap_001.xhtml#page-p001", "7")  # label from page-number region
    assert pl[1] == ("chap_002.xhtml#page-p002", "2")  # ordinal fallback
    for href, _label in pl:
        fname, frag = href.split("#")
        root = ET.fromstring(files["OEBPS/" + fname])
        spans = [s for s in root.iter("{%s}span" % NS["x"]) if s.get(EPUB_TYPE) == "pagebreak"]
        assert any(s.get("id") == frag and s.get("title") for s in spans)


def test_no_pagebreaks(tmp_path: Path) -> None:
    proj = _project(tmp_path, _basic_pages())
    out = tmp_path / "b.epub"
    info = export_epub3(proj, out, include_pagebreaks=False)
    files = _read(out)
    assert "pagebreak" not in _text(files, "OEBPS/chap_001.xhtml")
    assert "page-list" not in _text(files, "OEBPS/nav.xhtml")
    assert info["pagebreaks"] == 0
    _parse_all(files)


def test_inline_spans_overlap_nest_cleanly(tmp_path: Path) -> None:
    proj = _project(tmp_path, _basic_pages())
    out = tmp_path / "b.epub"
    export_epub3(proj, out)
    files = _read(out)
    root = ET.fromstring(files["OEBPS/chap_001.xhtml"])  # well-formed => no overlapping tags
    body = _text(files, "OEBPS/chap_001.xhtml")
    assert '<span class="rubric">Въ ' in body
    assert 'class="rubric bold"' in body  # overlap region carries both classes
    assert 'class="bold"' in body
    assert 'class="italic"' in body
    classes = {s.get("class") for s in root.iter("{%s}span" % NS["x"])}
    assert {"rubric", "rubric bold", "bold", "italic"} <= classes
    css = _text(files, "OEBPS/styles/book.css")
    for sel in (".rubric", "#b02a20", ".bold", ".italic", ".spaced", ".superscript", ".marginalia", ".footnote", ".table"):
        assert sel in css


def test_superscript_spaced_and_script_spans(tmp_path: Path) -> None:
    line = _line(
        "a",
        0,
        "Слово H2O разряд Ελλάς Latin",
        styles=[
            ColorSpan(offset=7, length=1, kind="superscript"),
            ColorSpan(offset=10, length=6, kind="spaced"),
            ColorSpan(offset=17, length=5, kind="greek"),
            ColorSpan(offset=0, length=5, kind="cs"),
        ],
    )
    proj = _project(tmp_path, [[_region("r", 0, "paragraph", [line])]])
    out = tmp_path / "b.epub"
    export_epub3(proj, out, dehyphenate=False)
    files = _read(out)
    body = _text(files, "OEBPS/chap_001.xhtml")
    assert '<span class="superscript">2</span>' in body
    assert 'class="spaced"' in body
    assert 'class="greek" lang="el"' in body
    assert 'class="cs" lang="cu"' in body
    _parse_all(files)


def test_church_slavonic_and_prereform_utf8(tmp_path: Path) -> None:
    text = "Бг҃ъ ѿ нб҃сє ѣ ѳ ѵ і҆ ꙋ҆ Ꙗ҆ ҄ ꙩ"
    proj = _project(tmp_path, [[_region("r", 0, "paragraph", [_line("a", 0, text)])]], profile="cu-synodal")
    out = tmp_path / "b.epub"
    export_epub3(proj, out, dehyphenate=False)
    files = _read(out)
    raw = files["OEBPS/chap_001.xhtml"].decode("utf-8")
    assert text.split()[0] in raw and "ѣ" in raw and "ѳ" in raw
    root = ET.fromstring(files["OEBPS/chap_001.xhtml"])
    joined = "".join(root.itertext())
    assert "ѿ нб҃сє" in joined
    assert root.get("lang") == "cu"


def test_xml_special_characters_escaped(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "sp", name='A <b> & "q"', script_profile="pre-1918")
    Image.new("RGB", (1000, 1200), "white").save(proj.pages_dir / "p001.png")
    proj.save_page(
        Page(
            id="p001",
            index=0,
            image_filename="p001.png",
            width=1000,
            height=1200,
            regions=[
                _region("h", 0, "heading", [_line("h1", 0, "<Title> & \"Q\"")]),
                _region(
                    "r",
                    1,
                    "paragraph",
                    [_line("a", 0, "if a<b && c>d then \"x\" & 'y'", styles=[ColorSpan(offset=3, length=3, kind="bold")])],
                ),
            ],
        )
    )
    out = tmp_path / "b.epub"
    export_epub3(proj, out)
    files = _read(out)
    parsed = _parse_all(files)
    assert "&lt;Title&gt;" in _text(files, "OEBPS/chap_001.xhtml")
    assert "a<b" not in _text(files, "OEBPS/chap_001.xhtml")
    text = "".join(parsed["OEBPS/chap_001.xhtml"].itertext())
    assert "a<b && c>d" in text
    opf = parsed["OEBPS/content.opf"]
    assert opf.find(".//dc:title", NS).text == 'A <b> & "q"'
    assert opf.find(".//dc:language", NS).text == "ru"


def test_control_characters_are_neutralised() -> None:
    from typolith.exporters.epub3 import _render_text

    out = _render_text("a\x01b\x0bc\ufffe", [ColorSpan(offset=2, length=2, kind="bold")])
    assert out == 'a <span class="bold">b </span>c '
    ET.fromstring(f"<r xmlns:epub='x'>{out}</r>")


def test_footnotes_and_marginalia_linked(tmp_path: Path) -> None:
    pages = [
        [
            _region(
                "r1",
                0,
                "paragraph",
                [_line("l1", 0, "Начало повѣсти¹ и конецъ.", y=200), _line("l2", 1, "Вторая строка текста.", y=240)],
            ),
            _region("m1", 1, "marginalia", [_line("ml", 0, "Помѣта слѣва", y=200, x0=20, x1=90)]),
            _region("f1", 2, "footnote", [_line("fl", 0, "1) Первая сноска.", y=1000)]),
        ]
    ]
    proj = _project(tmp_path, pages, profile="pre-1918")
    out = tmp_path / "b.epub"
    info = export_epub3(proj, out)
    files = _read(out)
    root = ET.fromstring(files["OEBPS/chap_001.xhtml"])
    body = _text(files, "OEBPS/chap_001.xhtml")
    assert info["footnotes"] == 1 and info["marginalia"] == 1
    asides = {a.get(EPUB_TYPE): a for a in root.iter("{%s}aside" % NS["x"])}
    assert {"footnote", "annotation"} <= set(asides)
    assert "Первая сноска" in "".join(asides["footnote"].itertext())
    noterefs = [a for a in root.iter("{%s}a" % NS["x"]) if a.get(EPUB_TYPE) == "noteref"]
    assert len(noterefs) == 1
    assert noterefs[0].get("href") == "chap_001.xhtml#" + asides["footnote"].get("id")
    ids = {e.get("id") for e in root.iter() if e.get("id")}
    backlinks = [a.get("href") for a in root.iter("{%s}a" % NS["x"]) if a.get(EPUB_TYPE) == "backlink"]
    assert backlinks
    for h in backlinks:
        assert h.split("#")[1] in ids
    assert "\x00" not in body
    assert "Помѣта слѣва" in "".join(asides["annotation"].itertext())


def test_tables_rendered(tmp_path: Path) -> None:
    table = _region(
        "t",
        1,
        "table",
        [
            _line("a", 0, "Годъ\tПасха", y=100, x0=10, x1=300),
            _line("b", 1, "1883\t<5>", y=140, x0=10, x1=300),
        ],
    )
    proj = _project(tmp_path, [[_region("p", 0, "paragraph", [_line("x", 0, "До таблицы")]), table]])
    out = tmp_path / "b.epub"
    info = export_epub3(proj, out)
    files = _read(out)
    root = ET.fromstring(files["OEBPS/chap_001.xhtml"])
    tbl = next(root.iter("{%s}table" % NS["x"]))
    assert tbl.get("class") == "table"
    ths = [th.text for th in tbl.iter("{%s}th" % NS["x"])]
    tds = [td.text for td in tbl.iter("{%s}td" % NS["x"])]
    assert ths == ["Годъ", "Пасха"] and tds == ["1883", "<5>"]
    assert info["tables"] == 1


def test_dehyphenate_toggle(tmp_path: Path) -> None:
    lines = [_line("a", 0, "Слово перенесе-", y=100), _line("b", 1, "ние конецъ.", y=140)]
    proj = _project(tmp_path, [[_region("r", 0, "paragraph", lines)]], profile="pre-1918")
    on, off = tmp_path / "on.epub", tmp_path / "off.epub"
    export_epub3(proj, on, dehyphenate=True)
    export_epub3(proj, off, dehyphenate=False)
    assert "перенесение" in _text(_read(on), "OEBPS/chap_001.xhtml")
    assert "перенесе- ние" in _text(_read(off), "OEBPS/chap_001.xhtml")


def test_fallback_chapter_split_without_headings(tmp_path: Path) -> None:
    pages = [[_region("r", 0, "paragraph", [_line("a", 0, f"Страница {i}")])] for i in range(45)]
    proj = _project(tmp_path, pages)
    out = tmp_path / "b.epub"
    info = export_epub3(proj, out)
    files = _read(out)
    assert info["chapters"] == 3  # 20 + 20 + 5
    assert len(_chapters(files)) == 3
    _parse_all(files)


def test_font_embedding_toggle(tmp_path: Path) -> None:
    proj = _project(tmp_path, _basic_pages())
    with_font, without = tmp_path / "f.epub", tmp_path / "n.epub"
    i1 = export_epub3(proj, with_font, embed_fonts=True)
    i2 = export_epub3(proj, without, embed_fonts=False)
    f1, f2 = _read(with_font), _read(without)
    assert i2["font_embedded"] is False
    assert not any(n.startswith("OEBPS/fonts/") for n in f2)
    assert "@font-face" not in _text(f2, "OEBPS/styles/book.css")
    if i1["font_embedded"]:
        assert "OEBPS/fonts/PonomarUnicode.ttf" in f1
        assert "@font-face" in _text(f1, "OEBPS/styles/book.css")
        assert b"font/ttf" in f1["OEBPS/content.opf"]


def test_dictionary_mode(tmp_path: Path) -> None:
    pages = [
        [
            _region(
                "r_main",
                0,
                "paragraph",
                [
                    _line("l1", 0, "Безодня наз. Тое, што і бездна (Каліст, I, 52б).", y=100, x0=180),
                    _line("l2", 1, "Безотволочный, безодволочный прым. Неадкладны", y=140, x0=180),
                    _line("l3", 2, "Безпаметне гл. безпамятне", y=180, x0=140),
                    _line("l4", 3, "БЛАГОДАТЬ, и, с. ж. 1. Даръ свыше, милость", y=220, x0=180),
                ],
            )
        ],
        [_region("r_p2", 0, "paragraph", [_line("m1", 0, "2. Церк. Благословенье и успѣхъ.", y=100, x0=140)])],
    ]
    proj = _project(tmp_path, pages, profile="pre-1918")
    out = tmp_path / "d.epub"
    info = export_epub3(proj, out, dictionary_mode=True)
    files = _read(out)
    parsed = _parse_all(files)
    assert info["entries"] >= 1
    root = parsed["OEBPS/chap_001.xhtml"]
    entries = [a for a in root.iter("{%s}article" % NS["x"]) if a.get("class") == "entry"]
    assert len(entries) == info["entries"]
    heads = [h for a in entries for h in a.iter("{%s}h2" % NS["x"]) if h.get("class") == "headword"]
    assert heads and all((h.text or "").strip() for h in heads)
    assert info["pagebreaks"] == 2


def test_empty_project(tmp_path: Path) -> None:
    proj = TypolithProject.create_project(tmp_path / "empty", name="Пустая & <книга>", script_profile="cu-synodal")
    out = tmp_path / "e.epub"
    info = export_epub3(proj, out)
    files = _read(out)
    parsed = _parse_all(files)
    assert info["pages"] == 0 and info["chapters"] == 1 and info["pagebreaks"] == 0
    assert zipfile.ZipFile(out).infolist()[0].filename == "mimetype"
    nav = parsed["OEBPS/nav.xhtml"]
    assert any(n.get(EPUB_TYPE) == "toc" for n in nav.iter("{%s}nav" % NS["x"]))
    assert "page-list" not in _text(files, "OEBPS/nav.xhtml")


def test_page_subset_and_language_map(tmp_path: Path) -> None:
    proj = _project(tmp_path, _basic_pages())
    out = tmp_path / "s.epub"
    info = export_epub3(proj, out, page_ids=["p002"])
    assert info["pages"] == 1 and info["chapters"] == 1
    body = _text(_read(out), "OEBPS/chap_001.xhtml")
    assert "Глава вторая" in body and "Глава первая" not in body
    assert language_for_profile("cu-synodal") == "cu"
    assert language_for_profile("pre-1918") == "ru"
    assert language_for_profile("belarusian-hist") == "be"
    assert language_for_profile("greek") == "el"
    assert language_for_profile("latin") == "la"
