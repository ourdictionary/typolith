"""Standalone offline interactive HTML+scan reader ZIP exporter."""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PIL import Image

from typolith.ir.models import ColorSpan
from typolith.proofread.links import link_page_notes
from typolith.proofread.structure import build_book_vocabulary, build_dehyphenated_book
from typolith.proofread.tables import extract_page_tables

from ._text import filter_spans_for_profile, normalize_text_and_spans

if TYPE_CHECKING:
    from typolith.storage.project import TypolithProject


def _collect_reader_fonts() -> list[tuple[str, bytes]]:
    """Collect bundled web fonts for offline HTML Reader ZIP export."""
    roots = [
        Path(__file__).resolve().parents[1] / "static" / "fonts",
        Path(__file__).resolve().parents[3] / "frontend" / "public" / "fonts",
    ]
    for root in roots:
        if not root.is_dir():
            continue
        found: list[tuple[str, bytes]] = []
        ponomar = root / "PonomarUnicode.woff2"
        if ponomar.is_file():
            found.append(("fonts/PonomarUnicode.woff2", ponomar.read_bytes()))
        noto = root / "NotoSerif-Regular.woff"
        if noto.is_file():
            found.append(("fonts/NotoSerif-Regular.woff", noto.read_bytes()))
        noto_it = root / "NotoSerif-Italic.woff"
        if noto_it.is_file():
            found.append(("fonts/NotoSerif-Italic.woff", noto_it.read_bytes()))
        gentium_dir = root / "gentium-plus"
        if gentium_dir.is_dir():
            for wf in sorted(gentium_dir.glob("*.woff2")):
                found.append((f"fonts/gentium-plus/{wf.name}", wf.read_bytes()))
        if found:
            return found
    return []


_READER_INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Typolith Offline Reader</title>
<style>
  @font-face {
    font-family: "Noto Serif";
    src: url("fonts/NotoSerif-Regular.woff") format("woff");
    font-weight: 400 700;
    font-style: normal;
    font-display: swap;
  }
  @font-face {
    font-family: "Noto Serif";
    src: url("fonts/NotoSerif-Italic.woff") format("woff");
    font-weight: 400 700;
    font-style: italic;
    font-display: swap;
  }
  @font-face {
    font-family: "Ponomar Unicode";
    src: url("fonts/PonomarUnicode.woff2") format("woff2");
    font-weight: 400 700;
    font-style: normal;
    font-display: swap;
  }
  @font-face {
    font-family: "Ponomar Marks";
    src: url("fonts/PonomarUnicode.woff2") format("woff2");
    font-weight: 400 700;
    font-style: normal;
    font-display: swap;
    unicode-range: U+030F, U+0311, U+033E, U+0460-0461, U+0464-0471, U+0476-0489, U+1C80-1C8F, U+2DE0-2DFF, U+A640-A69F, U+FE2E-FE2F, U+1F540-1F544;
  }
  @font-face {
    font-family: "Gentium Plus";
    src: url("fonts/gentium-plus/gentium-plus-normal-400-greek.woff2") format("woff2");
    font-weight: 400;
    font-style: normal;
    font-display: swap;
    unicode-range: U+0370-0377, U+037A-037F, U+0384-038A, U+038C, U+038E-03A1, U+03A3-03FF;
  }
  @font-face {
    font-family: "Gentium Plus";
    src: url("fonts/gentium-plus/gentium-plus-normal-400-greek-ext.woff2") format("woff2");
    font-weight: 400;
    font-style: normal;
    font-display: swap;
    unicode-range: U+1F00-1FFF;
  }
  @font-face {
    font-family: "Gentium Plus";
    src: url("fonts/gentium-plus/gentium-plus-normal-700-greek.woff2") format("woff2");
    font-weight: 700;
    font-style: normal;
    font-display: swap;
    unicode-range: U+0370-0377, U+037A-037F, U+0384-038A, U+038C, U+038E-03A1, U+03A3-03FF;
  }
  @font-face {
    font-family: "Gentium Plus";
    src: url("fonts/gentium-plus/gentium-plus-normal-700-greek-ext.woff2") format("woff2");
    font-weight: 700;
    font-style: normal;
    font-display: swap;
    unicode-range: U+1F00-1FFF;
  }
  @font-face {
    font-family: "Gentium Plus";
    src: url("fonts/gentium-plus/gentium-plus-italic-400-greek.woff2") format("woff2");
    font-weight: 400;
    font-style: italic;
    font-display: swap;
    unicode-range: U+0370-0377, U+037A-037F, U+0384-038A, U+038C, U+038E-03A1, U+03A3-03FF;
  }
  @font-face {
    font-family: "Gentium Plus";
    src: url("fonts/gentium-plus/gentium-plus-italic-400-greek-ext.woff2") format("woff2");
    font-weight: 400;
    font-style: italic;
    font-display: swap;
    unicode-range: U+1F00-1FFF;
  }
  :root {
    --bg: #f6f3ec;
    --panel: #fffdf8;
    --ink: #1f1b16;
    --muted: #6c645a;
    --border: #dfd6c7;
    --accent: #8b261d;
    --accent-soft: rgba(139, 38, 29, 0.14);
    --box: rgba(139, 38, 29, 0.38);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: "Gentium Plus", "Noto Serif", "Ponomar Marks", "Georgia", "Times New Roman", "Lucida Grande", "Ponomar Unicode", serif;
    display: flex;
    flex-direction: column;
    height: 100vh;
    overflow: hidden;
  }
  header {
    display: flex;
    flex-wrap: nowrap;
    align-items: center;
    gap: 6px;
    padding: 8px 12px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    font-family: system-ui, -apple-system, sans-serif;
    font-size: 13px;
  }
  .brand { font-weight: 700; margin-right: 4px; color: var(--accent); white-space: nowrap; }
  button, select, input[type="search"] {
    font: inherit;
    border: 1px solid var(--border);
    background: #fff;
    color: var(--ink);
    border-radius: 6px;
    padding: 4px 8px;
    white-space: nowrap;
  }
  button { cursor: pointer; }
  button.active {
    background: var(--accent);
    color: #fff;
    border-color: var(--accent);
  }
  .search-wrap { position: relative; margin-left: auto; min-width: 170px; max-width: 240px; flex: 1 1 170px; }
  .search-wrap input { width: 100%; }
  .search-results {
    position: absolute;
    top: calc(100% + 4px);
    right: 0;
    width: 380px;
    max-width: 90vw;
    max-height: 360px;
    overflow: auto;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.12);
    z-index: 40;
    display: none;
  }
  .search-results.open { display: block; }
  .search-hit {
    display: block;
    width: 100%;
    text-align: left;
    border: 0;
    border-bottom: 1px solid var(--border);
    border-radius: 0;
    padding: 8px 10px;
    background: transparent;
  }
  .search-hit:hover { background: var(--accent-soft); }
  .search-meta { font-size: 11px; color: var(--muted); }
  main {
    flex: 1;
    min-height: 0;
    display: grid;
    grid-template-columns: 1fr 1fr;
  }
  main.overview { display: block; overflow: auto; padding: 16px; }
  .scan-pane, .text-pane {
    overflow: auto;
    padding: 14px;
    min-height: 0;
  }
  .scan-pane { border-right: 1px solid var(--border); background: #eae4d8; text-align: center; }
  .scan-stage { position: relative; display: inline-block; transform-origin: top center; }
  .scan-stage img { display: block; max-width: 100%; height: auto; user-select: none; }
  .scan-stage svg { position: absolute; inset: 0; width: 100%; height: 100%; }
  .scan-stage svg.hidden { display: none; }
  .line-poly {
    fill: transparent;
    stroke: var(--box);
    stroke-width: 2;
    cursor: pointer;
    transition: fill 0.12s, stroke 0.12s;
  }
  .line-poly:hover, .line-poly.active {
    fill: var(--accent-soft);
    stroke: var(--accent);
    stroke-width: 3;
  }
  .text-line {
    padding: 4px 8px;
    border-radius: 5px;
    cursor: pointer;
    line-height: 1.55;
    font-size: 17px;
  }
  .text-line:hover, .text-line.active { background: var(--accent-soft); }
  .region-block { margin-bottom: 14px; line-height: 1.65; font-size: 17px; }
  .text-line.region-footnote, .region-block.region-footnote { font-size: 14.5px; color: var(--muted); border-top: 1px dashed var(--border); padding-top: 6px; margin-top: 8px; }
  .text-line.region-marginalia, .region-block.region-marginalia { font-size: 14.5px; font-style: italic; border-left: 2px solid var(--accent); padding-left: 8px; color: var(--ink); }
  .reader-sep { border: 0; border-top: 1px solid var(--border); margin: 12px 0; }
  .marg-badge { font-size: 11px; font-weight: 700; color: var(--accent); margin-right: 5px; font-style: normal; }
  .typolith-table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 15px; background: var(--panel); }
  .typolith-table th, .typolith-table td { border: 1px solid var(--border); padding: 5px 8px; text-align: left; vertical-align: top; }
  .typolith-table th { background: rgba(139, 38, 29, 0.08); font-weight: 700; }
  .typolith-table td[data-lid], .typolith-table th[data-lid] { cursor: pointer; }
  .typolith-table td[data-lid]:hover, .typolith-table th[data-lid]:hover { background: var(--accent-soft); }
  .note-jump-btn { margin-left: 6px; font-size: 11px; padding: 1px 6px; border-radius: 4px; color: var(--accent); border-color: var(--accent-soft); }
  .sp-rubric { color: #a92626; }
  .sp-bold { font-weight: 700; }
  .sp-italic { font-style: italic; }
  .sp-spaced { letter-spacing: 0.12em; }
  .sp-superscript { vertical-align: super; font-size: 0.78em; line-height: 0; }
  .sp-cs { font-family: "Ponomar Unicode", "Monomakh Unicode", "Georgia", serif; }
  .sp-greek { font-family: "Gentium Plus", "Georgia", serif; }
  html[data-script="belarusian-hist"] body { font-family: "Noto Serif", "Georgia", "Times New Roman", serif; }
  html[data-script="belarusian-hist"] .sp-cs { font-family: inherit; }
  html[data-script^="cu"] body { font-family: "Ponomar Unicode", "Noto Serif", "Gentium Plus", "Georgia", "Times New Roman", serif; }
  .overview-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
    gap: 14px;
  }
  .overview-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px;
    text-align: left;
  }
  .overview-card img { width: 100%; height: auto; border-radius: 4px; display: block; }
  .overview-card .cap { margin-top: 6px; font-size: 12px; color: var(--muted); }
  @media (max-width: 960px) {
    header { flex-wrap: wrap; }
  }
  @media (max-width: 820px) {
    main { grid-template-columns: 1fr; grid-template-rows: 46vh 1fr; }
    .scan-pane { border-right: 0; border-bottom: 1px solid var(--border); }
  }
</style>
</head>
<body>
<header>
  <span class="brand" id="bookTitle">Typolith Reader</span>
  <button type="button" id="prevBtn">&#8592;</button>
  <select id="pageSelect"></select>
  <button type="button" id="nextBtn">&#8594;</button>
  <button type="button" id="overviewBtn">Grid</button>
  <button type="button" id="dehyphBtn">Dehyphenated</button>
  <button type="button" id="boxesBtn" class="active">Boxes</button>
  <button type="button" id="zoomOutBtn">-</button>
  <button type="button" id="zoomResetBtn">100%</button>
  <button type="button" id="zoomInBtn">+</button>
  <div class="search-wrap">
    <input type="search" id="searchInput" placeholder="Search text...">
    <div class="search-results" id="searchResults"></div>
  </div>
</header>
<main id="mainArea">
  <div class="scan-pane" id="scanPane"></div>
  <div class="text-pane" id="textPane"></div>
</main>
<script src="data.js"></script>
<script>
(function () {
  var data = window.TYPOLITH_READER_DATA || { title: "Typolith", default_dehyphenate: false, pages: [] };
  var state = {
    pageIdx: 0,
    activeLineId: null,
    dehyphenate: !!data.default_dehyphenate,
    showBoxes: true,
    overview: false,
    zoom: 1.0
  };
  var SPAN_ORDER = ["rubric", "bold", "italic", "spaced", "superscript", "cs", "greek", "latin"];
  if (data.script_profile) {
    document.documentElement.setAttribute("data-script", String(data.script_profile));
  }
  var titleEl = document.getElementById("bookTitle");
  var pageSelect = document.getElementById("pageSelect");
  var prevBtn = document.getElementById("prevBtn");
  var nextBtn = document.getElementById("nextBtn");
  var overviewBtn = document.getElementById("overviewBtn");
  var dehyphBtn = document.getElementById("dehyphBtn");
  var boxesBtn = document.getElementById("boxesBtn");
  var mainArea = document.getElementById("mainArea");
  var scanPane = document.getElementById("scanPane");
  var textPane = document.getElementById("textPane");
  var searchInput = document.getElementById("searchInput");
  var searchResults = document.getElementById("searchResults");

  titleEl.textContent = data.title || "Typolith Reader";
  document.title = (data.title || "Typolith") + " — Offline Reader";

  function foldSearch(str) {
    return String(str || "").normalize("NFD").replace(/[\u0300-\u036f\u0483-\u0489]/g, "").toLowerCase();
  }

  function escHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderStyledHtml(text, styles) {
    var s = String(text || "");
    if (!styles || !styles.length) return escHtml(s);
    var valid = [];
    var bounds = { 0: true };
    bounds[s.length] = true;
    for (var i = 0; i < styles.length; i++) {
      var sp = styles[i];
      var a = Math.max(0, sp.offset | 0);
      var b = Math.min(s.length, a + (sp.length | 0));
      if (b > a) {
        valid.push({ a: a, b: b, kind: sp.kind || "rubric", color: sp.color || "" });
        bounds[a] = true;
        bounds[b] = true;
      }
    }
    if (!valid.length) return escHtml(s);
    var pts = Object.keys(bounds).map(Number).sort(function (x, y) { return x - y; });
    var out = [];
    for (var j = 0; j < pts.length - 1; j++) {
      var start = pts[j], end = pts[j + 1];
      if (end <= start) continue;
      var kinds = [];
      var rubricColor = "";
      for (var k = 0; k < valid.length; k++) {
        if (valid[k].a <= start && valid[k].b >= end) {
          if (kinds.indexOf(valid[k].kind) === -1) kinds.push(valid[k].kind);
          if (valid[k].kind === "rubric" && valid[k].color && /^#[0-9a-fA-F]{3,8}$/.test(valid[k].color)) {
            rubricColor = valid[k].color;
          }
        }
      }
      kinds.sort(function (x, y) {
        var ix = SPAN_ORDER.indexOf(x), iy = SPAN_ORDER.indexOf(y);
        return (ix < 0 ? 99 : ix) - (iy < 0 ? 99 : iy);
      });
      var chunk = escHtml(s.slice(start, end));
      if (!kinds.length) {
        out.push(chunk);
      } else {
        var cls = kinds.map(function (kd) { return "sp-" + kd; }).join(" ");
        var st = rubricColor ? ' style="color:' + escHtml(rubricColor) + '"' : "";
        out.push('<span class="' + cls + '"' + st + ">" + chunk + "</span>");
      }
    }
    return out.join("");
  }

  for (var i = 0; i < data.pages.length; i++) {
    var opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = (i + 1) + ". " + data.pages[i].id;
    pageSelect.appendChild(opt);
  }

  function highlightLine(lineId, scrollTarget) {
    state.activeLineId = lineId;
    var polys = scanPane.querySelectorAll(".line-poly");
    for (var i = 0; i < polys.length; i++) {
      polys[i].classList.toggle("active", polys[i].getAttribute("data-lid") === lineId);
    }
    var rows = textPane.querySelectorAll(".text-line");
    for (var j = 0; j < rows.length; j++) {
      var match = rows[j].getAttribute("data-lid") === lineId;
      rows[j].classList.toggle("active", match);
      if (match && scrollTarget === "text") {
        rows[j].scrollIntoView({ block: "nearest", behavior: "smooth" });
      }
    }
    if (scrollTarget === "scan") {
      for (var pIdx = 0; pIdx < polys.length; pIdx++) {
        if (polys[pIdx].getAttribute("data-lid") === lineId) {
          polys[pIdx].scrollIntoView({ block: "nearest", behavior: "smooth" });
          break;
        }
      }
    }
  }

  function render() {
    overviewBtn.classList.toggle("active", state.overview);
    dehyphBtn.classList.toggle("active", state.dehyphenate);
    boxesBtn.classList.toggle("active", state.showBoxes);
    if (!data.pages.length) {
      scanPane.innerHTML = "<p>No pages.</p>";
      textPane.innerHTML = "";
      return;
    }
    if (state.overview) {
      mainArea.classList.add("overview");
      scanPane.style.display = "none";
      textPane.style.display = "none";
      var oldGrid = mainArea.querySelector(".overview-grid");
      if (oldGrid) oldGrid.remove();
      var grid = document.createElement("div");
      grid.className = "overview-grid";
      data.pages.forEach(function (pg, idx) {
        var card = document.createElement("button");
        card.type = "button";
        card.className = "overview-card";
        card.innerHTML = '<img src="' + escHtml(pg.image) + '" alt=""><div class="cap">' + escHtml(pg.id) + " (" + pg.lines.length + ")</div>";
        card.addEventListener("click", function () {
          state.pageIdx = idx;
          state.overview = false;
          render();
        });
        grid.appendChild(card);
      });
      mainArea.appendChild(grid);
      return;
    }

    mainArea.classList.remove("overview");
    var existingGrid = mainArea.querySelector(".overview-grid");
    if (existingGrid) existingGrid.remove();
    scanPane.style.display = "";
    textPane.style.display = "";

    var pg = data.pages[state.pageIdx];
    pageSelect.value = String(state.pageIdx);
    prevBtn.disabled = state.pageIdx <= 0;
    nextBtn.disabled = state.pageIdx >= data.pages.length - 1;

    var polySvg = pg.lines.map(function (ln) {
      if (!ln.polygon || ln.polygon.length < 2) return "";
      var pts = ln.polygon.map(function (p) { return p[0] + "," + p[1]; }).join(" ");
      return '<polygon class="line-poly" data-lid="' + escHtml(ln.id) + '" points="' + pts + '"></polygon>';
    }).join("");

    scanPane.innerHTML =
      '<div class="scan-stage" style="width:' + Math.round(state.zoom * 100) + '%">' +
      '<img src="' + escHtml(pg.image) + '" alt="">' +
      '<svg class="' + (state.showBoxes ? "" : "hidden") + '" viewBox="0 0 ' + pg.width + " " + pg.height + '">' +
      polySvg +
      "</svg></div>";

    var polys = scanPane.querySelectorAll(".line-poly");
    for (var i = 0; i < polys.length; i++) {
      polys[i].addEventListener("click", function () {
        highlightLine(this.getAttribute("data-lid"), "text");
      });
    }

    function renderTableHtml(tbl) {
      if (!tbl || !tbl.rows || !tbl.rows.length) return "";
      var out = ['<table class="typolith-table" data-rid="' + escHtml(tbl.region_id) + '">'];
      for (var ri = 0; ri < tbl.rows.length; ri++) {
        var r = tbl.rows[ri];
        var tag = r.is_header ? "th" : "td";
        out.push("<tr>");
        var cells = r.cells || [];
        for (var ci = 0; ci < cells.length; ci++) {
          var c = cells[ci];
          var spanAttr = (c.colspan && c.colspan > 1) ? (' colspan="' + c.colspan + '"') : "";
          var lidAttr = (c.line_ids && c.line_ids.length) ? (' data-lid="' + escHtml(c.line_ids[0]) + '"') : "";
          out.push("<" + tag + spanAttr + lidAttr + ">" + escHtml(c.text || "") + "</" + tag + ">");
        }
        out.push("</tr>");
      }
      out.push("</table>");
      return out.join("");
    }

    var margSideByReg = {};
    if (pg.note_links && pg.note_links.marginalia) {
      pg.note_links.marginalia.forEach(function (mg) {
        if (mg.marginalia_region_id) {
          margSideByReg[mg.marginalia_region_id] = mg.side === "right" ? "right" : "left";
        }
      });
    }
    var tablesByReg = pg.tables || {};
    var renderedTables = {};
    if (state.dehyphenate && pg.dehyphenated && pg.dehyphenated.length) {
      var seenDehFoot = false;
      textPane.innerHTML = pg.dehyphenated.map(function (reg) {
        if (tablesByReg[reg.region_id]) {
          if (renderedTables[reg.region_id]) return "";
          renderedTables[reg.region_id] = true;
          return renderTableHtml(tablesByReg[reg.region_id]);
        }
        if (reg.region_type === "separator") {
          return '<hr class="reader-sep">';
        }
        var preSep = "";
        if (reg.region_type === "footnote" && !seenDehFoot) {
          seenDehFoot = true;
          preSep = '<hr class="reader-sep">';
        }
        var rCls = (reg.region_type === "footnote" || reg.region_type === "marginalia") ? (" region-" + reg.region_type) : "";
        var margBadge = "";
        if (reg.region_type === "marginalia") {
          var side = margSideByReg[reg.region_id] || "left";
          margBadge = '<span class="marg-badge">' + (side === "right" ? "&#8594;" : "&#8592;") + "</span>";
        }
        return preSep + '<div class="region-block' + rCls + '">' + margBadge + renderStyledHtml(reg.text, reg.styles) + "</div>";
      }).join("");
    } else {
      var anchorByLine = {};
      if (pg.note_links) {
        (pg.note_links.footnotes || []).forEach(function (fn) {
          if (fn.matched && fn.anchor_line_id && fn.footnote_line_id) {
            anchorByLine[fn.footnote_line_id] = fn.anchor_line_id;
          }
        });
        (pg.note_links.marginalia || []).forEach(function (mg) {
          if (mg.matched && mg.anchor_line_id && mg.marginalia_line_id) {
            anchorByLine[mg.marginalia_line_id] = mg.anchor_line_id;
          }
        });
      }
      var seenLineFoot = false;
      var lastLineRegId = null;
      textPane.innerHTML = pg.lines.map(function (ln) {
        if (ln.region_type === "table" && tablesByReg[ln.region_id]) {
          if (renderedTables[ln.region_id]) return "";
          renderedTables[ln.region_id] = true;
          return renderTableHtml(tablesByReg[ln.region_id]);
        }
        if (ln.region_type === "separator") {
          if (lastLineRegId === ln.region_id) return "";
          lastLineRegId = ln.region_id;
          return '<hr class="reader-sep">';
        }
        var preSep = "";
        if (ln.region_type === "footnote" && !seenLineFoot) {
          seenLineFoot = true;
          preSep = '<hr class="reader-sep">';
        }
        var hasText = ln.text && ln.text.trim();
        var rCls = (ln.region_type === "footnote" || ln.region_type === "marginalia") ? (" region-" + ln.region_type) : "";
        var margBadge = "";
        if (ln.region_type === "marginalia" && lastLineRegId !== ln.region_id) {
          var side = margSideByReg[ln.region_id] || "left";
          margBadge = '<span class="marg-badge">' + (side === "right" ? "&#8594;" : "&#8592;") + "</span>";
        }
        lastLineRegId = ln.region_id;
        var ancId = anchorByLine[ln.id] || "";
        var jumpHtml = ancId ? (' <button type="button" class="note-jump-btn" data-jump="' + escHtml(ancId) + '" title="Jump to anchor">&#8593;</button>') : "";
        return preSep + '<div class="text-line' + rCls + (hasText ? "" : " empty") + '" data-lid="' + escHtml(ln.id) + '">' +
          margBadge + (hasText ? renderStyledHtml(ln.text, ln.styles) : '<span style="color:var(--muted);font-style:italic">—</span>') + jumpHtml + "</div>";
      }).join("");
      var rows = textPane.querySelectorAll(".text-line");
      for (var j = 0; j < rows.length; j++) {
        rows[j].addEventListener("click", function () {
          highlightLine(this.getAttribute("data-lid"), "scan");
        });
      }
      var jumpBtns = textPane.querySelectorAll(".note-jump-btn");
      for (var jb = 0; jb < jumpBtns.length; jb++) {
        jumpBtns[jb].addEventListener("click", function (ev) {
          ev.stopPropagation();
          var targetId = this.getAttribute("data-jump");
          if (targetId) highlightLine(targetId, "text");
        });
      }
    }
    var tblCells = textPane.querySelectorAll(".typolith-table [data-lid]");
    for (var tc = 0; tc < tblCells.length; tc++) {
      tblCells[tc].addEventListener("click", function () {
        highlightLine(this.getAttribute("data-lid"), "scan");
      });
    }

    if (state.activeLineId) highlightLine(state.activeLineId, null);
  }

  prevBtn.addEventListener("click", function () {
    if (state.pageIdx > 0) { state.pageIdx--; state.activeLineId = null; render(); }
  });
  nextBtn.addEventListener("click", function () {
    if (state.pageIdx < data.pages.length - 1) { state.pageIdx++; state.activeLineId = null; render(); }
  });
  pageSelect.addEventListener("change", function () {
    state.pageIdx = Number(this.value) || 0;
    state.activeLineId = null;
    state.overview = false;
    render();
  });
  overviewBtn.addEventListener("click", function () { state.overview = !state.overview; render(); });
  dehyphBtn.addEventListener("click", function () { state.dehyphenate = !state.dehyphenate; render(); });
  boxesBtn.addEventListener("click", function () { state.showBoxes = !state.showBoxes; render(); });
  document.getElementById("zoomOutBtn").addEventListener("click", function () {
    state.zoom = Math.max(0.5, state.zoom - 0.15); render();
  });
  document.getElementById("zoomResetBtn").addEventListener("click", function () {
    state.zoom = 1.0; render();
  });
  document.getElementById("zoomInBtn").addEventListener("click", function () {
    state.zoom = Math.min(2.2, state.zoom + 0.15); render();
  });

  searchInput.addEventListener("input", function () {
    var q = foldSearch(this.value.trim());
    if (!q) { searchResults.classList.remove("open"); searchResults.innerHTML = ""; return; }
    var hits = [];
    for (var pi = 0; pi < data.pages.length && hits.length < 40; pi++) {
      var pg = data.pages[pi];
      for (var li = 0; li < pg.lines.length && hits.length < 40; li++) {
        var ln = pg.lines[li];
        if (foldSearch(ln.text || "").indexOf(q) !== -1) {
          hits.push({ pageIdx: pi, pageId: pg.id, lineId: ln.id, text: ln.text });
        }
      }
    }
    if (!hits.length) {
      searchResults.innerHTML = '<div class="search-hit"><span class="search-meta">No matches</span></div>';
    } else {
      searchResults.innerHTML = hits.map(function (h) {
        return '<button type="button" class="search-hit" data-pi="' + h.pageIdx + '" data-lid="' + escHtml(h.lineId) + '">' +
          '<div class="search-meta">' + escHtml(h.pageId) + "</div>" +
          "<div>" + escHtml(h.text) + "</div></button>";
      }).join("");
      var btns = searchResults.querySelectorAll(".search-hit[data-pi]");
      for (var k = 0; k < btns.length; k++) {
        btns[k].addEventListener("click", function () {
          state.pageIdx = Number(this.getAttribute("data-pi")) || 0;
          state.activeLineId = this.getAttribute("data-lid");
          state.overview = false;
          state.dehyphenate = false;
          searchResults.classList.remove("open");
          render();
          highlightLine(state.activeLineId, "text");
        });
      }
    }
    searchResults.classList.add("open");
  });

  document.addEventListener("click", function (ev) {
    if (!searchResults.contains(ev.target) && ev.target !== searchInput) {
      searchResults.classList.remove("open");
    }
  });

  render();
})();
</script>
</body>
</html>
"""


def _poly_bbox(pts: list[tuple[int, int]]) -> tuple[int, int, int, int] | None:
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    if x1 <= x0 + 1 or y1 <= y0 + 1:
        return None
    return (x0, y0, x1, y1)


def _compute_inline_separators(page: Any) -> tuple[dict[str, list[Any]], set[str]]:
    """Map horizontal separator regions that bisect a paragraph to the first line below them."""
    inline_before_line: dict[str, list[Any]] = {}
    inline_sep_ids: set[str] = set()
    for sep_reg in sorted(page.regions, key=lambda r: r.reading_order):
        if sep_reg.region_type != "separator":
            continue
        if any(ln.text.strip() for ln in sep_reg.lines):
            continue
        sep_bbox = _poly_bbox(sep_reg.polygon)
        if sep_bbox is None:
            continue
        sx0, sy0, sx1, sy1 = sep_bbox
        if sx1 - sx0 <= (sy1 - sy0) * 1.5:
            continue
        sep_y = (sy0 + sy1) / 2.0

        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            if reg.region_type in {"separator", "ornament"}:
                continue
            lines_sorted = sorted(reg.lines, key=lambda item: item.reading_order)
            if len(lines_sorted) < 2:
                continue
            reg_bbox = _poly_bbox(reg.polygon)
            if reg_bbox is not None:
                rx0, _, rx1, _ = reg_bbox
                if min(sx1, rx1) <= max(sx0, rx0):
                    continue
            saw_above = False
            target_line_id: str | None = None
            for ln in lines_sorted:
                if not ln.text.strip():
                    continue
                pts = ln.polygon or ln.baseline
                if not pts:
                    continue
                ys = [p[1] for p in pts]
                mid_y = (min(ys) + max(ys)) / 2.0
                if mid_y < sep_y:
                    saw_above = True
                elif mid_y > sep_y and saw_above:
                    if reg_bbox is None:
                        xs = [p[0] for p in pts]
                        if min(sx1, max(xs)) <= max(sx0, min(xs)):
                            target_line_id = None
                            break
                    target_line_id = ln.id
                    break
            if target_line_id is not None:
                inline_before_line.setdefault(target_line_id, []).append(sep_reg)
                inline_sep_ids.add(sep_reg.id)
    return inline_before_line, inline_sep_ids


def _normalize_line_with_styles(text: str, styles: list[Any]) -> tuple[str, list[dict[str, Any]]]:
    """NFC-normalize text and remap ColorSpan code-point offsets onto the normalized string."""
    nfc_text, norm_spans = normalize_text_and_spans(text, list(styles))
    return nfc_text, [sp.model_dump() for sp in norm_spans]


def export_html_reader(
    project: TypolithProject,
    out_path: Path,
    page_ids: list[str] | None = None,
    *,
    dehyphenate: bool = False,
    max_image_width: int = 1600,
    jpeg_quality: int = 86,
) -> dict[str, Any]:
    """Export an offline self-contained HTML+scan interactive reader ZIP archive."""
    targets = page_ids if page_ids is not None else list(project.manifest.pages)
    if not targets:
        raise ValueError("No pages to export")

    pages_payload: list[dict[str, Any]] = []
    image_entries: list[tuple[str, bytes]] = []
    total_lines = 0

    pages = [project.get_page(pid) for pid in targets]
    bw, bh = build_book_vocabulary(project)
    dehyph_book = build_dehyphenated_book(
        pages,
        book_words=bw,
        book_hyphenated=bh,
        join_across_pages=True,
        join_across_columns=True,
    )
    dehyph_by_page = {p["page_id"]: p for p in dehyph_book["pages"]}

    for page in pages:
        img_path = project.page_image_path(page.id)
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
            if rgb.width > max_image_width:
                new_h = max(1, round(rgb.height * (max_image_width / rgb.width)))
                rgb = rgb.resize((max_image_width, new_h), Image.Resampling.LANCZOS)
            import io

            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
            image_entries.append((f"images/{page.id}.jpg", buf.getvalue()))

        script_profile = project.manifest.script_profile
        inline_before_line, inline_sep_ids = _compute_inline_separators(page)
        lines_payload: list[dict[str, Any]] = []
        for reg in sorted(page.regions, key=lambda r: r.reading_order):
            if reg.region_type == "separator" and not any(ln.text.strip() for ln in reg.lines):
                if reg.id in inline_sep_ids:
                    continue
                lines_payload.append(
                    {
                        "id": f"sep_{reg.id}",
                        "region_id": reg.id,
                        "region_type": "separator",
                        "reading_order": reg.reading_order,
                        "text": "",
                        "polygon": [],
                        "styles": [],
                        "status": "ok",
                    }
                )
                continue
            for ln in sorted(reg.lines, key=lambda item: item.reading_order):
                for sep_reg in inline_before_line.get(ln.id, ()):
                    lines_payload.append(
                        {
                            "id": f"sep_{sep_reg.id}",
                            "region_id": sep_reg.id,
                            "region_type": "separator",
                            "reading_order": ln.reading_order,
                            "text": "",
                            "polygon": [],
                            "styles": [],
                            "status": "ok",
                        }
                    )
                total_lines += 1
                filtered_styles = filter_spans_for_profile(ln.styles, script_profile)
                nfc_text, styles_payload = _normalize_line_with_styles(ln.text, filtered_styles)
                lines_payload.append(
                    {
                        "id": ln.id,
                        "region_id": reg.id,
                        "region_type": reg.region_type,
                        "reading_order": ln.reading_order,
                        "text": nfc_text,
                        "polygon": ln.polygon or ln.baseline,
                        "styles": styles_payload,
                        "status": ln.status,
                    }
                )

        dehyph_entry = dehyph_by_page.get(page.id, {"regions": []})
        dehyph_regions: list[dict[str, Any]] = []
        for r in dehyph_entry["regions"]:
            r_spans = filter_spans_for_profile(
                [sp if isinstance(sp, ColorSpan) else ColorSpan(**sp) for sp in r["styles"]],
                script_profile,
            )
            r_text, r_styles_payload = _normalize_line_with_styles(r["text"], r_spans)
            dehyph_regions.append(
                {
                    "region_id": r["region_id"],
                    "region_type": r["region_type"],
                    "text": r_text,
                    "styles": r_styles_payload,
                    "joins": r["joins"],
                }
            )
        pages_payload.append(
            {
                "id": page.id,
                "index": page.index,
                "image": f"images/{page.id}.jpg",
                "width": page.width,
                "height": page.height,
                "status": page.status,
                "lines": lines_payload,
                "dehyphenated": dehyph_regions,
                "note_links": link_page_notes(page)
                if any(r.region_type in {"footnote", "marginalia"} for r in page.regions)
                else None,
                "tables": {t["region_id"]: t for t in extract_page_tables(page)["tables"]}
                if any(r.region_type == "table" for r in page.regions)
                else None,
            }
        )

    reader_data = {
        "title": project.manifest.name,
        "script_profile": project.manifest.script_profile,
        "default_dehyphenate": bool(dehyphenate),
        "pages": pages_payload,
    }
    data_js = (
        "window.TYPOLITH_READER_DATA = "
        + json.dumps(reader_data, ensure_ascii=False).replace("</script>", "<\\/script>")
        + ";\n"
    )

    font_entries = _collect_reader_fonts()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=out.parent, prefix=f".{out.name}.", suffix=".tmp", delete=False
    ) as tf:
        tmp_path = Path(tf.name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("index.html", _READER_INDEX_HTML.encode("utf-8"))
            zf.writestr("data.js", data_js.encode("utf-8"))
            for rel_name, raw_jpg in image_entries:
                zf.writestr(rel_name, raw_jpg, compress_type=zipfile.ZIP_STORED)
            for rel_name, raw_font in font_entries:
                zf.writestr(rel_name, raw_font, compress_type=zipfile.ZIP_STORED)
        os.replace(tmp_path, out)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return {"pages": len(targets), "lines": total_lines, "bytes": out.stat().st_size}
