import {
  Check,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Copy,
  Download,
  Link2,
  Type,
  WrapText,
} from "lucide-react";
import {
  Fragment,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { extractApiError, formatUserError } from "../errors";
import type { Messages } from "../i18n";
import { apiUrl } from "../platform";
import type {
  ColorSpan,
  DehyphenatedPageResponse,
  FontPreset,
  LangCode,
  Page,
  PagePreviewFormat,
  PagePreviewResponse,
  Point,
  ReprintPaper,
  TextLine,
  TextRegion,
} from "../types";
import { CustomSelect, type SelectOption } from "./CustomSelect";
import { renderStyledLineText } from "./VirtualizedLineList";
import { hasStrictCsChars, splitScriptRuns } from "../utils/scriptShaping";

interface ReadingViewProps {
  page: Page | null;
  pageIndex: number;
  totalPages: number;
  prevPageId?: string | null;
  nextPageId?: string | null;
  fontPreset: FontPreset;
  autoResolvedFont?: "academic" | "slavonic";
  editorFontSize: number;
  selectedLineId: string | null;
  busy?: boolean;
  lang: LangCode;
  projectName?: string;
  scriptProfile?: string;
  t: Messages;
  onChangeFontPreset: (preset: FontPreset) => void;
  onChangeFontSize: (delta: number) => void;
  onPrevPage: () => void;
  onNextPage: () => void;
  onSelectLine: (lineId: string) => void;
  onOpenLineInStudio?: (lineId: string) => void;
  onExportPage?: (
    fmt: PagePreviewFormat,
    opts?: { paper?: ReprintPaper; includeOrnaments?: boolean; dehyphenate?: boolean }
  ) => void;
  onCopySuccess: (msg: string) => void;
}

interface TextSegment {
  text: string;
  fill: string;
  bold: boolean;
  italic: boolean;
  spaced: boolean;
  fontFamily?: string;
}

const SERVER_PREVIEW_FORMATS = new Set<PagePreviewFormat>([
  "markdown",
  "tei-lex0",
  "tei",
  "alto",
  "pagexml",
]);

const XML_FORMATS = new Set<PagePreviewFormat>(["tei", "alto", "pagexml"]);

const DEHYPHEN_FORMATS = new Set<PagePreviewFormat>([
  "html-reader",
  "docx",
  "markdown",
  "tei-lex0",
  "tei",
]);

function escapeAttrVal(value: string): string {
  if (typeof CSS !== "undefined" && typeof CSS.escape === "function") {
    return CSS.escape(value);
  }
  return value.replace(/\\/g, "\\\\").replace(/"/g, '\\"');
}

function defaultPreviewFilename(pageId: string, fmt: PagePreviewFormat): string {
  switch (fmt) {
    case "reprint-pdf":
      return `${pageId}_reprint.pdf`;
    case "pdf":
      return `${pageId}.pdf`;
    case "html-reader":
      return `${pageId}.html`;
    case "docx":
      return `${pageId}.docx`;
    case "markdown":
      return `${pageId}.md`;
    case "tei-lex0":
      return `${pageId}.lex0.tei.xml`;
    case "tei":
      return `${pageId}.tei.xml`;
    case "alto":
      return `${pageId}.alto.xml`;
    case "pagexml":
      return `${pageId}.xml`;
  }
}

function getLineBbox(
  line: TextLine,
  pageW: number,
  pageH: number
): [number, number, number, number] {
  const pts: Point[] = line.polygon.length > 0 ? line.polygon : line.baseline;
  if (pts.length === 0) {
    return [0, 0, pageW, Math.max(16, Math.floor(pageH / 20))];
  }
  let x0 = pageW;
  let y0 = pageH;
  let x1 = 0;
  let y1 = 0;
  for (const [px, py] of pts) {
    if (px < x0) x0 = px;
    if (py < y0) y0 = py;
    if (px > x1) x1 = px;
    if (py > y1) y1 = py;
  }
  x0 = Math.max(0, x0);
  y0 = Math.max(0, y0);
  x1 = Math.min(pageW, Math.max(x0 + 1, x1));
  y1 = Math.min(pageH, Math.max(y0 + 1, y1));
  return [x0, y0, x1, y1];
}

function getBaselineY(line: TextLine, y0: number, y1: number): number {
  if (line.baseline.length > 0) {
    const sum = line.baseline.reduce((acc, pt) => acc + pt[1], 0);
    return sum / line.baseline.length;
  }
  return y0 + 0.8 * Math.max(1, y1 - y0);
}

function getPolygonBbox(
  pts: Point[],
  pageW: number,
  pageH: number
): [number, number, number, number] | null {
  if (pts.length === 0) return null;
  let x0 = pageW;
  let y0 = pageH;
  let x1 = 0;
  let y1 = 0;
  for (const [px, py] of pts) {
    if (px < x0) x0 = px;
    if (py < y0) y0 = py;
    if (px > x1) x1 = px;
    if (py > y1) y1 = py;
  }
  x0 = Math.max(0, x0);
  y0 = Math.max(0, y0);
  x1 = Math.min(pageW, x1);
  y1 = Math.min(pageH, y1);
  if (x1 <= x0 + 1 || y1 <= y0 + 1) return null;
  return [x0, y0, x1, y1];
}

function getLineMidY(line: TextLine, pageW: number, pageH: number): number | null {
  if (line.polygon.length === 0 && line.baseline.length === 0) return null;
  const [, y0, , y1] = getLineBbox(line, pageW, pageH);
  return (y0 + y1) / 2;
}

function getLineXRange(line: TextLine): [number, number] | null {
  const pts = line.polygon.length > 0 ? line.polygon : line.baseline;
  if (pts.length === 0) return null;
  let x0 = pts[0][0];
  let x1 = pts[0][0];
  for (const [px] of pts) {
    if (px < x0) x0 = px;
    if (px > x1) x1 = px;
  }
  return [x0, x1];
}

function computeInlineSeparators(page: Page | null): {
  inlineBeforeLine: Map<string, string[]>;
  inlineSepIds: Set<string>;
} {
  const inlineBeforeLine = new Map<string, string[]>();
  const inlineSepIds = new Set<string>();
  if (!page) return { inlineBeforeLine, inlineSepIds };

  for (const sepReg of page.regions) {
    if (sepReg.region_type !== "separator") continue;
    if (sepReg.lines.some((ln) => ln.text.trim())) continue;
    const sepBbox = getPolygonBbox(sepReg.polygon, page.width, page.height);
    if (!sepBbox) continue;
    const [sx0, sy0, sx1, sy1] = sepBbox;
    if (sx1 - sx0 <= (sy1 - sy0) * 1.5) continue;
    const sepY = (sy0 + sy1) / 2;

    for (const reg of page.regions) {
      if (reg.region_type === "separator" || reg.region_type === "ornament") continue;
      if (reg.lines.length < 2) continue;
      const regBbox = getPolygonBbox(reg.polygon, page.width, page.height);
      if (regBbox) {
        const [rx0, , rx1] = regBbox;
        if (Math.min(sx1, rx1) <= Math.max(sx0, rx0)) continue;
      }
      let sawAbove = false;
      let targetLineId: string | null = null;
      for (const ln of reg.lines) {
        if (!ln.text.trim()) continue;
        const midY = getLineMidY(ln, page.width, page.height);
        if (midY === null) continue;
        if (midY < sepY) {
          sawAbove = true;
        } else if (midY > sepY && sawAbove) {
          if (!regBbox) {
            const lx = getLineXRange(ln);
            if (lx && Math.min(sx1, lx[1]) <= Math.max(sx0, lx[0])) {
              targetLineId = null;
              break;
            }
          }
          targetLineId = ln.id;
          break;
        }
      }
      if (targetLineId) {
        const list = inlineBeforeLine.get(targetLineId) ?? [];
        list.push(sepReg.id);
        inlineBeforeLine.set(targetLineId, list);
        inlineSepIds.add(sepReg.id);
      }
    }
  }
  return { inlineBeforeLine, inlineSepIds };
}

function computeMedian(values: number[]): number {
  if (values.length === 0) return 16;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return sorted[mid];
  return (sorted[mid - 1] + sorted[mid]) / 2;
}

function getRegionMedianHeight(
  region: TextRegion,
  pageW: number,
  pageH: number
): number {
  const heights: number[] = [];
  for (const ln of region.lines) {
    if (!ln.text.trim()) continue;
    const [, y0, , y1] = getLineBbox(ln, pageW, pageH);
    heights.push(Math.max(8, y1 - y0));
  }
  return computeMedian(heights);
}

function fontForScriptKind(
  script: "default" | "cs" | "greek",
  allowCsFont: boolean,
  allowGreekFont: boolean
): string | undefined {
  if (script === "cs") return allowCsFont ? '"Ponomar Unicode", var(--font-archival)' : undefined;
  if (script === "greek") return allowGreekFont ? '"Gentium Plus", var(--font-archival)' : undefined;
  return undefined;
}

function splitLineSegments(
  line: TextLine,
  defaultFill: string,
  allowCsFont: boolean,
  allowGreekFont: boolean,
  allowExplicitCsFont: boolean
): TextSegment[] {
  const text = line.text;
  const n = text.length;
  if (!text.trim()) return [];
  const valid: ColorSpan[] = line.styles
    .filter((sp) => sp.length > 0 && sp.offset < n)
    .map((sp) => ({
      ...sp,
      offset: Math.max(0, Math.min(n, sp.offset)),
      length: Math.max(
        0,
        Math.min(n, sp.offset + sp.length) - Math.max(0, Math.min(n, sp.offset))
      ),
    }))
    .filter((sp) => sp.length > 0);

  const pushSegment = (
    segs: TextSegment[],
    chunk: string,
    fill: string,
    bold: boolean,
    italic: boolean,
    spaced: boolean,
    fontFamily?: string
  ) => {
    const prev = segs[segs.length - 1];
    if (
      prev &&
      prev.fill === fill &&
      prev.bold === bold &&
      prev.italic === italic &&
      prev.spaced === spaced &&
      prev.fontFamily === fontFamily
    ) {
      prev.text += chunk;
    } else {
      segs.push({ text: chunk, fill, bold, italic, spaced, fontFamily });
    }
  };

  const segs: TextSegment[] = [];
  if (valid.length === 0) {
    for (const run of splitScriptRuns(text.trim())) {
      pushSegment(
        segs,
        run.text,
        defaultFill,
        false,
        false,
        false,
        fontForScriptKind(run.script, allowCsFont, allowGreekFont)
      );
    }
    return segs.filter((s) => s.text.length > 0);
  }

  const ptsSet = new Set<number>([0, n]);
  for (const sp of valid) {
    ptsSet.add(sp.offset);
    ptsSet.add(sp.offset + sp.length);
  }
  const pts = Array.from(ptsSet).sort((a, b) => a - b);
  for (let i = 0; i < pts.length - 1; i += 1) {
    const a = pts[i];
    const b = pts[i + 1];
    const chunk = text.slice(a, b);
    const active = valid.filter((sp) => sp.offset <= a && sp.offset + sp.length >= b);
    const rubric = active.find((sp) => sp.kind === "rubric");
    const bold = active.some((sp) => sp.kind === "bold");
    const italic = active.some((sp) => sp.kind === "italic");
    const spaced = active.some((sp) => sp.kind === "spaced");
    const hasCs = active.some((sp) => sp.kind === "cs");
    const hasGreek = active.some((sp) => sp.kind === "greek");
    const fill = rubric ? rubric.color || "#A92626" : defaultFill;

    if (hasCs) {
      const useCsFont = allowExplicitCsFont && (allowCsFont || hasStrictCsChars(chunk));
      pushSegment(
        segs,
        chunk,
        fill,
        bold,
        italic,
        spaced,
        fontForScriptKind("cs", useCsFont, allowGreekFont)
      );
    } else if (hasGreek) {
      pushSegment(
        segs,
        chunk,
        fill,
        bold,
        italic,
        spaced,
        fontForScriptKind("greek", allowCsFont, allowGreekFont)
      );
    } else {
      for (const run of splitScriptRuns(chunk)) {
        pushSegment(
          segs,
          run.text,
          fill,
          bold,
          italic,
          spaced,
          fontForScriptKind(run.script, allowCsFont, allowGreekFont)
        );
      }
    }
  }

  while (segs.length > 0 && !segs[0].text.trim()) segs.shift();
  if (segs.length > 0) segs[0].text = segs[0].text.trimStart();
  while (segs.length > 0 && !segs[segs.length - 1].text.trim()) segs.pop();
  if (segs.length > 0) segs[segs.length - 1].text = segs[segs.length - 1].text.trimEnd();
  return segs.filter((s) => s.text.length > 0);
}

function extractXmlLineId(
  xmlLine: string,
  pageId: string,
  knownLineIds: Set<string>
): string | null {
  const attrRe = /\b(?:n|ID|id)="([^"]+)"/g;
  let match: RegExpExecArray | null;
  while ((match = attrRe.exec(xmlLine)) !== null) {
    if (knownLineIds.has(match[1])) {
      return match[1];
    }
  }
  const facsPrefix = `#facs_${pageId}_`;
  const facsRe = /facs="([^"]+)"/g;
  while ((match = facsRe.exec(xmlLine)) !== null) {
    const val = match[1];
    if (val.startsWith(facsPrefix)) {
      const candidate = val.slice(facsPrefix.length);
      if (knownLineIds.has(candidate)) {
        return candidate;
      }
    }
  }
  return null;
}

interface SourcePreviewSheetProps {
  content: string;
  pageId: string;
  knownLineIds: Set<string>;
  selectedLineId: string | null;
  isXml: boolean;
  onSelectLine: (lineId: string) => void;
  onHoverLine: (lineId: string | null) => void;
  onOpenLineInStudio?: (lineId: string) => void;
}

function SourcePreviewSheet({
  content,
  pageId,
  knownLineIds,
  selectedLineId,
  isXml,
  onSelectLine,
  onHoverLine,
  onOpenLineInStudio,
}: SourcePreviewSheetProps) {
  const rowRefs = useRef<Map<string, HTMLDivElement>>(new Map());

  const rows = useMemo(() => {
    const lines = content.split(/\r?\n/);
    return lines.map((lineText, idx) => ({
      num: idx + 1,
      text: lineText,
      lineId: isXml ? extractXmlLineId(lineText, pageId, knownLineIds) : null,
    }));
  }, [content, pageId, knownLineIds, isXml]);

  useEffect(() => {
    if (!selectedLineId || !isXml) return;
    const el = rowRefs.current.get(selectedLineId);
    if (el) {
      el.scrollIntoView({ block: "nearest" });
    }
  }, [selectedLineId, isXml, rows]);

  rowRefs.current.clear();

  return (
    <div className="xml-preview-sheet" role="region" aria-label={pageId}>
      {rows.map((row) => {
        const isSel = row.lineId !== null && row.lineId === selectedLineId;
        const cls = [
          "xml-code-line",
          row.lineId ? "interactive" : "",
          isSel ? "selected" : "",
        ]
          .filter(Boolean)
          .join(" ");
        return (
          <div
            key={row.num}
            data-line-id={row.lineId ?? undefined}
            ref={(el) => {
              if (el && row.lineId && !rowRefs.current.has(row.lineId)) {
                rowRefs.current.set(row.lineId, el);
              }
            }}
            className={cls}
            onClick={row.lineId ? () => onSelectLine(row.lineId!) : undefined}
            onDoubleClick={
              row.lineId && onOpenLineInStudio
                ? () => onOpenLineInStudio(row.lineId!)
                : undefined
            }
            onMouseEnter={row.lineId ? () => onHoverLine(row.lineId!) : undefined}
            onMouseLeave={row.lineId ? () => onHoverLine(null) : undefined}
          >
            <span className="xml-line-num mono-num">{row.num}</span>
            <pre className="xml-line-text">{row.text || " "}</pre>
          </div>
        );
      })}
    </div>
  );
}

export function ReadingView({
  page,
  pageIndex,
  totalPages,
  prevPageId = null,
  nextPageId = null,
  fontPreset,
  autoResolvedFont,
  editorFontSize,
  selectedLineId,
  busy = false,
  lang,
  projectName,
  scriptProfile,
  t,
  onChangeFontPreset,
  onChangeFontSize,
  onPrevPage,
  onNextPage,
  onSelectLine,
  onOpenLineInStudio,
  onExportPage,
  onCopySuccess,
}: ReadingViewProps) {
  const [copied, setCopied] = useState(false);
  const [previewFormat, setPreviewFormat] =
    useState<PagePreviewFormat>("reprint-pdf");
  const [compareScan, setCompareScan] = useState(true);
  const [syncScroll, setSyncScroll] = useState(true);
  const [paper, setPaper] = useState<ReprintPaper>("warm");
  const [pdfInspectLayer, setPdfInspectLayer] = useState(false);
  const [sourceMode, setSourceMode] = useState<"rendered" | "source">("rendered");
  const [dehyphenate, setDehyphenate] = useState(false);

  const [dehyphData, setDehypData] = useState<DehyphenatedPageResponse | null>(
    null
  );
  const [dehyphSig, setDehypSig] = useState<string>("");

  const [previewData, setPreviewData] = useState<PagePreviewResponse | null>(
    null
  );
  const [previewSig, setPreviewSig] = useState<string>("");
  const [previewLoading, setPreviewLoading] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);

  const readingRootRef = useRef<HTMLDivElement | null>(null);
  const hoveredLineRef = useRef<string | null>(null);
  const hoveredElsRef = useRef<Element[]>([]);

  const scanPaneRef = useRef<HTMLDivElement | null>(null);
  const previewPaneRef = useRef<HTMLDivElement | null>(null);
  const syncRafRef = useRef<number | null>(null);
  const pendingScrollSourceRef = useRef<"scan" | "preview" | null>(null);
  const ignoreScrollRef = useRef<"scan" | "preview" | null>(null);

  const handleHoverLine = useCallback((lineId: string | null) => {
    if (lineId === hoveredLineRef.current) return;
    for (const el of hoveredElsRef.current) {
      el.classList.remove("hovered");
    }
    hoveredElsRef.current = [];
    hoveredLineRef.current = lineId;
    if (!lineId || !readingRootRef.current) return;
    const matches = readingRootRef.current.querySelectorAll(
      `[data-line-id="${escapeAttrVal(lineId)}"]`
    );
    const list: Element[] = [];
    matches.forEach((el) => {
      el.classList.add("hovered");
      list.push(el);
    });
    hoveredElsRef.current = list;
  }, []);

  useEffect(() => {
    handleHoverLine(null);
  }, [page?.id, handleHoverLine]);

  // Reset scroll top on page switch so short/top-heavy pages never appear blank
  useEffect(() => {
    ignoreScrollRef.current = null;
    if (scanPaneRef.current) scanPaneRef.current.scrollTop = 0;
    if (previewPaneRef.current) previewPaneRef.current.scrollTop = 0;
  }, [page?.id]);

  // Keep preview pane scroll aligned or reset when switching format / toggling compareScan
  useEffect(() => {
    const rafId = window.requestAnimationFrame(() => {
      const scanEl = scanPaneRef.current;
      const prevEl = previewPaneRef.current;
      if (!prevEl) return;
      if (compareScan && syncScroll && scanEl) {
        const srcMax = scanEl.scrollHeight - scanEl.clientHeight;
        const dstMax = prevEl.scrollHeight - prevEl.clientHeight;
        if (srcMax > 0 && dstMax > 0) {
          ignoreScrollRef.current = "preview";
          prevEl.scrollTop = (scanEl.scrollTop / srcMax) * dstMax;
          return;
        }
      }
      prevEl.scrollTop = 0;
    });
    return () => window.cancelAnimationFrame(rafId);
  }, [previewFormat, compareScan, syncScroll]);

  // Preload adjacent page images for instant 120Hz page flips
  useEffect(() => {
    const preloaded: HTMLImageElement[] = [];
    for (const neighborId of [nextPageId, prevPageId]) {
      if (!neighborId || neighborId === page?.id) continue;
      const img = new Image();
      img.decoding = "async";
      img.src = apiUrl(`/api/pages/${encodeURIComponent(neighborId)}/image`);
      preloaded.push(img);
    }
    return () => {
      for (const img of preloaded) {
        img.src = "";
      }
    };
  }, [prevPageId, nextPageId, page?.id]);

  useEffect(() => {
    return () => {
      if (syncRafRef.current !== null) {
        window.cancelAnimationFrame(syncRafRef.current);
      }
    };
  }, []);

  const formatOptions = useMemo<Array<SelectOption<PagePreviewFormat>>>(
    () => [
      { value: "reprint-pdf", label: t.previewFmtReprint, badge: "1:1" },
      { value: "pdf", label: t.previewFmtPdf, badge: "PDF" },
      { value: "html-reader", label: t.previewFmtHtmlReader, badge: "HTML" },
      { value: "docx", label: t.previewFmtDocx, badge: "DOCX" },
      { value: "markdown", label: t.previewFmtMarkdown, badge: "MD" },
      { value: "tei-lex0", label: t.previewFmtTeiLex0, badge: "Lex-0" },
      { value: "tei", label: t.previewFmtTei, badge: "TEI" },
      { value: "alto", label: t.previewFmtAlto, badge: "ALTO" },
      { value: "pagexml", label: t.previewFmtPageXml, badge: "PAGE" },
    ],
    [t]
  );

  const autoFontDesc = autoResolvedFont
    ? `${t.fontDescAuto}: ${
        autoResolvedFont === "slavonic" ? t.fontShortSlavonic : t.fontShortAcademic
      }`
    : t.fontDescAuto;

  const fontOptions = useMemo<Array<SelectOption<FontPreset>>>(
    () => [
      { value: "auto", label: t.fontShortAuto, description: autoFontDesc },
      { value: "academic", label: t.fontShortAcademic, description: t.fontDescAcademic },
      { value: "slavonic", label: t.fontShortSlavonic, description: t.fontDescSlavonic },
      { value: "sans", label: t.fontShortSans, description: t.fontDescSans },
      { value: "mono", label: t.fontShortMono, description: t.fontDescMono },
    ],
    [t, autoFontDesc]
  );

  const pageSig = useMemo(() => {
    if (!page) return "";
    return `${page.id}::${page.regions
      .map(
        (r) =>
          `${r.id}[${r.region_type}]:` +
          r.lines
            .map(
              (l) =>
                `${l.id}=${l.text}#${l.styles
                  .map((s) => `${s.offset}:${s.length}:${s.kind}`)
                  .join(",")}`
            )
            .join("|")
      )
      .join(";")}`;
  }, [page]);

  const knownLineIds = useMemo(() => {
    const ids = new Set<string>();
    if (!page) return ids;
    for (const reg of page.regions) {
      for (const ln of reg.lines) {
        ids.add(ln.id);
      }
    }
    return ids;
  }, [page]);

  const effectiveDehyphenate = dehyphenate && DEHYPHEN_FORMATS.has(previewFormat);

  // Fetch lightweight dehyphenated regions for client-rendered HTML Reader & DOCX
  useEffect(() => {
    const needsClientDehyphen =
      effectiveDehyphenate &&
      (previewFormat === "html-reader" || previewFormat === "docx");
    if (!needsClientDehyphen || !page) return;
    if (dehyphData && dehyphSig === pageSig) return;
    let cancelled = false;
    fetch(apiUrl(`/api/pages/${encodeURIComponent(page.id)}/dehyphenated`))
      .then(async (res) => {
        if (!res.ok) {
          throw await extractApiError(res, lang, "structure");
        }
        return (await res.json()) as DehyphenatedPageResponse;
      })
      .then((payload) => {
        if (!cancelled) {
          setDehypData(payload);
          setDehypSig(pageSig);
        }
      })
      .catch(() => {
        if (!cancelled) setDehypData(null);
      });
    return () => {
      cancelled = true;
    };
  }, [
    effectiveDehyphenate,
    previewFormat,
    page,
    pageSig,
    dehyphData,
    dehyphSig,
    lang,
  ]);

  // Fetch exact single-page backend preview for Markdown / TEI Lex-0 / TEI / ALTO / PAGE XML
  useEffect(() => {
    if (!page || !SERVER_PREVIEW_FORMATS.has(previewFormat)) {
      setPreviewError(null);
      setPreviewLoading(false);
      return;
    }
    const useDehyphenParam = effectiveDehyphenate;
    const reqSig = `${pageSig}@@${previewFormat}@@${useDehyphenParam ? "1" : "0"}`;
    if (previewData && previewSig === reqSig) {
      return;
    }
    let cancelled = false;
    setPreviewLoading(true);
    setPreviewError(null);
    const params = new URLSearchParams({
      format: previewFormat,
      dehyphenate: String(useDehyphenParam),
    });
    fetch(
      apiUrl(`/api/pages/${encodeURIComponent(page.id)}/preview?${params.toString()}`)
    )
      .then(async (res) => {
        if (!res.ok) {
          throw await extractApiError(res, lang, "export");
        }
        return (await res.json()) as PagePreviewResponse;
      })
      .then((payload) => {
        if (!cancelled) {
          setPreviewData(payload);
          setPreviewSig(reqSig);
          setPreviewLoading(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setPreviewError(formatUserError(err, lang, "export"));
          setPreviewLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [
    page,
    pageSig,
    previewFormat,
    effectiveDehyphenate,
    dehyphenate,
    previewData,
    previewSig,
    lang,
  ]);

  const textRefs = useRef<Map<string, SVGTextElement>>(new Map());
  const setTextRef = useCallback((lineId: string, el: SVGTextElement | null) => {
    if (el) {
      textRefs.current.set(lineId, el);
    } else {
      textRefs.current.delete(lineId);
    }
  }, []);

  const svgLines = useMemo(() => {
    if (!page) return [];
    const allowCsFont =
      fontPreset === "slavonic" || (fontPreset === "auto" && autoResolvedFont === "slavonic");
    const allowGreekFont = fontPreset !== "sans" && fontPreset !== "mono";
    const allowExplicitCsFont =
      fontPreset === "slavonic" || (fontPreset === "auto" && scriptProfile !== "belarusian-hist");
    const out: Array<{
      line: TextLine;
      x0: number;
      y0: number;
      x1: number;
      y1: number;
      baseY: number;
      fontSize: number;
      segments: TextSegment[];
    }> = [];
    for (const reg of page.regions) {
      const medianH = getRegionMedianHeight(reg, page.width, page.height);
      const factor = reg.region_type === "drop-capital" ? 0.76 : 0.56;
      const isFlexibleRegion =
        reg.region_type === "heading" || reg.region_type === "drop-capital";
      const defaultFill =
        reg.region_type === "drop-capital" ? "#A92626" : "#18181A";
      for (const line of reg.lines) {
        if (!line.text.trim()) continue;
        const segments = splitLineSegments(
          line,
          defaultFill,
          allowCsFont,
          allowGreekFont,
          allowExplicitCsFont
        );
        if (segments.length === 0) continue;
        const [x0, y0, x1, y1] = getLineBbox(line, page.width, page.height);
        const boxH = Math.max(8, y1 - y0);
        let effH: number;
        if (isFlexibleRegion) {
          effH = boxH;
        } else if (boxH >= medianH * 0.75 && boxH <= medianH * 1.35) {
          effH = medianH;
        } else {
          effH = Math.max(medianH * 0.88, Math.min(medianH * 1.14, boxH));
        }
        const fontSize = Math.max(10, Math.min(300, effH * factor));
        const baseY = getBaselineY(line, y0, y1);
        out.push({ line, x0, y0, x1, y1, baseY, fontSize, segments });
      }
    }
    return out;
  }, [page, fontPreset, autoResolvedFont, scriptProfile]);

  const ornamentRegions = useMemo(() => {
    if (!page) return [];
    const out: Array<{ id: string; bbox: [number, number, number, number] }> = [];
    for (const reg of page.regions) {
      if (reg.region_type !== "ornament" && reg.region_type !== "separator") continue;
      if (reg.lines.some((ln) => ln.text.trim())) continue;
      const bbox = getPolygonBbox(reg.polygon, page.width, page.height);
      if (bbox) out.push({ id: reg.id, bbox });
    }
    return out;
  }, [page]);

  const { inlineBeforeLine, inlineSepIds } = useMemo(
    () => computeInlineSeparators(page),
    [page]
  );

  const isSvgFormat = previewFormat === "reprint-pdf" || previewFormat === "pdf";

  // Batched SVG width adjustment: shrink font-size gently before spacing/glyph scaling
  useLayoutEffect(() => {
    if (!isSvgFormat || !page) return;
    let cancelled = false;
    const isPdf = previewFormat === "pdf";

    const fitWidths = () => {
      if (cancelled) return;
      const targets: Array<{ el: SVGTextElement; targetW: number; baseFs: number }> = [];
      for (const el of textRefs.current.values()) {
        el.removeAttribute("textLength");
        el.removeAttribute("lengthAdjust");
        const baseFs = Number(el.dataset.baseFontSize || el.getAttribute("font-size") || "0");
        if (baseFs > 0) {
          el.setAttribute("font-size", String(baseFs));
        }
        const targetW = Number(el.dataset.targetWidth || "0");
        if (targetW > 0) targets.push({ el, targetW, baseFs });
      }

      const measurements: Array<{
        el: SVGTextElement;
        targetW: number;
        baseFs: number;
        natural: number;
      }> = [];
      for (const item of targets) {
        try {
          measurements.push({
            ...item,
            natural: item.el.getComputedTextLength(),
          });
        } catch {
          // Ignore detached SVG measurements
        }
      }

      if (isPdf) {
        for (const { el, targetW, natural } of measurements) {
          if (natural > 0 && Math.abs(natural - targetW) / targetW > 0.04) {
            el.setAttribute("textLength", String(targetW));
            el.setAttribute("lengthAdjust", "spacingAndGlyphs");
          }
        }
        return;
      }

      const shrunk: Array<{ el: SVGTextElement; targetW: number }> = [];
      for (const { el, targetW, baseFs, natural } of measurements) {
        if (natural > targetW * 1.02 && baseFs > 0) {
          const newFs = Math.max(
            baseFs * 0.72,
            baseFs * Math.min(1.0, targetW / natural / 0.96)
          );
          el.setAttribute("font-size", String(newFs));
          shrunk.push({ el, targetW });
        }
      }

      for (const { el, targetW } of shrunk) {
        try {
          const natural2 = el.getComputedTextLength();
          if (natural2 > targetW * 1.02) {
            const ratio2 = targetW / natural2;
            el.setAttribute("textLength", String(targetW));
            el.setAttribute("lengthAdjust", ratio2 >= 0.88 ? "spacing" : "spacingAndGlyphs");
          }
        } catch {
          // Ignore detached SVG measurements
        }
      }
    };

    fitWidths();
    const fontsReady = document.fonts?.ready;
    if (fontsReady) {
      void fontsReady.then(() => {
        fitWidths();
      });
    }
    const observer = new MutationObserver(() => {
      fitWidths();
    });
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ["data-font", "data-script", "data-auto-font"],
    });
    return () => {
      cancelled = true;
      observer.disconnect();
    };
  }, [isSvgFormat, previewFormat, page?.id, svgLines]);

  const handlePaneScroll = useCallback(
    (source: "scan" | "preview") => {
      if (!compareScan || !syncScroll) return;
      if (ignoreScrollRef.current === source) {
        ignoreScrollRef.current = null;
        return;
      }
      pendingScrollSourceRef.current = source;
      if (syncRafRef.current !== null) return;

      syncRafRef.current = window.requestAnimationFrame(() => {
        syncRafRef.current = null;
        const src = pendingScrollSourceRef.current;
        if (!src) return;
        const dst = src === "scan" ? "preview" : "scan";
        const srcEl = src === "scan" ? scanPaneRef.current : previewPaneRef.current;
        const dstEl = src === "scan" ? previewPaneRef.current : scanPaneRef.current;
        if (!srcEl || !dstEl) return;
        const srcMax = srcEl.scrollHeight - srcEl.clientHeight;
        const dstMax = dstEl.scrollHeight - dstEl.clientHeight;
        if (srcMax <= 0 || dstMax <= 0) return;
        ignoreScrollRef.current = dst;
        dstEl.scrollTop = (srcEl.scrollTop / srcMax) * dstMax;
      });
    },
    [compareScan, syncScroll]
  );

  if (!page) {
    return (
      <div className="empty-pane">
        <h3>{t.noPagesTitle}</h3>
        <p>{t.noPagesHint}</p>
      </div>
    );
  }

  const allText =
    effectiveDehyphenate && dehyphData
      ? dehyphData.regions.map((r) => r.text).filter(Boolean).join("\n\n")
      : page.regions
          .map((r) => r.lines.map((l) => l.text).filter(Boolean).join("\n"))
          .filter(Boolean)
          .join("\n\n");

  const isSourceActive =
    XML_FORMATS.has(previewFormat) ||
    ((previewFormat === "markdown" || previewFormat === "tei-lex0") &&
      sourceMode === "source");

  const copyPayload =
    isSourceActive && previewData?.content ? previewData.content : allText;

  async function handleCopy() {
    if (!copyPayload) return;
    try {
      await navigator.clipboard.writeText(copyPayload);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = copyPayload;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      document.body.removeChild(ta);
    }
    setCopied(true);
    onCopySuccess(t.copiedNotice);
    window.setTimeout(() => setCopied(false), 1800);
  }

  const pageImageUrl = apiUrl(`/api/pages/${encodeURIComponent(page.id)}/image`);
  const activeFmtOption = formatOptions.find((opt) => opt.value === previewFormat);
  const totalLinesOnPage = page.regions.reduce((acc, r) => acc + r.lines.length, 0);
  const paneFilename =
    previewData &&
    previewData.format === previewFormat &&
    previewData.page_id === page.id
      ? previewData.filename
      : defaultPreviewFilename(page.id, previewFormat);

  const renderSvgSheet = (mode: "reprint-pdf" | "pdf") => {
    const isPdfOverlay = mode === "pdf";
    const sheetClass = isPdfOverlay
      ? "preview-overlay-svg"
      : paper === "warm"
        ? "reprint-sheet-svg reprint-paper-warm"
        : "reprint-sheet-svg reprint-paper-white";

    const svgNode = (
      <svg
        className={sheetClass}
        viewBox={`0 0 ${page.width} ${page.height}`}
        style={isPdfOverlay ? undefined : { aspectRatio: `${page.width} / ${page.height}` }}
        role="img"
        aria-label={`${page.id} ${activeFmtOption?.label ?? mode}`}
      >
        {!isPdfOverlay && (
          <>
            <defs>
              {ornamentRegions.map(({ id, bbox: [bx0, by0, bx1, by1] }) => (
                <clipPath key={`clip-${id}`} id={`orn-clip-${page.id}-${id}`}>
                  <rect x={bx0} y={by0} width={bx1 - bx0} height={by1 - by0} />
                </clipPath>
              ))}
            </defs>
            {ornamentRegions.map(({ id }) => (
              <image
                key={`orn-${id}`}
                href={pageImageUrl}
                x={0}
                y={0}
                width={page.width}
                height={page.height}
                clipPath={`url(#orn-clip-${page.id}-${id})`}
                style={{ mixBlendMode: "multiply" }}
              />
            ))}
          </>
        )}

        {svgLines.map(({ line, x0, y0, x1, y1, baseY, fontSize, segments }) => {
          const isSelected = line.id === selectedLineId;
          const targetW = Math.max(8, x1 - x0);
          const lineCls = isSelected
            ? "reprint-svg-line selected"
            : "reprint-svg-line";
          const hitCls = isPdfOverlay
            ? pdfInspectLayer
              ? "reprint-line-hit pdf-line-hit"
              : "reprint-line-hit pdf-line-hit-clean"
            : "reprint-line-hit";
          const textCls =
            isPdfOverlay && !pdfInspectLayer
              ? "reprint-svg-text pdf-invisible-text archival-text"
              : "reprint-svg-text archival-text";

          return (
            <g
              key={line.id}
              data-line-id={line.id}
              className={lineCls}
              onClick={() => onSelectLine(line.id)}
              onDoubleClick={() => onOpenLineInStudio?.(line.id)}
              onMouseEnter={() => handleHoverLine(line.id)}
              onMouseLeave={() => handleHoverLine(null)}
            >
              <title>{onOpenLineInStudio ? t.previewEditHint : line.text}</title>
              <rect
                className={hitCls}
                x={x0}
                y={y0}
                width={targetW}
                height={Math.max(8, y1 - y0)}
                rx={3}
              />
              <text
                ref={(el) => setTextRef(line.id, el)}
                data-target-width={targetW}
                data-base-font-size={fontSize}
                x={x0}
                y={Math.max(fontSize, baseY)}
                fontSize={fontSize}
                className={textCls}
              >
                {segments.map((seg, idx) => (
                  <tspan
                    key={`${line.id}-seg-${idx}`}
                    fill={
                      isPdfOverlay
                        ? pdfInspectLayer
                          ? seg.fill === "#A92626"
                            ? "#A92626"
                            : "#1d4ed8"
                          : "transparent"
                        : seg.fill
                    }
                    fontFamily={seg.fontFamily}
                    fontWeight={seg.bold ? 700 : 400}
                    fontStyle={seg.italic ? "italic" : "normal"}
                    letterSpacing={seg.spaced ? "0.14em" : undefined}
                  >
                    {seg.text}
                  </tspan>
                ))}
              </text>
            </g>
          );
        })}
      </svg>
    );

    if (!isPdfOverlay) {
      return svgNode;
    }

    return (
      <div
        className="preview-canvas-stack"
        style={{ aspectRatio: `${page.width} / ${page.height}` }}
      >
        <img
          className="preview-scan-img"
          src={pageImageUrl}
          alt={page.id}
          width={page.width}
          height={page.height}
          decoding="async"
          draggable={false}
          style={pdfInspectLayer ? { opacity: 0.18 } : undefined}
        />
        {svgNode}
      </div>
    );
  };

  const renderLineRow = (
    line: {
      id: string;
      text: string;
      styles: ColorSpan[];
      reading_order?: number;
      status?: TextLine["status"];
    },
    extraClass = "reading-line archival-text",
    showGutter = true
  ) => {
    const isSel = line.id === selectedLineId;
    const cls = isSel ? `${extraClass} selected` : extraClass;
    return (
      <div
        key={line.id}
        data-line-id={line.id}
        onClick={() => onSelectLine(line.id)}
        onDoubleClick={() => onOpenLineInStudio?.(line.id)}
        onMouseEnter={() => handleHoverLine(line.id)}
        onMouseLeave={() => handleHoverLine(null)}
        title={t.previewEditHint}
        className={cls}
      >
        {showGutter && (
          <span
            className={`reading-gutter status-${line.status ?? "ok"} mono-num`}
          >
            {(line.reading_order ?? 0) + 1}
          </span>
        )}
        <span className="reading-line-body">
          {renderStyledLineText(line.text, line.styles, t.emptyLinePlaceholder)}
        </span>
      </div>
    );
  };

  const renderPreviewBody = () => {
    if (previewFormat === "reprint-pdf" || previewFormat === "pdf") {
      if (!allText && ornamentRegions.length === 0) {
        return (
          <article className="reading-sheet">
            <p className="reading-empty">{t.readingEmpty}</p>
          </article>
        );
      }
      return (
        <div className="preview-svg-wrap">{renderSvgSheet(previewFormat)}</div>
      );
    }

    if (SERVER_PREVIEW_FORMATS.has(previewFormat)) {
      if (previewLoading && !previewData) {
        return (
          <article className="reading-sheet">
            <p className="muted">{t.previewLoading}</p>
          </article>
        );
      }
      if (previewError) {
        return (
          <article className="reading-sheet">
            <p className="reading-empty">{previewError}</p>
          </article>
        );
      }
    }

    if (XML_FORMATS.has(previewFormat)) {
      return (
        <SourcePreviewSheet
          content={previewData?.content ?? ""}
          pageId={page.id}
          knownLineIds={knownLineIds}
          selectedLineId={selectedLineId}
          isXml={true}
          onSelectLine={onSelectLine}
          onHoverLine={handleHoverLine}
          onOpenLineInStudio={onOpenLineInStudio}
        />
      );
    }

    if (previewFormat === "markdown") {
      if (sourceMode === "source") {
        return (
          <SourcePreviewSheet
            content={previewData?.content ?? ""}
            pageId={page.id}
            knownLineIds={knownLineIds}
            selectedLineId={selectedLineId}
            isXml={false}
            onSelectLine={onSelectLine}
            onHoverLine={handleHoverLine}
            onOpenLineInStudio={onOpenLineInStudio}
          />
        );
      }
      return (
        <article className="reading-sheet md-sheet">
          <h1 className="md-h1">{projectName || "Typolith"}</h1>
          <h2 className="md-h2 mono-num">{page.id}</h2>
          {!allText ? (
            <p className="reading-empty">{t.readingEmpty}</p>
          ) : (
            page.regions.map((reg) => {
              const nonEmpty = reg.lines.filter((ln) => ln.text.trim());
              if (nonEmpty.length === 0) return null;
              const isHeading = reg.region_type === "heading";
              return (
                <section key={reg.id} className="md-region">
                  {isHeading ? (
                    <div className="md-h3">
                      {nonEmpty.map((ln) =>
                        renderLineRow(ln, "md-line md-heading-line archival-text", false)
                      )}
                    </div>
                  ) : effectiveDehyphenate && dehyphData ? (
                    <p className="reading-joined-para archival-text">
                      {renderStyledLineText(
                        dehyphData.regions.find((r) => r.region_id === reg.id)?.text ??
                          nonEmpty.map((l) => l.text).join(" "),
                        dehyphData.regions.find((r) => r.region_id === reg.id)?.styles ??
                          [],
                        t.emptyLinePlaceholder
                      )}
                    </p>
                  ) : (
                    nonEmpty.map((ln) =>
                      renderLineRow(ln, "md-line archival-text", false)
                    )
                  )}
                </section>
              );
            })
          )}
        </article>
      );
    }

    if (previewFormat === "tei-lex0") {
      if (sourceMode === "source") {
        return (
          <SourcePreviewSheet
            content={previewData?.content ?? ""}
            pageId={page.id}
            knownLineIds={knownLineIds}
            selectedLineId={selectedLineId}
            isXml={true}
            onSelectLine={onSelectLine}
            onHoverLine={handleHoverLine}
            onOpenLineInStudio={onOpenLineInStudio}
          />
        );
      }

      const lexHeaders = previewData?.headers ?? [];
      const lexFront = previewData?.front_lines ?? [];
      const lexEntries = previewData?.entries ?? [];

      return (
        <article className="reading-sheet lex-sheet">
          {lexHeaders.length > 0 && (
            <div className="lex-running-headers">
              {lexHeaders.map((hdr) => (
                <button
                  key={`hdr-${hdr.line_id}`}
                  type="button"
                  data-line-id={hdr.line_id}
                  className={
                    hdr.line_id === selectedLineId
                      ? "lex-header-pill selected"
                      : "lex-header-pill"
                  }
                  onClick={() => onSelectLine(hdr.line_id)}
                  onMouseEnter={() => handleHoverLine(hdr.line_id)}
                  onMouseLeave={() => handleHoverLine(null)}
                >
                  {hdr.text}
                </button>
              ))}
            </div>
          )}

          {lexEntries.length === 0 && (
            <div className="reading-dehyphen-banner">
              <span className="muted">{t.previewLexNoEntries}</span>
            </div>
          )}

          {lexFront.length > 0 && (
            <section className="lex-front-block">
              {lexFront.map((ln) =>
                renderLineRow(
                  { id: ln.line_id, text: ln.text, styles: ln.styles },
                  "lex-entry-line archival-text",
                  false
                )
              )}
            </section>
          )}

          <div className="lex-entries-list">
            {lexEntries.map((entry) => {
              const isHeadSel = entry.headword_line_id === selectedLineId;
              return (
                <section key={entry.id} className="lex-card">
                  <div
                    data-line-id={entry.headword_line_id}
                    className={isHeadSel ? "lex-card-head selected" : "lex-card-head"}
                    onClick={() => onSelectLine(entry.headword_line_id)}
                    onDoubleClick={() => onOpenLineInStudio?.(entry.headword_line_id)}
                    onMouseEnter={() => handleHoverLine(entry.headword_line_id)}
                    onMouseLeave={() => handleHoverLine(null)}
                    title={t.previewEditHint}
                  >
                    <span className="lex-headword archival-text">
                      {entry.headword}
                    </span>
                    {entry.rest_first_line && !effectiveDehyphenate && (
                      <span className="lex-head-rest archival-text">
                        {" "}
                        {renderStyledLineText(
                          entry.rest_first_line,
                          entry.rest_first_styles,
                          ""
                        )}
                      </span>
                    )}
                  </div>

                  {effectiveDehyphenate && entry.joined_text ? (
                    <p
                      className="lex-entry-joined archival-text"
                      onClick={() => onSelectLine(entry.headword_line_id)}
                    >
                      {renderStyledLineText(
                        entry.joined_text,
                        entry.joined_styles ?? [],
                        ""
                      )}
                    </p>
                  ) : (
                    entry.lines.length > 0 && (
                      <div className="lex-entry-lines">
                        {entry.lines.map((ln) =>
                          renderLineRow(
                            { id: ln.line_id, text: ln.text, styles: ln.styles },
                            "lex-entry-line archival-text",
                            false
                          )
                        )}
                      </div>
                    )
                  )}
                </section>
              );
            })}
          </div>
        </article>
      );
    }

    if (previewFormat === "docx") {
      return (
        <article className="docx-sheet">
          <div className="docx-doc-title">{projectName || "Typolith"}</div>
          <div className="docx-page-heading mono-num">{page.id}</div>
          {!allText ? (
            <p className="reading-empty">{t.readingEmpty}</p>
          ) : effectiveDehyphenate && dehyphData ? (
            <>
              <div className="reading-dehyphen-banner">
                <span className="cluster-reason-tag">
                  {t.structJoinsCount}: {dehyphData.total_joins}
                </span>
                <span className="muted">{t.structOriginalPreservedNote}</span>
              </div>
              {dehyphData.regions.map((reg) =>
                reg.region_type === "heading" ? (
                  <h3 key={reg.region_id} className="docx-region-heading archival-text">
                    {renderStyledLineText(reg.text, reg.styles, t.emptyLinePlaceholder)}
                  </h3>
                ) : (
                  <p key={reg.region_id} className="docx-para archival-text">
                    {renderStyledLineText(reg.text, reg.styles, t.emptyLinePlaceholder)}
                  </p>
                )
              )}
            </>
          ) : (
            page.regions.map((reg, idx) => {
              if (reg.region_type === "separator") {
                if (inlineSepIds.has(reg.id)) return null;
                return <hr key={reg.id} className="reading-separator" />;
              }
              const nonEmpty = reg.lines.filter((ln) => ln.text.trim());
              if (nonEmpty.length === 0) return null;
              const isHeading = reg.region_type === "heading";
              const isFootnote = reg.region_type === "footnote";
              const prevType = idx > 0 ? page.regions[idx - 1]?.region_type : null;
              const needFootnoteSep =
                isFootnote && prevType !== "footnote" && prevType !== "separator";
              return (
                <section
                  key={reg.id}
                  className={
                    isHeading
                      ? "docx-region docx-region-heading"
                      : isFootnote
                      ? "docx-region reading-region-footnote"
                      : "docx-region"
                  }
                >
                  {needFootnoteSep && <hr className="reading-separator reading-footnote-sep" />}
                  {nonEmpty.map((ln) => {
                    const row = renderLineRow(
                      ln,
                      isHeading
                        ? "docx-line docx-line-heading archival-text"
                        : "docx-line archival-text",
                      false
                    );
                    const sepIds = inlineBeforeLine.get(ln.id);
                    if (!sepIds || sepIds.length === 0) return row;
                    return (
                      <Fragment key={`wrap-${ln.id}`}>
                        {sepIds.map((sid) => (
                          <hr key={`sep-${sid}`} className="reading-separator" />
                        ))}
                        {row}
                      </Fragment>
                    );
                  })}
                </section>
              );
            })
          )}
        </article>
      );
    }

    // Default: html-reader
    return (
      <article className="reading-sheet">
        {!allText ? (
          <p className="reading-empty">{t.readingEmpty}</p>
        ) : effectiveDehyphenate && dehyphData ? (
          <>
            <div className="reading-dehyphen-banner">
              <span className="cluster-reason-tag">
                {t.structJoinsCount}: {dehyphData.total_joins}
              </span>
              <span className="muted">{t.structOriginalPreservedNote}</span>
            </div>
            {dehyphData.regions.map((reg) => (
              <section key={reg.region_id} className="reading-region">
                <p className="reading-joined-para archival-text">
                  {renderStyledLineText(
                    reg.text,
                    reg.styles,
                    t.emptyLinePlaceholder
                  )}
                </p>
              </section>
            ))}
          </>
        ) : (
          page.regions.map((reg, idx) => {
            if (reg.region_type === "separator") {
              if (inlineSepIds.has(reg.id)) return null;
              return <hr key={reg.id} className="reading-separator" />;
            }
            const isFootnote = reg.region_type === "footnote";
            const prevType = idx > 0 ? page.regions[idx - 1]?.region_type : null;
            const needFootnoteSep =
              isFootnote && prevType !== "footnote" && prevType !== "separator";
            return (
              <section
                key={reg.id}
                className={isFootnote ? "reading-region reading-region-footnote" : "reading-region"}
              >
                {needFootnoteSep && <hr className="reading-separator reading-footnote-sep" />}
                {reg.lines.map((line) => {
                  const sepIds = inlineBeforeLine.get(line.id);
                  if (!sepIds || sepIds.length === 0) return renderLineRow(line);
                  return (
                    <Fragment key={`wrap-${line.id}`}>
                      {sepIds.map((sid) => (
                        <hr key={`sep-${sid}`} className="reading-separator" />
                      ))}
                      {renderLineRow(line)}
                    </Fragment>
                  );
                })}
              </section>
            );
          })
        )}
      </article>
    );
  };

  const scanPaneNode = (
    <div className="preview-pane-shell">
      <div className="preview-pane-bar">
        <span>{t.previewScanPaneTitle}</span>
        <span className="mono-num muted">
          {page.width}×{page.height} · {totalLinesOnPage} {t.linesCount}
        </span>
      </div>
      <div
        ref={scanPaneRef}
        className="preview-pane-scroll preview-scan-scroll"
        onScroll={() => handlePaneScroll("scan")}
      >
        <div className="preview-svg-wrap">
          <div
            className="preview-canvas-stack"
            style={{ aspectRatio: `${page.width} / ${page.height}` }}
          >
            <img
              className="preview-scan-img"
              src={pageImageUrl}
              alt={page.id}
              width={page.width}
              height={page.height}
              decoding="async"
              draggable={false}
            />
            <svg
              className="preview-overlay-svg"
              viewBox={`0 0 ${page.width} ${page.height}`}
              role="img"
              aria-label={page.id}
            >
              {page.regions.flatMap((r) => r.lines).map((ln) => {
                const pts = ln.polygon.length > 0 ? ln.polygon : ln.baseline;
                if (pts.length === 0) return null;
                const pointsAttr = pts.map(([px, py]) => `${px},${py}`).join(" ");
                const isSel = ln.id === selectedLineId;
                return (
                  <polygon
                    key={`scan-hit-${ln.id}`}
                    data-line-id={ln.id}
                    points={pointsAttr}
                    className={
                      isSel ? "reprint-scan-poly selected" : "reprint-scan-poly"
                    }
                    onClick={() => onSelectLine(ln.id)}
                    onDoubleClick={() => onOpenLineInStudio?.(ln.id)}
                    onMouseEnter={() => handleHoverLine(ln.id)}
                    onMouseLeave={() => handleHoverLine(null)}
                  >
                    <title>{ln.text || t.emptyLinePlaceholder}</title>
                  </polygon>
                );
              })}
            </svg>
          </div>
        </div>
      </div>
    </div>
  );

  const previewPaneNode = (
    <div className="preview-pane-shell">
      <div className="preview-pane-bar">
        <span>{activeFmtOption?.label ?? previewFormat}</span>
        <span className="mono-num muted">{paneFilename}</span>
      </div>
      <div
        ref={previewPaneRef}
        className="preview-pane-scroll"
        onScroll={() => handlePaneScroll("preview")}
      >
        {renderPreviewBody()}
      </div>
    </div>
  );

  const showSourceSwitch =
    previewFormat === "markdown" || previewFormat === "tei-lex0";
  const showDehyphenBtn =
    DEHYPHEN_FORMATS.has(previewFormat) &&
    !(showSourceSwitch && sourceMode === "source" && previewFormat === "tei-lex0");
  const showFontControls = !isSvgFormat && !isSourceActive;
  const showFontFamilyPicker = !isSourceActive && previewFormat !== "pdf";

  return (
    <div ref={readingRootRef} className="reading-view">
      <div className="reading-header">
        <div className="reading-header-left">
          <div className="pager-group">
            <button
              type="button"
              className="mini-action-btn"
              disabled={pageIndex <= 0}
              onClick={onPrevPage}
              title={t.prevPage}
              aria-label={t.prevPage}
            >
              <ChevronLeft size={16} />
            </button>
            <span className="pager-counter mono-num">
              {pageIndex >= 0 ? pageIndex + 1 : 1}/{Math.max(1, totalPages)}
            </span>
            <button
              type="button"
              className="mini-action-btn"
              disabled={pageIndex < 0 || pageIndex >= totalPages - 1}
              onClick={onNextPage}
              title={t.nextPage}
              aria-label={t.nextPage}
            >
              <ChevronRight size={16} />
            </button>
          </div>
          <strong className="mono-num">{page.id}</strong>
          <span className="muted mono-num"> · {page.regions.length} reg.</span>
        </div>

        <div className="reading-header-actions">
          <div className="preview-format-picker">
            <CustomSelect<PagePreviewFormat>
              value={previewFormat}
              options={formatOptions}
              onChange={(fmt) => setPreviewFormat(fmt)}
              size="sm"
              ariaLabel={t.previewFormatLabel}
            />
          </div>

          {showFontFamilyPicker && (
            <div className="reading-font-picker" title={t.fontMenuTitle}>
              <Type size={14} className="font-picker-icon" aria-hidden="true" />
              <CustomSelect<FontPreset>
                value={fontPreset}
                options={fontOptions}
                onChange={onChangeFontPreset}
                size="sm"
                className="font-preset-select"
                ariaLabel={t.fontMenuTitle}
              />
            </div>
          )}

          <button
            type="button"
            className={compareScan ? "mini-action-btn active" : "mini-action-btn"}
            onClick={() => setCompareScan((prev) => !prev)}
            title={t.reprintCompareScan}
          >
            <Columns2 size={14} />
            <span>{t.reprintCompareScan}</span>
          </button>

          {compareScan && (
            <button
              type="button"
              className={syncScroll ? "mini-action-btn active" : "mini-action-btn"}
              onClick={() => setSyncScroll((prev) => !prev)}
              title={t.previewSyncScrollTip}
            >
              <Link2 size={14} />
              <span>{t.previewSyncScroll}</span>
            </button>
          )}

          {previewFormat === "reprint-pdf" && (
            <button
              type="button"
              className="mini-action-btn"
              onClick={() => setPaper((prev) => (prev === "warm" ? "white" : "warm"))}
              title={paper === "warm" ? t.reprintPaperWarm : t.reprintPaperWhite}
            >
              <span>{paper === "warm" ? t.reprintPaperWarm : t.reprintPaperWhite}</span>
            </button>
          )}

          {previewFormat === "pdf" && (
            <button
              type="button"
              className={pdfInspectLayer ? "mini-action-btn active" : "mini-action-btn"}
              onClick={() => setPdfInspectLayer((prev) => !prev)}
            >
              <span>
                {pdfInspectLayer
                  ? t.previewPdfOverlayStrong
                  : t.previewPdfOverlayDim}
              </span>
            </button>
          )}

          {showSourceSwitch && (
            <div className="reprint-seg-toggle" role="tablist">
              <button
                type="button"
                role="tab"
                aria-selected={sourceMode === "rendered"}
                className={
                  sourceMode === "rendered" ? "reprint-seg-btn active" : "reprint-seg-btn"
                }
                onClick={() => setSourceMode("rendered")}
              >
                {t.previewViewRendered}
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={sourceMode === "source"}
                className={
                  sourceMode === "source" ? "reprint-seg-btn active" : "reprint-seg-btn"
                }
                onClick={() => setSourceMode("source")}
              >
                {t.previewViewSource}
              </button>
            </div>
          )}

          {showDehyphenBtn && (
            <button
              type="button"
              className={dehyphenate ? "mini-action-btn active" : "mini-action-btn"}
              onClick={() => setDehyphenate((prev) => !prev)}
              title={t.readingDehyphenTip}
            >
              <WrapText size={14} />
              <span>{t.readingDehyphenBtn}</span>
            </button>
          )}

          {showFontControls && (
            <>
              <button
                type="button"
                className="mini-action-btn"
                onClick={() => onChangeFontSize(-2)}
                disabled={editorFontSize <= 17}
                title={t.fontSmaller}
              >
                <span>A−</span>
              </button>
              <button
                type="button"
                className="mini-action-btn"
                onClick={() => onChangeFontSize(2)}
                disabled={editorFontSize >= 30}
                title={t.fontLarger}
              >
                <span>A+</span>
              </button>
            </>
          )}

          {onExportPage && (
            <button
              type="button"
              className="tb-btn"
              disabled={busy || (!allText && ornamentRegions.length === 0)}
              onClick={() =>
                onExportPage(previewFormat, {
                  paper,
                  includeOrnaments: true,
                  dehyphenate: effectiveDehyphenate,
                })
              }
            >
              <Download size={14} />
              <span>{t.previewDownloadPage}</span>
            </button>
          )}

          <button
            type="button"
            className="tb-btn"
            disabled={!copyPayload}
            title={isSourceActive ? t.previewCopyCode : t.copyPageText}
            onClick={() => void handleCopy()}
          >
            {copied ? <Check size={15} /> : <Copy size={15} />}
            <span>{isSourceActive ? t.previewCopyCode : t.copyPageText}</span>
          </button>
        </div>
      </div>

      <div className="preview-stage">
        {compareScan ? (
          <div className="preview-split-stage">
            {scanPaneNode}
            {previewPaneNode}
          </div>
        ) : (
          <div className="preview-single-stage">{previewPaneNode}</div>
        )}
      </div>
    </div>
  );
}
