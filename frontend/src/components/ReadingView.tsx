import { Check, ChevronLeft, ChevronRight, Columns2, Copy, Download, WrapText } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { Messages } from "../i18n";
import { apiUrl } from "../platform";
import type { ColorSpan, DehyphenatedPageResponse, Page, Point, ReprintPaper, TextLine, TextRegion } from "../types";
import { renderStyledLineText } from "./VirtualizedLineList";

interface ReadingViewProps {
  page: Page | null;
  pageIndex: number;
  totalPages: number;
  editorFontSize: number;
  selectedLineId: string | null;
  busy?: boolean;
  t: Messages;
  onChangeFontSize: (delta: number) => void;
  onPrevPage: () => void;
  onNextPage: () => void;
  onSelectLine: (lineId: string) => void;
  onOpenLineInStudio?: (lineId: string) => void;
  onExportReprintPage?: (paper: ReprintPaper) => void;
  onCopySuccess: (msg: string) => void;
}

interface TextSegment {
  text: string;
  fill: string;
  bold: boolean;
  italic: boolean;
  spaced: boolean;
}

function getLineBbox(line: TextLine, pageW: number, pageH: number): [number, number, number, number] {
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

function getPolygonBbox(pts: Point[], pageW: number, pageH: number): [number, number, number, number] | null {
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

function computeMedian(values: number[]): number {
  if (values.length === 0) return 16;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return sorted[mid];
  return (sorted[mid - 1] + sorted[mid]) / 2;
}

function getRegionMedianHeight(region: TextRegion, pageW: number, pageH: number): number {
  const heights: number[] = [];
  for (const ln of region.lines) {
    if (!ln.text.trim()) continue;
    const [, y0, , y1] = getLineBbox(ln, pageW, pageH);
    heights.push(Math.max(8, y1 - y0));
  }
  return computeMedian(heights);
}

function splitLineSegments(line: TextLine, defaultFill: string): TextSegment[] {
  const text = line.text;
  const n = text.length;
  if (!text.trim()) return [];
  const valid: ColorSpan[] = line.styles
    .filter((sp) => sp.length > 0 && sp.offset < n)
    .map((sp) => ({
      ...sp,
      offset: Math.max(0, Math.min(n, sp.offset)),
      length: Math.max(0, Math.min(n, sp.offset + sp.length) - Math.max(0, Math.min(n, sp.offset))),
    }))
    .filter((sp) => sp.length > 0);

  if (valid.length === 0) {
    return [{ text: text.trim(), fill: defaultFill, bold: false, italic: false, spaced: false }];
  }

  const ptsSet = new Set<number>([0, n]);
  for (const sp of valid) {
    ptsSet.add(sp.offset);
    ptsSet.add(sp.offset + sp.length);
  }
  const pts = Array.from(ptsSet).sort((a, b) => a - b);
  const segs: TextSegment[] = [];
  for (let i = 0; i < pts.length - 1; i += 1) {
    const a = pts[i];
    const b = pts[i + 1];
    const chunk = text.slice(a, b);
    const active = valid.filter((sp) => sp.offset <= a && sp.offset + sp.length >= b);
    const rubric = active.find((sp) => sp.kind === "rubric");
    const bold = active.some((sp) => sp.kind === "bold");
    const italic = active.some((sp) => sp.kind === "italic");
    const spaced = active.some((sp) => sp.kind === "spaced");
    const fill = rubric ? rubric.color || "#A92626" : defaultFill;
    const prev = segs[segs.length - 1];
    if (prev && prev.fill === fill && prev.bold === bold && prev.italic === italic && prev.spaced === spaced) {
      prev.text += chunk;
    } else {
      segs.push({ text: chunk, fill, bold, italic, spaced });
    }
  }

  while (segs.length > 0 && !segs[0].text.trim()) segs.shift();
  if (segs.length > 0) segs[0].text = segs[0].text.trimStart();
  while (segs.length > 0 && !segs[segs.length - 1].text.trim()) segs.pop();
  if (segs.length > 0) segs[segs.length - 1].text = segs[segs.length - 1].text.trimEnd();
  return segs.filter((s) => s.text.length > 0);
}

export function ReadingView({
  page,
  pageIndex,
  totalPages,
  editorFontSize,
  selectedLineId,
  busy = false,
  t,
  onChangeFontSize,
  onPrevPage,
  onNextPage,
  onSelectLine,
  onOpenLineInStudio,
  onExportReprintPage,
  onCopySuccess,
}: ReadingViewProps) {
  const [copied, setCopied] = useState(false);
  const [layoutMode, setLayoutMode] = useState<"flow" | "reprint">("flow");
  const [paper, setPaper] = useState<ReprintPaper>("warm");
  const [compareScan, setCompareScan] = useState(false);
  const [dehyphenate, setDehyphenate] = useState(false);
  const [dehyphData, setDehypData] = useState<DehyphenatedPageResponse | null>(null);
  const [dehyphSig, setDehypSig] = useState<string>("");

  const pageSig = useMemo(
    () =>
      page
        ? `${page.id}::${page.regions.map((r) => r.lines.map((l) => l.text).join("|")).join(";")}`
        : "",
    [page]
  );

  useEffect(() => {
    if (!dehyphenate || !page || layoutMode !== "flow") return;
    if (dehyphData && dehyphSig === pageSig) return;
    let cancelled = false;
    fetch(apiUrl(`/api/pages/${encodeURIComponent(page.id)}/dehyphenated`))
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((payload: DehyphenatedPageResponse) => {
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
  }, [dehyphenate, layoutMode, page, pageSig, dehyphData, dehyphSig]);

  const textRefs = useRef<Map<string, SVGTextElement>>(new Map());
  const setTextRef = useCallback((lineId: string, el: SVGTextElement | null) => {
    if (el) {
      textRefs.current.set(lineId, el);
    } else {
      textRefs.current.delete(lineId);
    }
  }, []);

  const reprintLines = useMemo(() => {
    if (!page) return [];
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
      const defaultFill = reg.region_type === "drop-capital" ? "#A92626" : "#18181A";
      for (const line of reg.lines) {
        if (!line.text.trim()) continue;
        const segments = splitLineSegments(line, defaultFill);
        if (segments.length === 0) continue;
        const [x0, y0, x1, y1] = getLineBbox(line, page.width, page.height);
        const boxH = Math.max(8, y1 - y0);
        const effH = boxH > medianH * 1.45 || boxH < medianH * 0.65 ? boxH : medianH;
        const fontSize = Math.max(10, Math.min(300, effH * factor));
        const baseY = getBaselineY(line, y0, y1);
        out.push({ line, x0, y0, x1, y1, baseY, fontSize, segments });
      }
    }
    return out;
  }, [page]);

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

  useLayoutEffect(() => {
    if (layoutMode !== "reprint" || !page) return;
    let cancelled = false;

    const fitWidths = () => {
      if (cancelled) return;
      for (const el of textRefs.current.values()) {
        el.removeAttribute("textLength");
        el.removeAttribute("lengthAdjust");
        const targetW = Number(el.dataset.targetWidth || "0");
        if (targetW <= 0) continue;
        try {
          const natural = el.getComputedTextLength();
          if (natural > targetW * 1.02) {
            el.setAttribute("textLength", String(targetW));
            el.setAttribute("lengthAdjust", "spacingAndGlyphs");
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
    return () => {
      cancelled = true;
    };
  }, [layoutMode, page, paper, compareScan, reprintLines]);

  if (!page) {
    return (
      <div className="empty-pane">
        <h3>{t.noPagesTitle}</h3>
        <p>{t.noPagesHint}</p>
      </div>
    );
  }

  const allText =
    layoutMode === "flow" && dehyphenate && dehyphData
      ? dehyphData.regions.map((r) => r.text).filter(Boolean).join("\n\n")
      : page.regions
          .map((r) => r.lines.map((l) => l.text).filter(Boolean).join("\n"))
          .filter(Boolean)
          .join("\n\n");

  async function handleCopy() {
    if (!allText) return;
    try {
      await navigator.clipboard.writeText(allText);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = allText;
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

  const reprintSvg = (
    <svg
      className={paper === "warm" ? "reprint-sheet-svg reprint-paper-warm" : "reprint-sheet-svg reprint-paper-white"}
      viewBox={`0 0 ${page.width} ${page.height}`}
      style={{ aspectRatio: `${page.width} / ${page.height}` }}
      role="img"
      aria-label={`${page.id} ${t.readingModeReprint}`}
    >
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
          href={apiUrl(`/api/pages/${encodeURIComponent(page.id)}/image`)}
          x={0}
          y={0}
          width={page.width}
          height={page.height}
          clipPath={`url(#orn-clip-${page.id}-${id})`}
          style={{ mixBlendMode: "multiply" }}
        />
      ))}

      {reprintLines.map(({ line, x0, y0, x1, y1, baseY, fontSize, segments }) => {
        const isSelected = line.id === selectedLineId;
        const targetW = Math.max(8, x1 - x0);
        return (
          <g
            key={line.id}
            className={isSelected ? "reprint-svg-line selected" : "reprint-svg-line"}
            onClick={() => onSelectLine(line.id)}
            onDoubleClick={() => onOpenLineInStudio?.(line.id)}
          >
            <title>{onOpenLineInStudio ? t.readingDoubleClickHint : line.text}</title>
            <rect
              className="reprint-line-hit"
              x={x0}
              y={y0}
              width={targetW}
              height={Math.max(8, y1 - y0)}
              rx={3}
            />
            <text
              ref={(el) => setTextRef(line.id, el)}
              data-target-width={targetW}
              x={x0}
              y={Math.max(fontSize, baseY)}
              fontSize={fontSize}
              className="reprint-svg-text archival-text"
            >
              {segments.map((seg, idx) => (
                <tspan
                  key={`${line.id}-seg-${idx}`}
                  fill={seg.fill}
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

  return (
    <div className="reading-view">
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
          <div className="reprint-seg-toggle" role="tablist" aria-label={t.readingModeReprint}>
            <button
              type="button"
              role="tab"
              aria-selected={layoutMode === "flow"}
              className={layoutMode === "flow" ? "reprint-seg-btn active" : "reprint-seg-btn"}
              onClick={() => setLayoutMode("flow")}
            >
              {t.readingModeFlow}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={layoutMode === "reprint"}
              className={layoutMode === "reprint" ? "reprint-seg-btn active" : "reprint-seg-btn"}
              onClick={() => setLayoutMode("reprint")}
            >
              {t.readingModeReprint}
            </button>
          </div>

          {layoutMode === "reprint" ? (
            <>
              <button
                type="button"
                className={compareScan ? "mini-action-btn active" : "mini-action-btn"}
                onClick={() => setCompareScan((prev) => !prev)}
                title={t.reprintCompareScan}
              >
                <Columns2 size={14} />
                <span>{t.reprintCompareScan}</span>
              </button>
              <button
                type="button"
                className="mini-action-btn"
                onClick={() => setPaper((prev) => (prev === "warm" ? "white" : "warm"))}
                title={paper === "warm" ? t.reprintPaperWarm : t.reprintPaperWhite}
              >
                <span>{paper === "warm" ? t.reprintPaperWarm : t.reprintPaperWhite}</span>
              </button>
              {onExportReprintPage && (
                <button
                  type="button"
                  className="tb-btn"
                  disabled={busy || !allText}
                  onClick={() => onExportReprintPage(paper)}
                >
                  <Download size={14} />
                  <span>{t.reprintDownloadPdf}</span>
                </button>
              )}
            </>
          ) : (
            <>
              <button
                type="button"
                className={dehyphenate ? "mini-action-btn active" : "mini-action-btn"}
                onClick={() => setDehyphenate((prev) => !prev)}
                title={t.readingDehyphenTip}
              >
                <WrapText size={14} />
                <span>{t.readingDehyphenBtn}</span>
              </button>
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

          <button type="button" className="tb-btn" disabled={!allText} onClick={() => void handleCopy()}>
            {copied ? <Check size={15} /> : <Copy size={15} />}
            <span>{t.copyPageText}</span>
          </button>
        </div>
      </div>

      {layoutMode === "flow" ? (
        <article className="reading-sheet">
          {!allText ? (
            <p className="reading-empty">{t.readingEmpty}</p>
          ) : dehyphenate && dehyphData ? (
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
                    {renderStyledLineText(reg.text, reg.styles, t.emptyLinePlaceholder)}
                  </p>
                </section>
              ))}
            </>
          ) : (
            page.regions.map((reg) => (
              <section key={reg.id} className="reading-region">
                {reg.lines.map((line) => (
                  <div
                    key={line.id}
                    onClick={() => onSelectLine(line.id)}
                    onDoubleClick={() => onOpenLineInStudio?.(line.id)}
                    title={onOpenLineInStudio ? t.readingDoubleClickHint : undefined}
                    className={
                      line.id === selectedLineId ? "reading-line selected archival-text" : "reading-line archival-text"
                    }
                  >
                    <span className={`reading-gutter status-${line.status} mono-num`}>
                      {line.reading_order + 1}
                    </span>
                    <span className="reading-line-body">
                      {renderStyledLineText(line.text, line.styles, t.emptyLinePlaceholder)}
                    </span>
                  </div>
                ))}
              </section>
            ))
          )}
        </article>
      ) : (
        <div className="reprint-stage">
          {!allText && ornamentRegions.length === 0 ? (
            <div className="reading-sheet">
              <p className="reading-empty">{t.readingEmpty}</p>
            </div>
          ) : compareScan ? (
            <div className="reprint-side-by-side">
              <div className="reprint-pane">
                <svg
                  className="reprint-sheet-svg"
                  viewBox={`0 0 ${page.width} ${page.height}`}
                  style={{ aspectRatio: `${page.width} / ${page.height}` }}
                  role="img"
                  aria-label={page.id}
                >
                  <image
                    href={apiUrl(`/api/pages/${encodeURIComponent(page.id)}/image`)}
                    x={0}
                    y={0}
                    width={page.width}
                    height={page.height}
                  />
                  {page.regions.flatMap((r) => r.lines).map((ln) => {
                    const pts = ln.polygon.length > 0 ? ln.polygon : ln.baseline;
                    if (pts.length === 0) return null;
                    const pointsAttr = pts.map(([px, py]) => `${px},${py}`).join(" ");
                    const isSel = ln.id === selectedLineId;
                    return (
                      <polygon
                        key={`scan-hit-${ln.id}`}
                        points={pointsAttr}
                        className={isSel ? "reprint-scan-poly selected" : "reprint-scan-poly"}
                        onClick={() => onSelectLine(ln.id)}
                        onDoubleClick={() => onOpenLineInStudio?.(ln.id)}
                      />
                    );
                  })}
                </svg>
              </div>
              <div className="reprint-pane">{reprintSvg}</div>
            </div>
          ) : (
            <div className="reprint-single-wrap">{reprintSvg}</div>
          )}
        </div>
      )}
    </div>
  );
}
