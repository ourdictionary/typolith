import {
  ArrowDownFromLine,
  ArrowUpFromLine,
  ChevronLeft,
  ChevronRight,
  Columns2,
  Combine,
  Contrast,
  Eye,
  Hash,
  Loader2,
  Maximize,
  MousePointer2,
  MoveHorizontal,
  PenTool,
  PlusSquare,
  Rows2,
  ScanText,
  Sparkles,
  Spline,
  Trash2,
  Wand2,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Messages } from "../i18n";
import { pageImageUrl } from "../platform";
import type {
  CanvasImageView,
  CanvasTool,
  LineStatus,
  Page,
  PageScanStatus,
  Point,
  RegionType,
  ScanEnhanceMode,
  TextLine,
  TextRegion,
} from "../types";
import { CustomSelect, type SelectOption } from "./CustomSelect";

interface PageCanvasProps {
  page: Page | null;
  pageIndex: number;
  totalPages: number;
  verifiedCount: number;
  flaggedCount: number;
  selectedLineId: string | null;
  tool: CanvasTool;
  modalOpen?: boolean;
  scanStatus?: PageScanStatus | null;
  imageView?: CanvasImageView;
  imageVersion?: number;
  busy?: boolean;
  enhancing?: boolean;
  canFullProcess?: boolean;
  t: Messages;
  onChangeTool: (tool: CanvasTool) => void;
  onSelectLine: (lineId: string) => void;
  onPrevPage: () => void;
  onNextPage: () => void;
  onUpdateGeometry: (
    lineId: string,
    payload: { polygon?: Point[]; baseline?: Point[]; raise_top_delta?: number }
  ) => Promise<void>;
  onUpdateRegionType: (lineId: string, regionType: RegionType) => Promise<void>;
  onAddLine: (polygon: Point[]) => Promise<void>;
  onDeleteLine: (lineId: string) => Promise<void>;
  onSplitLine: (lineId: string, axis: "horizontal" | "vertical") => Promise<void>;
  onMergeLine: (lineId: string) => Promise<void>;
  onSegmentCurrent?: () => void;
  onFullProcessCurrent?: () => void;
  onChangeImageView?: (view: CanvasImageView) => void;
  onQuickEnhanceCurrent?: (mode: ScanEnhanceMode) => void;
  onOpenImport: () => void;
}

const REGION_STYLE: Record<RegionType, { color: string; stroke: string; fill: string }> = {
  paragraph: {
    color: "#1F446E",
    stroke: "rgba(31, 68, 110, 0.58)",
    fill: "rgba(31, 68, 110, 0.06)",
  },
  heading: {
    color: "#4F46E5",
    stroke: "rgba(79, 70, 229, 0.78)",
    fill: "rgba(79, 70, 229, 0.11)",
  },
  header: {
    color: "#0D9488",
    stroke: "rgba(13, 148, 136, 0.78)",
    fill: "rgba(13, 148, 136, 0.10)",
  },
  "page-number": {
    color: "#0284C7",
    stroke: "rgba(2, 132, 199, 0.78)",
    fill: "rgba(2, 132, 199, 0.10)",
  },
  marginalia: {
    color: "#7C3AED",
    stroke: "rgba(124, 58, 237, 0.78)",
    fill: "rgba(124, 58, 237, 0.11)",
  },
  footnote: {
    color: "#D97706",
    stroke: "rgba(217, 119, 6, 0.80)",
    fill: "rgba(217, 119, 6, 0.12)",
  },
  "drop-capital": {
    color: "#DC2626",
    stroke: "rgba(220, 38, 38, 0.80)",
    fill: "rgba(220, 38, 38, 0.11)",
  },
  ornament: {
    color: "#BE185D",
    stroke: "rgba(190, 24, 93, 0.75)",
    fill: "rgba(190, 24, 93, 0.10)",
  },
  table: {
    color: "#0F766E",
    stroke: "rgba(15, 118, 110, 0.78)",
    fill: "rgba(15, 118, 110, 0.10)",
  },
  separator: {
    color: "#64748B",
    stroke: "rgba(100, 116, 139, 0.78)",
    fill: "rgba(100, 116, 139, 0.10)",
  },
};

function getRegionLabels(t: Messages): Record<RegionType, { label: string; short: string }> {
  return {
    paragraph: { label: t.regionClassParagraph, short: t.regionShortParagraph },
    heading: { label: t.regionClassHeading, short: t.regionShortHeading },
    header: { label: t.regionClassHeader, short: t.regionShortHeader },
    "page-number": { label: t.regionClassPageNumber, short: t.regionShortPageNumber },
    marginalia: { label: t.regionClassMarginalia, short: t.regionShortMarginalia },
    footnote: { label: t.regionClassFootnote, short: t.regionShortFootnote },
    "drop-capital": { label: t.regionClassDropCapital, short: t.regionShortDropCapital },
    ornament: { label: t.regionClassOrnament, short: t.regionShortOrnament },
    table: { label: t.regionClassTable, short: t.regionShortTable },
    separator: { label: t.regionClassSeparator, short: t.regionShortSeparator },
  };
}

function normalizeRegionType(raw: string | undefined): RegionType {
  if (raw && raw in REGION_STYLE) {
    return raw as RegionType;
  }
  return "paragraph";
}

const STATUS_STYLE: Record<LineStatus, { stroke: string; fill: string }> = {
  ok: { stroke: "rgba(31, 68, 110, 0.55)", fill: "rgba(31, 68, 110, 0.06)" },
  low_conf: { stroke: "rgba(180, 83, 9, 0.88)", fill: "rgba(217, 119, 6, 0.14)" },
  disagree: { stroke: "rgba(169, 38, 38, 0.92)", fill: "rgba(185, 28, 28, 0.16)" },
  verified: { stroke: "rgba(33, 110, 78, 0.72)", fill: "rgba(33, 110, 78, 0.09)" },
};

function pointInPolygon(x: number, y: number, poly: Point[]): boolean {
  if (poly.length < 3) return false;
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i];
    const [xj, yj] = poly[j];
    const intersect = (yi > y) !== (yj > y) && x < ((xj - xi) * (y - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function PageCanvas({
  page,
  pageIndex,
  totalPages,
  verifiedCount,
  flaggedCount,
  selectedLineId,
  tool,
  modalOpen = false,
  scanStatus = null,
  imageView = "auto",
  imageVersion = 0,
  busy = false,
  enhancing = false,
  canFullProcess = false,
  t,
  onChangeTool,
  onSelectLine,
  onPrevPage,
  onNextPage,
  onUpdateGeometry,
  onUpdateRegionType,
  onAddLine,
  onDeleteLine,
  onSplitLine,
  onMergeLine,
  onSegmentCurrent,
  onFullProcessCurrent,
  onChangeImageView,
  onQuickEnhanceCurrent,
  onOpenImport,
}: PageCanvasProps) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const activeBmpRef = useRef<ImageBitmap | null>(null);

  const [bitmapEntry, setBitmapEntry] = useState<{ pageId: string; bmp: ImageBitmap } | null>(null);
  const bitmap = page && bitmapEntry?.pageId === page.id ? bitmapEntry.bmp : null;
  const [zoom, setZoom] = useState<number>(1.0);
  const [showPolygons, setShowPolygons] = useState(true);
  const [showBaselines, setShowBaselines] = useState(true);
  const [showOrder, setShowOrder] = useState(false);
  const [dimScan, setDimScan] = useState(false);

  const [spaceDown, setSpaceDown] = useState(false);
  const [hoveredLineId, setHoveredLineId] = useState<string | null>(null);
  const [draftPoly, setDraftPoly] = useState<Point[] | null>(null);
  const [draftBaseline, setDraftBaseline] = useState<Point[] | null>(null);
  const [drawBox, setDrawBox] = useState<{ x0: number; y0: number; x1: number; y1: number } | null>(
    null
  );

  const dragRef = useRef<
    | { kind: "pan"; startX: number; startY: number; scrollL: number; scrollT: number }
    | { kind: "vertex"; lineId: string; vertexIdx: number; poly: Point[] }
    | { kind: "baseline"; lineId: string; pointIdx: number; pts: Point[] }
    | { kind: "draw"; startX: number; startY: number }
    | null
  >(null);

  const allLines = useMemo<TextLine[]>(
    () => (page ? page.regions.flatMap((r) => r.lines) : []),
    [page]
  );

  const selectedLine = useMemo(
    () => allLines.find((l) => l.id === selectedLineId) ?? null,
    [allLines, selectedLineId]
  );

  const selectedLineRegion = useMemo<TextRegion | null>(() => {
    if (!page || !selectedLineId) return null;
    return page.regions.find((r) => r.lines.some((l) => l.id === selectedLineId)) ?? null;
  }, [page, selectedLineId]);

  const selectedRegionType = normalizeRegionType(selectedLineRegion?.region_type);

  const regionOptions = useMemo<Array<SelectOption<RegionType>>>(() => {
    const labels = getRegionLabels(t);
    return (Object.keys(REGION_STYLE) as RegionType[]).map((rtype) => ({
      value: rtype,
      label: labels[rtype].label,
    }));
  }, [t]);

  const hoveredLine = useMemo(
    () => (hoveredLineId ? allLines.find((l) => l.id === hoveredLineId) ?? null : null),
    [allLines, hoveredLineId]
  );

  useEffect(() => {
    setDraftPoly(null);
    setDraftBaseline(null);
    setHoveredLineId(null);
  }, [selectedLineId, page?.id]);

  // Space-to-pan modifier listener
  useEffect(() => {
    const isInput = (el: EventTarget | null) =>
      el instanceof HTMLElement &&
      (el.tagName === "INPUT" ||
        el.tagName === "TEXTAREA" ||
        el.tagName === "SELECT" ||
        Boolean(el.closest(".cm-editor")));
    const onDown = (e: KeyboardEvent) => {
      if (e.code === "Space" && !isInput(e.target)) {
        e.preventDefault();
        setSpaceDown(true);
      }
    };
    const onUp = (e: KeyboardEvent) => {
      if (e.code === "Space") setSpaceDown(false);
    };
    const onBlur = () => setSpaceDown(false);
    window.addEventListener("keydown", onDown);
    window.addEventListener("keyup", onUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onDown);
      window.removeEventListener("keyup", onUp);
      window.removeEventListener("blur", onBlur);
    };
  }, []);

  const fitWidth = useCallback(() => {
    if (!page || !scrollRef.current) return;
    if (scrollRef.current.clientWidth < 100) return;
    const availW = Math.max(240, scrollRef.current.clientWidth - 40);
    setZoom(clamp(+(availW / page.width).toFixed(3), 0.15, 3.0));
  }, [page]);

  const fitPage = useCallback(() => {
    if (!page || !scrollRef.current) return;
    if (scrollRef.current.clientWidth < 100 || scrollRef.current.clientHeight < 100) return;
    const availW = Math.max(240, scrollRef.current.clientWidth - 40);
    const availH = Math.max(240, scrollRef.current.clientHeight - 40);
    setZoom(clamp(+Math.min(availW / page.width, availH / page.height).toFixed(3), 0.15, 3.0));
  }, [page]);

  // Canvas view shortcuts (+/-/0/9 zoom, O polygons overlay)
  useEffect(() => {
    const onCanvasKey = (e: KeyboardEvent) => {
      if (modalOpen || e.ctrlKey || e.metaKey || e.altKey) return;
      const el = document.activeElement;
      const isEditable =
        el instanceof HTMLElement &&
        (el.tagName === "INPUT" ||
          el.tagName === "TEXTAREA" ||
          el.tagName === "SELECT" ||
          el.isContentEditable ||
          Boolean(el.closest(".cm-editor")));
      if (isEditable) return;
      if (e.key === "Escape" && tool !== "select" && !document.querySelector(".csel-menu")) {
        e.preventDefault();
        dragRef.current = null;
        setDrawBox(null);
        setDraftPoly(null);
        setDraftBaseline(null);
        onChangeTool("select");
        return;
      }
      if (e.key === "+" || e.key === "=") {
        e.preventDefault();
        setZoom((z) => clamp(+(z + 0.15).toFixed(2), 0.15, 3.0));
      } else if (e.key === "-" || e.key === "_") {
        e.preventDefault();
        setZoom((z) => clamp(+(z - 0.15).toFixed(2), 0.15, 3.0));
      } else if (e.key === "0") {
        e.preventDefault();
        fitWidth();
      } else if (e.key === "9") {
        e.preventDefault();
        fitPage();
      } else if (e.key.toLowerCase() === "o" || e.code === "KeyO") {
        e.preventDefault();
        setShowPolygons((v) => !v);
      }
    };
    window.addEventListener("keydown", onCanvasKey);
    return () => window.removeEventListener("keydown", onCanvasKey);
  }, [modalOpen, tool, onChangeTool, fitWidth, fitPage]);

  useEffect(() => {
    return () => {
      activeBmpRef.current?.close();
      activeBmpRef.current = null;
    };
  }, []);

  // Load bitmap for active page
  useEffect(() => {
    let cancelled = false;
    if (!page) {
      activeBmpRef.current?.close();
      activeBmpRef.current = null;
      setBitmapEntry(null);
      return;
    }
    const targetPageId = page.id;
    setBitmapEntry((prev) => (prev && prev.pageId === targetPageId ? prev : null));
    fetch(pageImageUrl(targetPageId, imageView, imageVersion))
      .then((res) => res.blob())
      .then((blob) => createImageBitmap(blob))
      .then((bmp) => {
        if (cancelled) {
          bmp.close();
          return;
        }
        if (activeBmpRef.current && activeBmpRef.current !== bmp) {
          activeBmpRef.current.close();
        }
        activeBmpRef.current = bmp;
        setBitmapEntry({ pageId: targetPageId, bmp });
      })
      .catch(() => {
        if (!cancelled) setBitmapEntry(null);
      });
    return () => {
      cancelled = true;
    };
  }, [page?.id, imageView, imageVersion]);

  // Auto-fit width when switching pages
  useEffect(() => {
    if (!page || !scrollRef.current) return;
    const raf = window.requestAnimationFrame(() => {
      fitWidth();
    });
    return () => window.cancelAnimationFrame(raf);
  }, [page?.id, fitWidth]);

  // Auto-scroll selected line into view smoothly
  useEffect(() => {
    if (!selectedLine || !scrollRef.current) return;
    const pts = selectedLine.polygon.length ? selectedLine.polygon : selectedLine.baseline;
    if (!pts.length) return;
    const minY = Math.min(...pts.map((p) => p[1])) * zoom;
    const maxY = Math.max(...pts.map((p) => p[1])) * zoom;
    const box = scrollRef.current;
    const margin = 48;
    if (minY < box.scrollTop + margin || maxY > box.scrollTop + box.clientHeight - margin) {
      box.scrollTo({
        top: Math.max(0, (minY + maxY) / 2 - box.clientHeight / 2),
        behavior: "smooth",
      });
    }
  }, [selectedLineId, page?.id]);

  // Retina HiDPI rendering
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !page || !bitmap || bitmap.width === 0 || bitmap.height === 0) return;
    const dpr = Math.min(2.5, window.devicePixelRatio || 1);
    const cssW = Math.max(1, Math.round(page.width * zoom));
    const cssH = Math.max(1, Math.round(page.height * zoom));
    canvas.style.width = `${cssW}px`;
    canvas.style.height = `${cssH}px`;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);

    if (dimScan) {
      ctx.globalAlpha = 0.72;
    }
    ctx.drawImage(bitmap, 0, 0, cssW, cssH);
    ctx.globalAlpha = 1.0;

    ctx.save();
    ctx.scale(zoom, zoom);

    const regionLabels = getRegionLabels(t);

    for (const region of page.regions) {
      const regType = normalizeRegionType(region.region_type);
      const regPalette = REGION_STYLE[regType];
      const regMeta = regionLabels[regType];

      if (
        showOrder &&
        (page.regions.length > 1 || regType !== "paragraph") &&
        region.polygon.length >= 3
      ) {
        const rxs = region.polygon.map((p) => p[0]);
        const rys = region.polygon.map((p) => p[1]);
        const rx0 = Math.min(...rxs);
        const ry0 = Math.min(...rys);
        const rx1 = Math.max(...rxs);
        const ry1 = Math.max(...rys);
        ctx.save();
        ctx.setLineDash([7 / zoom, 5 / zoom]);
        ctx.lineWidth = 1.4 / zoom;
        ctx.strokeStyle = regPalette.stroke;
        ctx.strokeRect(rx0, ry0, Math.max(1, rx1 - rx0), Math.max(1, ry1 - ry0));
        ctx.setLineDash([]);
        const rfSize = Math.max(10, Math.round(11 / zoom));
        ctx.font = `700 ${rfSize}px -apple-system, BlinkMacSystemFont, sans-serif`;
        const regLabel =
          regType === "paragraph" ? `Col ${region.reading_order + 1}` : regMeta.label;
        const rPad = 3 / zoom;
        const rtw = ctx.measureText(regLabel).width + rPad * 2;
        const rth = rfSize + rPad;
        const rby = Math.max(0, ry0 - rth - 2 / zoom);
        ctx.globalAlpha = 0.88;
        ctx.fillStyle = regPalette.color;
        ctx.fillRect(rx0, rby, rtw, rth);
        ctx.globalAlpha = 1.0;
        ctx.fillStyle = "#FFFFFF";
        ctx.fillText(regLabel, rx0 + rPad, rby + rfSize);
        ctx.restore();
      }

      for (const line of region.lines) {
        const isSelected = line.id === selectedLineId;
        const poly = isSelected && draftPoly ? draftPoly : line.polygon;
        const basePts = isSelected && draftBaseline ? draftBaseline : line.baseline;
        const palette = STATUS_STYLE[line.status] ?? STATUS_STYLE.ok;
        const useRegionTint = regType !== "paragraph" && line.status === "ok";

        if (showPolygons && poly.length >= 2) {
          ctx.beginPath();
          ctx.moveTo(poly[0][0], poly[0][1]);
          for (let i = 1; i < poly.length; i++) {
            ctx.lineTo(poly[i][0], poly[i][1]);
          }
          ctx.closePath();
          ctx.fillStyle = isSelected
            ? "rgba(31, 68, 110, 0.20)"
            : useRegionTint
              ? regPalette.fill
              : palette.fill;
          ctx.fill();
          ctx.lineWidth = (isSelected ? 2.5 : 1.3) / zoom;
          ctx.strokeStyle = isSelected
            ? "#1F446E"
            : useRegionTint
              ? regPalette.stroke
              : palette.stroke;
          ctx.stroke();

          // Colored left-edge bar marks non-paragraph regions without hiding line status
          if (regType !== "paragraph") {
            const lxs = poly.map((p) => p[0]);
            const lys = poly.map((p) => p[1]);
            const lx0 = Math.min(...lxs);
            const ly0 = Math.min(...lys);
            const ly1 = Math.max(...lys);
            ctx.fillStyle = regPalette.color;
            ctx.fillRect(lx0, ly0, Math.max(2.5 / zoom, 2), Math.max(1, ly1 - ly0));
          }
        }

        if (showBaselines && basePts.length >= 2) {
          ctx.beginPath();
          ctx.moveTo(basePts[0][0], basePts[0][1]);
          for (let i = 1; i < basePts.length; i++) {
            ctx.lineTo(basePts[i][0], basePts[i][1]);
          }
          ctx.lineWidth = (isSelected ? 2.4 : 1.4) / zoom;
          ctx.strokeStyle = isSelected ? "#A92626" : "rgba(169, 38, 38, 0.55)";
          ctx.stroke();
        }

        if (showOrder && poly.length >= 1) {
          const lx = Math.min(...poly.map((p) => p[0]));
          const ly = Math.min(...poly.map((p) => p[1]));
          const lyMax = Math.max(...poly.map((p) => p[1]));
          const fontSize = Math.max(10, Math.round(11 / zoom));
          ctx.font = `600 ${fontSize}px -apple-system, BlinkMacSystemFont, sans-serif`;
          const label =
            regType === "paragraph"
              ? String(line.reading_order + 1)
              : `${line.reading_order + 1} · ${regMeta.short}`;
          const pad = 3 / zoom;
          const tw = ctx.measureText(label).width + pad * 2;
          const th = fontSize + pad;
          const marginRoom = lx >= tw + 4 / zoom;
          const bx = marginRoom ? lx - tw - 4 / zoom : Math.max(2 / zoom, lx);
          const by = marginRoom
            ? Math.max(0, ly + Math.max(0, (lyMax - ly - th) * 0.5))
            : Math.max(0, ly - th);
          ctx.save();
          ctx.globalAlpha = 0.88;
          ctx.fillStyle = isSelected
            ? "#1F446E"
            : regType !== "paragraph"
              ? regPalette.color
              : "rgba(23, 23, 26, 0.78)";
          ctx.fillRect(bx, by, tw, th);
          ctx.globalAlpha = 1.0;
          ctx.fillStyle = "#FFFFFF";
          ctx.fillText(label, bx + pad, by + fontSize);
          ctx.restore();
        }

        // Vertex and baseline handles in Edit mode
        if (isSelected && tool === "edit") {
          if (poly.length >= 3) {
            const r = 5.5 / zoom;
            for (const [vx, vy] of poly) {
              ctx.beginPath();
              ctx.arc(vx, vy, r, 0, Math.PI * 2);
              ctx.fillStyle = "#FFFFFF";
              ctx.fill();
              ctx.lineWidth = 2 / zoom;
              ctx.strokeStyle = "#A92626";
              ctx.stroke();
            }
          }
          if (basePts.length >= 2) {
            const hs = 9 / zoom;
            for (const [bx, by] of basePts) {
              ctx.fillStyle = "#A92626";
              ctx.fillRect(bx - hs / 2, by - hs / 2, hs, hs);
              ctx.lineWidth = 1.6 / zoom;
              ctx.strokeStyle = "#FFFFFF";
              ctx.strokeRect(bx - hs / 2, by - hs / 2, hs, hs);
            }
          }
        }
      }
    }

    if (drawBox) {
      const rx = Math.min(drawBox.x0, drawBox.x1);
      const ry = Math.min(drawBox.y0, drawBox.y1);
      const rw = Math.abs(drawBox.x1 - drawBox.x0);
      const rh = Math.abs(drawBox.y1 - drawBox.y0);
      ctx.fillStyle = "rgba(31, 68, 110, 0.18)";
      ctx.fillRect(rx, ry, rw, rh);
      ctx.lineWidth = 2 / zoom;
      ctx.setLineDash([6 / zoom, 4 / zoom]);
      ctx.strokeStyle = "#1F446E";
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.setLineDash([]);
    }

    ctx.restore();
  }, [
    page,
    bitmap,
    selectedLineId,
    draftPoly,
    draftBaseline,
    drawBox,
    zoom,
    tool,
    showPolygons,
    showBaselines,
    showOrder,
    dimScan,
    t,
  ]);

  function toPageCoords(evt: React.MouseEvent<HTMLCanvasElement>): Point {
    const rect = canvasRef.current!.getBoundingClientRect();
    const x = clamp(Math.round((evt.clientX - rect.left) / zoom), 0, page?.width ?? 0);
    const y = clamp(Math.round((evt.clientY - rect.top) / zoom), 0, page?.height ?? 0);
    return [x, y];
  }

  function handleMouseDown(evt: React.MouseEvent<HTMLCanvasElement>) {
    if (!page || !canvasRef.current || !scrollRef.current) return;

    // Middle mouse or Spacebar pan
    if (evt.button === 1 || spaceDown) {
      evt.preventDefault();
      dragRef.current = {
        kind: "pan",
        startX: evt.clientX,
        startY: evt.clientY,
        scrollL: scrollRef.current.scrollLeft,
        scrollT: scrollRef.current.scrollTop,
      };
      return;
    }

    if (evt.button !== 0) return;
    const [px, py] = toPageCoords(evt);

    if (tool === "draw") {
      dragRef.current = { kind: "draw", startX: px, startY: py };
      setDrawBox({ x0: px, y0: py, x1: px, y1: py });
      return;
    }

    if (tool === "edit" && selectedLine) {
      const hitRadius = 11 / zoom;
      if (selectedLine.baseline.length >= 2) {
        const bIdx = selectedLine.baseline.findIndex(
          ([bx, by]) => Math.hypot(bx - px, by - py) <= hitRadius
        );
        if (bIdx >= 0) {
          dragRef.current = {
            kind: "baseline",
            lineId: selectedLine.id,
            pointIdx: bIdx,
            pts: selectedLine.baseline.map((pt) => [pt[0], pt[1]] as Point),
          };
          setDraftBaseline(selectedLine.baseline);
          return;
        }
      }
      if (selectedLine.polygon.length >= 3) {
        const idx = selectedLine.polygon.findIndex(
          ([vx, vy]) => Math.hypot(vx - px, vy - py) <= hitRadius
        );
        if (idx >= 0) {
          dragRef.current = {
            kind: "vertex",
            lineId: selectedLine.id,
            vertexIdx: idx,
            poly: selectedLine.polygon.map((pt) => [pt[0], pt[1]] as Point),
          };
          setDraftPoly(selectedLine.polygon);
          return;
        }
      }
    }

    for (const line of allLines) {
      if (pointInPolygon(px, py, line.polygon)) {
        onSelectLine(line.id);
        return;
      }
    }
  }

  function handleMouseMove(evt: React.MouseEvent<HTMLCanvasElement>) {
    const d = dragRef.current;
    if (!page) return;
    if (!d) {
      if (tool === "select" && !spaceDown) {
        const [px, py] = toPageCoords(evt);
        const hit = allLines.find((line) => pointInPolygon(px, py, line.polygon));
        const nextHit = hit?.id ?? null;
        setHoveredLineId((prev) => (prev === nextHit ? prev : nextHit));
      } else if (hoveredLineId !== null) {
        setHoveredLineId(null);
      }
      return;
    }
    if (d.kind === "pan" && scrollRef.current) {
      scrollRef.current.scrollLeft = d.scrollL - (evt.clientX - d.startX);
      scrollRef.current.scrollTop = d.scrollT - (evt.clientY - d.startY);
      return;
    }
    if (d.kind === "draw") {
      const [px, py] = toPageCoords(evt);
      setDrawBox({ x0: d.startX, y0: d.startY, x1: px, y1: py });
      return;
    }
    if (d.kind === "vertex") {
      const [px, py] = toPageCoords(evt);
      const next = d.poly.map((pt, idx) => (idx === d.vertexIdx ? ([px, py] as Point) : pt));
      d.poly = next;
      setDraftPoly(next);
      return;
    }
    if (d.kind === "baseline") {
      const [px, py] = toPageCoords(evt);
      const next = d.pts.map((pt, idx) => (idx === d.pointIdx ? ([px, py] as Point) : pt));
      d.pts = next;
      setDraftBaseline(next);
    }
  }

  async function handleMouseUp() {
    const d = dragRef.current;
    dragRef.current = null;
    if (!d) return;

    if (d.kind === "vertex") {
      const finalPoly = d.poly;
      setDraftPoly(null);
      await onUpdateGeometry(d.lineId, { polygon: finalPoly });
      return;
    }

    if (d.kind === "baseline") {
      const finalBaseline = d.pts;
      setDraftBaseline(null);
      await onUpdateGeometry(d.lineId, { baseline: finalBaseline });
      return;
    }

    if (d.kind === "draw" && drawBox) {
      const x0 = Math.min(drawBox.x0, drawBox.x1);
      const x1 = Math.max(drawBox.x0, drawBox.x1);
      const y0 = Math.min(drawBox.y0, drawBox.y1);
      const y1 = Math.max(drawBox.y0, drawBox.y1);
      setDrawBox(null);
      if (x1 - x0 >= 16 && y1 - y0 >= 10) {
        await onAddLine([
          [x0, y0],
          [x1, y0],
          [x1, y1],
          [x0, y1],
        ]);
        onChangeTool("select");
      }
    }
  }

  function handleWheel(evt: React.WheelEvent<HTMLDivElement>) {
    if (evt.ctrlKey || evt.metaKey) {
      evt.preventDefault();
      const factor = evt.deltaY < 0 ? 1.09 : 0.92;
      setZoom((z) => clamp(+(z * factor).toFixed(3), 0.15, 3.0));
    }
  }

  if (!page) {
    return (
      <div className="empty-pane">
        <div className="empty-card">
          <h3>{t.noPagesTitle}</h3>
          <p>{t.noPagesHint}</p>
          <div className="empty-steps">
            <span className="empty-step">{t.onboardStep1}</span>
            <span className="empty-step">{t.onboardStep2}</span>
            <span className="empty-step">{t.onboardStep3}</span>
          </div>
          <button type="button" className="btn-primary" onClick={onOpenImport}>
            {t.importMore}
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="canvas-pane">
      <div className="canvas-top-strip">
        <div className="canvas-page-info">
          <div className="pager-group">
            <button
              type="button"
              className="mini-action-btn"
              disabled={pageIndex <= 0}
              onClick={onPrevPage}
              data-tooltip={t.prevPage}
              aria-label={t.prevPage}
            >
              <ChevronLeft size={17} />
            </button>
            <span className="pager-counter mono-num">
              {pageIndex >= 0 ? pageIndex + 1 : 1}/{Math.max(1, totalPages)}
            </span>
            <button
              type="button"
              className="mini-action-btn"
              disabled={pageIndex < 0 || pageIndex >= totalPages - 1}
              onClick={onNextPage}
              data-tooltip={t.nextPage}
              aria-label={t.nextPage}
            >
              <ChevronRight size={17} />
            </button>
          </div>
          <strong className="mono-num" data-tooltip={`${page.width}×${page.height} px`}>
            {page.id}
          </strong>
          <span className="muted mono-num canvas-page-dims">
            {page.width}×{page.height}
          </span>
          {allLines.length > 0 && (
            <span className="page-mini-stat mono-num">
              {verifiedCount}/{allLines.length} {t.verifiedOf}
              {flaggedCount > 0 && (
                <span className="text-disagree">
                  {" "}· {flaggedCount} {t.flaggedCount}
                </span>
              )}
            </span>
          )}
          {scanStatus?.enhanced && onChangeImageView && (
            <div className="canvas-view-toggle" role="group" aria-label={t.scanViewCleaned}>
              <button
                type="button"
                className={imageView === "original" ? "canvas-view-btn active" : "canvas-view-btn"}
                onClick={() => onChangeImageView("original")}
              >
                {t.scanViewOriginal}
              </button>
              <button
                type="button"
                className={
                  imageView !== "original" && scanStatus.mode !== "deep"
                    ? "canvas-view-btn active"
                    : "canvas-view-btn"
                }
                disabled={busy || (!onQuickEnhanceCurrent && scanStatus.mode !== "light")}
                onClick={() => {
                  if (scanStatus.mode === "light") {
                    onChangeImageView("enhanced");
                  } else {
                    onQuickEnhanceCurrent?.("light");
                  }
                }}
                data-tooltip={t.scanEnhanceLightTip}
              >
                {t.scanModeLightBtn}
              </button>
              <button
                type="button"
                className={
                  imageView !== "original" && scanStatus.mode === "deep"
                    ? "canvas-view-btn active"
                    : "canvas-view-btn"
                }
                disabled={busy || (!onQuickEnhanceCurrent && scanStatus.mode !== "deep")}
                onClick={() => {
                  if (scanStatus.mode === "deep") {
                    onChangeImageView("enhanced");
                  } else {
                    onQuickEnhanceCurrent?.("deep");
                  }
                }}
                data-tooltip={t.scanEnhanceDeepTip}
              >
                {t.scanModeDeepBtn}
              </button>
            </div>
          )}
          {!scanStatus?.enhanced &&
            scanStatus?.recommended_mode &&
            scanStatus.recommended_mode !== "none" &&
            onQuickEnhanceCurrent && (
              <button
                type="button"
                className="scan-hint-chip"
                disabled={busy}
                onClick={() => onQuickEnhanceCurrent(scanStatus.recommended_mode === "deep" ? "deep" : "light")}
                data-tooltip={scanStatus.recommended_mode === "deep" ? t.scanEnhanceDeepTip : t.scanEnhanceLightTip}
              >
                <Wand2 size={12} />
                <span>
                  {scanStatus.issues.includes("bleedthrough")
                    ? t.scanHintBleed
                    : scanStatus.issues.includes("dark")
                      ? t.scanHintDark
                      : t.scanHintShadows}
                </span>
                <strong>
                  ·{" "}
                  {scanStatus.recommended_mode === "deep"
                    ? t.scanHintActionDeep
                    : t.scanHintActionLight}
                </strong>
              </button>
            )}
          {tool !== "select" && (
            <div className="tool-hint-group">
              <span className="tool-hint-pill">{tool === "draw" ? t.drawHint : t.editHint}</span>
              <button
                type="button"
                className="tool-exit-btn"
                onClick={() => {
                  dragRef.current = null;
                  setDrawBox(null);
                  setDraftPoly(null);
                  setDraftBaseline(null);
                  onChangeTool("select");
                }}
              >
                {t.exitToolBtn} (Esc)
              </button>
            </div>
          )}
        </div>

        {selectedLine && (
          <div className="canvas-line-actions">
            <CustomSelect
              size="sm"
              className="canvas-region-select"
              value={selectedRegionType}
              options={regionOptions}
              onChange={(nextType) => void onUpdateRegionType(selectedLine.id, nextType)}
              ariaLabel={t.regionClassLabel}
              tooltip={t.regionClassTip}
            />
            <button
              type="button"
              className="mini-action-btn"
              onClick={() => void onUpdateGeometry(selectedLine.id, { raise_top_delta: 8 })}
              data-tooltip={t.raiseTopTip}
            >
              <ArrowUpFromLine size={16} />
              <span>{t.raiseTopBtn}</span>
            </button>
            <button
              type="button"
              className="mini-action-btn"
              onClick={() => void onUpdateGeometry(selectedLine.id, { raise_top_delta: -8 })}
              data-tooltip={t.lowerTopTip}
            >
              <ArrowDownFromLine size={16} />
              <span>{t.lowerTopBtn}</span>
            </button>
            <button
              type="button"
              className="mini-action-btn"
              onClick={() => void onSplitLine(selectedLine.id, "horizontal")}
              data-tooltip={t.splitHorizBtn}
              aria-label={t.splitHorizBtn}
            >
              <Rows2 size={16} />
            </button>
            <button
              type="button"
              className="mini-action-btn"
              onClick={() => void onSplitLine(selectedLine.id, "vertical")}
              data-tooltip={t.splitVertBtn}
              aria-label={t.splitVertBtn}
            >
              <Columns2 size={16} />
            </button>
            <button
              type="button"
              className="mini-action-btn"
              disabled={allLines[allLines.length - 1]?.id === selectedLine.id}
              onClick={() => void onMergeLine(selectedLine.id)}
              data-tooltip={t.mergeNextBtn}
              aria-label={t.mergeNextBtn}
            >
              <Combine size={16} />
            </button>
            <button
              type="button"
              className="mini-action-btn danger"
              onClick={() => void onDeleteLine(selectedLine.id)}
              data-tooltip={t.deleteLineBtn}
            >
              <Trash2 size={16} />
            </button>
          </div>
        )}
      </div>

      <div ref={scrollRef} className="canvas-scroll" onWheel={handleWheel}>
        <canvas
          ref={canvasRef}
          className={`page-canvas tool-${tool} ${spaceDown ? "panning" : ""}`}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={() => void handleMouseUp()}
          onMouseLeave={() => {
            setHoveredLineId(null);
            if (dragRef.current?.kind === "pan") dragRef.current = null;
          }}
        />
      </div>

      {allLines.length === 0 && (onFullProcessCurrent || onSegmentCurrent) && (
        <div className="canvas-empty-cta-group">
          {canFullProcess && onFullProcessCurrent && (
            <button
              type="button"
              className="btn-primary canvas-empty-cta-btn"
              disabled={busy}
              data-tooltip={t.processPageFullTip}
              onClick={onFullProcessCurrent}
            >
              <Sparkles size={16} />
              <span>{t.processPageFullBtn}</span>
            </button>
          )}
          {onSegmentCurrent && (
            <button
              type="button"
              className={canFullProcess && onFullProcessCurrent ? "tb-btn canvas-empty-cta-secondary" : "btn-primary canvas-empty-cta-btn"}
              disabled={busy}
              onClick={onSegmentCurrent}
            >
              <ScanText size={16} />
              <span>{canFullProcess && onFullProcessCurrent ? t.segmentOnlyBtn : t.segmentNowBtn}</span>
            </button>
          )}
        </div>
      )}

      {hoveredLine && !drawBox && (
        <div className="canvas-hover-pill" aria-hidden="true">
          <span className="mono-num muted">#{hoveredLine.reading_order + 1}</span>
          <span className="archival-text canvas-hover-text">
            {hoveredLine.text || t.emptyLinePlaceholder}
          </span>
        </div>
      )}

      {/* Docked tactile bottom toolbar (always below page scan) */}
      <div className="canvas-bottom-dock" role="toolbar" aria-label="Canvas controls">
        <div className="hud-group">
          <button
            type="button"
            className={tool === "select" ? "hud-btn hud-tool-btn active" : "hud-btn hud-tool-btn"}
            onClick={() => onChangeTool("select")}
            data-tooltip={t.toolSelect}
          >
            <MousePointer2 size={17} />
            <span className="hud-tool-label">{t.toolSelectShort}</span>
          </button>
          <button
            type="button"
            className={tool === "edit" ? "hud-btn hud-tool-btn active" : "hud-btn hud-tool-btn"}
            onClick={() => onChangeTool("edit")}
            data-tooltip={t.toolEdit}
          >
            <PenTool size={17} />
            <span className="hud-tool-label">{t.toolEditShort}</span>
          </button>
          <button
            type="button"
            className={tool === "draw" ? "hud-btn hud-tool-btn active" : "hud-btn hud-tool-btn"}
            onClick={() => onChangeTool("draw")}
            data-tooltip={t.toolDraw}
          >
            <PlusSquare size={17} />
            <span className="hud-tool-label">{t.toolDrawShort}</span>
          </button>
        </div>

        <div className="hud-sep" />

        <div className="hud-group">
          <button
            type="button"
            className="hud-btn"
            onClick={() => setZoom((z) => clamp(+(z - 0.15).toFixed(2), 0.15, 3.0))}
            data-tooltip={t.zoomOutTip}
            aria-label={t.zoomOutTip}
          >
            <ZoomOut size={17} />
          </button>
          <button
            type="button"
            className="hud-zoom mono-num"
            onClick={fitWidth}
            data-tooltip={t.zoomResetFit}
          >
            {Math.round(zoom * 100)}%
          </button>
          <button
            type="button"
            className="hud-btn"
            onClick={() => setZoom((z) => clamp(+(z + 0.15).toFixed(2), 0.15, 3.0))}
            data-tooltip={t.zoomInTip}
            aria-label={t.zoomInTip}
          >
            <ZoomIn size={17} />
          </button>
          <button type="button" className="hud-btn" onClick={fitWidth} data-tooltip={t.zoomFitWidth}>
            <MoveHorizontal size={16} />
          </button>
          <button type="button" className="hud-btn" onClick={fitPage} data-tooltip={t.zoomFitPage}>
            <Maximize size={16} />
          </button>
        </div>

        <div className="hud-sep" />

        <div className="hud-group">
          <button
            type="button"
            className={showPolygons ? "hud-btn active" : "hud-btn"}
            onClick={() => setShowPolygons((v) => !v)}
            data-tooltip={t.layerPolygons}
          >
            <Eye size={17} />
          </button>
          <button
            type="button"
            className={showBaselines ? "hud-btn active" : "hud-btn"}
            onClick={() => setShowBaselines((v) => !v)}
            data-tooltip={t.layerBaselines}
          >
            <Spline size={17} />
          </button>
          <button
            type="button"
            className={showOrder ? "hud-btn active" : "hud-btn"}
            onClick={() => setShowOrder((v) => !v)}
            data-tooltip={t.layerOrder}
          >
            <Hash size={17} />
          </button>
          <button
            type="button"
            className={dimScan ? "hud-btn active" : "hud-btn"}
            onClick={() => setDimScan((v) => !v)}
            data-tooltip={t.layerDim}
          >
            <Contrast size={17} />
          </button>
        </div>

        {onQuickEnhanceCurrent && (() => {
          const isCleanedVisible = Boolean(scanStatus?.enhanced && imageView !== "original");
          return (
            <>
              <div className="hud-sep" />
              <div className="hud-group">
                <button
                  type="button"
                  className={isCleanedVisible ? "hud-btn hud-tool-btn active" : "hud-btn hud-tool-btn"}
                  disabled={busy}
                  aria-pressed={isCleanedVisible}
                  onClick={() => {
                    if (scanStatus?.enhanced && imageView === "original" && onChangeImageView) {
                      onChangeImageView("enhanced");
                    } else if (scanStatus?.enhanced) {
                      onQuickEnhanceCurrent("off");
                    } else {
                      const targetMode = scanStatus?.recommended_mode === "deep" ? "deep" : "light";
                      onQuickEnhanceCurrent(targetMode);
                    }
                  }}
                  data-tooltip={isCleanedVisible ? t.quickScanRevertTip : t.quickScanEnhanceTip}
                  aria-label={isCleanedVisible ? t.quickScanRevertTip : t.quickScanEnhanceTip}
                >
                  {enhancing ? <Loader2 size={16} className="spin" /> : <Wand2 size={16} />}
                  <span className="hud-tool-label">{t.quickScanBtn}</span>
                </button>
              </div>
            </>
          );
        })()}
      </div>
    </div>
  );
}
