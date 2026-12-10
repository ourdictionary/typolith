import {
  Check,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Contrast,
  Highlighter,
  Keyboard,
  Minus,
  MoonStar,
  Plus,
  RotateCcw,
  ScanSearch,
  Sparkles,
  X,
  ZoomIn,
} from "lucide-react";
import { type CSSProperties, type MutableRefObject, useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { computeSideDiff } from "../diff";
import type { Messages } from "../i18n";
import { lineCropUrl } from "../platform";
import type { ColorSpan, LangCode, LineStatus, ReviewSpan, TextLine } from "../types";
import {
  describeGraphemeCluster,
  getSlavonicCompletions,
  hasUtn41OrderIssue,
  isSlavonicProfile,
  normalizeUtn41,
  type SlavonicCompletionItem,
} from "../utils/slavonicInput";
import { CodeMirrorLineEditor, type CodeMirrorLineEditorHandle } from "./CodeMirrorLineEditor";
import { CustomSelect, type SelectOption } from "./CustomSelect";
import { GraphemePalette } from "./GraphemePalette";

const LOUPE_ZOOM_STEPS = [1, 1.5, 2, 3] as const;
type LoupeZoom = (typeof LOUPE_ZOOM_STEPS)[number];

function charIndexAtFrac(
  frac: number,
  textLen: number,
  charPositions?: number[] | null
): number {
  if (textLen <= 0) return 0;
  let targetIdx = Math.min(textLen - 1, Math.max(0, Math.round(frac * Math.max(1, textLen - 1))));
  if (charPositions && charPositions.length === textLen) {
    let bestDist = Infinity;
    for (let i = 0; i < charPositions.length; i += 1) {
      const d = Math.abs(charPositions[i] - frac);
      if (d < bestDist) {
        bestDist = d;
        targetIdx = i;
      }
    }
  }
  return targetIdx;
}

export interface UnsavedDraftSnapshot {
  text: string;
  status: LineStatus;
  styles: ColorSpan[];
}

interface LineStripEditorProps {
  pageId: string | null;
  line: TextLine | null;
  lineIndex: number;
  totalLines: number;
  scriptProfile?: string;
  lang?: LangCode;
  heightPx: number;
  imageVersion?: number;
  modalOpen?: boolean;
  showMinorReviews?: boolean;
  bookLexicon?: string[];
  t: Messages;
  onToggleShowMinorReviews?: () => void;
  onSave: (
    lineId: string,
    text: string,
    status: LineStatus,
    styles?: ColorSpan[],
    preserveSelection?: boolean,
    overridePageId?: string,
    reviewSpans?: ReviewSpan[]
  ) => Promise<void>;
  onRevertLexicalEdit?: (lineId: string, editIndex?: number) => Promise<void>;
  onResolveReviewWordAcrossBook?: (
    targetWord: string,
    replacement: string | null
  ) => Promise<void>;
  onConfirmAndAdvance: (
    lineId: string,
    text: string,
    styles?: ColorSpan[]
  ) => Promise<void>;
  onPrevLine: () => void;
  onNextLine: () => void;
  onNextFlagged: () => void;
  onDirtyChange?: (dirty: boolean) => void;
  revertRef?: MutableRefObject<(() => UnsavedDraftSnapshot | null) | null>;
  restoreDraftRef?: MutableRefObject<((snap: UnsavedDraftSnapshot) => void) | null>;
}

export function LineStripEditor({
  pageId,
  line,
  lineIndex,
  totalLines,
  scriptProfile,
  lang = "en",
  heightPx,
  imageVersion = 0,
  modalOpen = false,
  showMinorReviews = true,
  bookLexicon = [],
  t,
  onToggleShowMinorReviews,
  onSave,
  onRevertLexicalEdit,
  onResolveReviewWordAcrossBook,
  onConfirmAndAdvance,
  onPrevLine,
  onNextLine,
  onNextFlagged,
  onDirtyChange,
  revertRef,
  restoreDraftRef,
}: LineStripEditorProps) {
  const [draft, setDraft] = useState("");
  const [draftStyles, setDraftStyles] = useState<ColorSpan[]>([]);
  const [draftReviewSpans, setDraftReviewSpans] = useState<ReviewSpan[]>([]);
  const [draftStatus, setDraftStatus] = useState<LineStatus>("ok");
  const [saving, setSaving] = useState(false);
  const [activeReview, setActiveReview] = useState<{
    idx: number;
    left: number;
    top: number;
    bottom: number;
  } | null>(null);

  const [paletteOpen, setPaletteOpen] = useState(false);
  const [cropScale, setCropScale] = useState<1 | 1.5 | 2>(() => {
    const saved = localStorage.getItem("typolith_crop_scale");
    if (saved === "1.5") return 1.5;
    if (saved === "2") return 2;
    return 1;
  });
  const [cropContrast, setCropContrast] = useState<boolean>(
    () => localStorage.getItem("typolith_crop_contrast") === "1"
  );
  const [cropInvert, setCropInvert] = useState<boolean>(
    () => localStorage.getItem("typolith_crop_invert") === "1"
  );
  const [showLexicalEdits, setShowLexicalEdits] = useState<boolean>(false);
  const [cursorPos, setCursorPos] = useState(0);
  const [loupeEnabled, setLoupeEnabled] = useState<boolean>(
    () => localStorage.getItem("typolith_char_loupe") === "1"
  );
  const [loupeZoom, setLoupeZoom] = useState<LoupeZoom>(1);
  const [loupePan, setLoupePan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [loupeDragging, setLoupeDragging] = useState(false);
  const [hoverFrac, setHoverFrac] = useState<number | null>(null);
  const [floatingCoords, setFloatingCoords] = useState<{
    palette: CSSProperties | null;
    lexical: CSSProperties | null;
    loupe: CSSProperties | null;
  }>({ palette: null, lexical: null, loupe: null });
  const stripPaneRef = useRef<HTMLDivElement | null>(null);
  const paletteBtnRef = useRef<HTMLButtonElement | null>(null);
  const lexicalBtnRef = useRef<HTMLButtonElement | null>(null);
  const palettePopoverRef = useRef<HTMLDivElement | null>(null);
  const lexicalPopoverRef = useRef<HTMLDivElement | null>(null);
  const loupeDragRef = useRef<{
    startX: number;
    startY: number;
    origX: number;
    origY: number;
  } | null>(null);
  const [autoUtn41, setAutoUtn41] = useState<boolean>(() => {
    const saved = localStorage.getItem("typolith_auto_utn41");
    if (saved === "1") return true;
    if (saved === "0") return false;
    return isSlavonicProfile(scriptProfile);
  });
  const [predictiveIdx, setPredictiveIdx] = useState(0);
  const [predictiveDismissedAt, setPredictiveDismissedAt] = useState<string | null>(null);
  const [cropNatural, setCropNatural] = useState<{ w: number; h: number } | null>(null);
  const cropImgRef = useRef<HTMLImageElement | null>(null);

  useEffect(() => {
    localStorage.setItem("typolith_char_loupe", loupeEnabled ? "1" : "0");
  }, [loupeEnabled]);

  useEffect(() => {
    const saved = localStorage.getItem("typolith_auto_utn41");
    if (saved === null) {
      setAutoUtn41(isSlavonicProfile(scriptProfile));
    }
  }, [scriptProfile]);

  useEffect(() => {
    setLoupePan({ x: 0, y: 0 });
  }, [cursorPos]);

  useEffect(() => {
    localStorage.setItem("typolith_crop_scale", String(cropScale));
  }, [cropScale]);

  useEffect(() => {
    localStorage.setItem("typolith_crop_contrast", cropContrast ? "1" : "0");
  }, [cropContrast]);

  useEffect(() => {
    localStorage.setItem("typolith_crop_invert", cropInvert ? "1" : "0");
  }, [cropInvert]);

  const editorRef = useRef<CodeMirrorLineEditorHandle | null>(null);
  const snapshotRef = useRef<{
    pageId: string | null;
    lineId: string;
    originalText: string;
    draft: string;
    draftStatus: LineStatus;
    draftStyles: ColorSpan[];
  } | null>(null);

  const stylesKey = useMemo(() => JSON.stringify(line?.styles ?? []), [line?.styles]);
  const reviewSpansKey = useMemo(
    () => JSON.stringify(line?.review_spans ?? []),
    [line?.review_spans]
  );

  useEffect(() => {
    const prev = snapshotRef.current;
    const nextId = line?.id ?? null;
    if (prev && prev.lineId && prev.lineId !== nextId && prev.draft !== prev.originalText) {
      void onSave(
        prev.lineId,
        prev.draft,
        prev.draftStatus,
        prev.draftStyles,
        true,
        prev.pageId ?? undefined
      );
    }

    const nextText = line?.text ?? "";
    const nextStatus = line?.status ?? "ok";
    const nextStyles = line?.styles ?? [];
    const nextReviewSpans = line?.review_spans ?? [];
    setDraft(nextText);
    setDraftStyles(nextStyles);
    setDraftReviewSpans(nextReviewSpans);
    setDraftStatus(nextStatus);
    setActiveReview(null);
    setShowLexicalEdits(false);
    setLoupePan({ x: 0, y: 0 });
    setHoverFrac(null);
    setCursorPos(0);
    setPredictiveDismissedAt(null);
    snapshotRef.current = line
      ? {
          pageId,
          lineId: line.id,
          originalText: nextText,
          draft: nextText,
          draftStatus: nextStatus,
          draftStyles: nextStyles,
        }
      : null;
  }, [pageId, line?.id, line?.text, line?.status, stylesKey, reviewSpansKey]);

  useEffect(() => {
    if (!activeReview) return;
    const onDocClick = (e: MouseEvent) => {
      const el = e.target as HTMLElement | null;
      if (el?.closest(".review-popover") || el?.closest("[data-review-idx]")) return;
      setActiveReview(null);
    };
    const onEsc = (e: KeyboardEvent) => {
      if (e.key === "Escape") setActiveReview(null);
    };
    document.addEventListener("mousedown", onDocClick);
    window.addEventListener("keydown", onEsc);
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      window.removeEventListener("keydown", onEsc);
    };
  }, [activeReview]);

  useEffect(() => {
    if (!paletteOpen && !showLexicalEdits) return;
    const onDocClick = (e: MouseEvent) => {
      const target = e.target as Node | null;
      if (!target) return;
      if (
        palettePopoverRef.current?.contains(target) ||
        paletteBtnRef.current?.contains(target) ||
        lexicalPopoverRef.current?.contains(target) ||
        lexicalBtnRef.current?.contains(target)
      ) {
        return;
      }
      setPaletteOpen(false);
      setShowLexicalEdits(false);
    };
    const onEsc = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setPaletteOpen(false);
        setShowLexicalEdits(false);
      }
    };
    document.addEventListener("mousedown", onDocClick);
    window.addEventListener("keydown", onEsc);
    return () => {
      document.removeEventListener("mousedown", onDocClick);
      window.removeEventListener("keydown", onEsc);
    };
  }, [paletteOpen, showLexicalEdits]);

  const computeFloatingAnchor = useCallback(
    (anchorEl: HTMLElement | null, width: number, alignRight = false): CSSProperties | null => {
      if (!anchorEl) return null;
      const rect = anchorEl.getBoundingClientRect();
      const vw = window.innerWidth || 1200;
      const vh = window.innerHeight || 800;
      const clampedWidth = Math.min(width, vw - 24);
      const rawLeft = alignRight ? rect.right - clampedWidth : rect.left;
      const left = Math.max(12, Math.min(vw - clampedWidth - 12, rawLeft));
      const bottom = Math.max(12, vh - rect.top + 8);
      const maxHeight = Math.max(160, rect.top - 20);
      return {
        left: `${Math.round(left)}px`,
        bottom: `${Math.round(bottom)}px`,
        maxHeight: `${Math.round(maxHeight)}px`,
      };
    },
    []
  );

  useLayoutEffect(() => {
    if (!paletteOpen && !showLexicalEdits && !loupeEnabled) return;
    const syncCoords = () => {
      setFloatingCoords({
        palette: paletteOpen ? computeFloatingAnchor(paletteBtnRef.current, 600, true) : null,
        lexical: showLexicalEdits ? computeFloatingAnchor(lexicalBtnRef.current, 540, false) : null,
        loupe: loupeEnabled ? computeFloatingAnchor(stripPaneRef.current, 312, true) : null,
      });
    };
    syncCoords();
    window.addEventListener("resize", syncCoords);
    window.addEventListener("scroll", syncCoords, true);
    return () => {
      window.removeEventListener("resize", syncCoords);
      window.removeEventListener("scroll", syncCoords, true);
    };
  }, [paletteOpen, showLexicalEdits, loupeEnabled, line?.id, computeFloatingAnchor]);

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      const d = loupeDragRef.current;
      if (!d) return;
      const dx = Math.max(-240, Math.min(240, d.origX + (e.clientX - d.startX)));
      const dy = Math.max(-140, Math.min(140, d.origY + (e.clientY - d.startY)));
      setLoupePan({ x: dx, y: dy });
    };
    const onUp = () => {
      if (loupeDragRef.current) {
        loupeDragRef.current = null;
        setLoupeDragging(false);
      }
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, []);

  const applyReviewCandidate = useCallback(
    async (spanIdx: number, replacement: string | null) => {
      if (!line) return;
      const span = draftReviewSpans[spanIdx];
      if (!span) return;
      const start = span.offset;
      const end = span.offset + span.length;
      if (start < 0 || end > draft.length || span.length <= 0) return;

      let nextText = draft;
      let nextStyles = draftStyles;
      let nextReviewSpans: ReviewSpan[];
      if (replacement !== null) {
        const delta = replacement.length - span.length;
        nextText = draft.slice(0, start) + replacement + draft.slice(end);
        nextStyles = draftStyles
          .map((s) => {
            const sEnd = s.offset + s.length;
            if (s.offset >= end) {
              return { ...s, offset: s.offset + delta };
            }
            if (sEnd <= start) {
              return s;
            }
            const newLen = Math.max(0, s.length + delta);
            return newLen > 0 ? { ...s, length: newLen } : null;
          })
          .filter((s): s is ColorSpan => s !== null);
        nextReviewSpans = draftReviewSpans
          .filter((_, idx) => idx !== spanIdx)
          .map((r) => (r.offset >= end ? { ...r, offset: r.offset + delta } : r));
      } else {
        nextReviewSpans = draftReviewSpans.filter((_, idx) => idx !== spanIdx);
      }

      const nextStatus: LineStatus =
        nextReviewSpans.length === 0 && (draftStatus === "low_conf" || draftStatus === "disagree")
          ? "ok"
          : draftStatus;

      setDraft(nextText);
      setDraftStyles(nextStyles);
      setDraftReviewSpans(nextReviewSpans);
      setDraftStatus(nextStatus);
      setActiveReview(null);
      if (snapshotRef.current && snapshotRef.current.lineId === line.id) {
        snapshotRef.current.originalText = nextText;
        snapshotRef.current.draft = nextText;
        snapshotRef.current.draftStatus = nextStatus;
        snapshotRef.current.draftStyles = nextStyles;
      }
      setSaving(true);
      try {
        await onSave(line.id, nextText, nextStatus, nextStyles, true, undefined, nextReviewSpans);
      } finally {
        setSaving(false);
      }
    },
    [line, draft, draftStyles, draftReviewSpans, draftStatus, onSave]
  );

  const applyReviewAcrossBook = useCallback(
    async (word: string, replacement: string | null) => {
      if (!onResolveReviewWordAcrossBook || !word.trim()) return;
      setSaving(true);
      setActiveReview(null);
      try {
        await onResolveReviewWordAcrossBook(word, replacement);
      } finally {
        setSaving(false);
      }
    },
    [onResolveReviewWordAcrossBook]
  );

  useEffect(() => {
    if (snapshotRef.current && line && snapshotRef.current.lineId === line.id) {
      snapshotRef.current.draft = draft;
      snapshotRef.current.draftStatus = draftStatus;
      snapshotRef.current.draftStyles = draftStyles;
    }
  }, [line, draft, draftStatus, draftStyles]);

  const commit = useCallback(
    async (nextStatus: LineStatus, advance = false, overrideStyles?: ColorSpan[]) => {
      if (!line) return;
      const stylesToSave = overrideStyles ?? draftStyles;
      setSaving(true);
      try {
        if (snapshotRef.current && snapshotRef.current.lineId === line.id) {
          snapshotRef.current.originalText = draft;
        }
        if (advance) {
          await onConfirmAndAdvance(line.id, draft, stylesToSave);
        } else {
          await onSave(line.id, draft, nextStatus, stylesToSave);
        }
      } finally {
        setSaving(false);
      }
    },
    [line, draft, draftStyles, onSave, onConfirmAndAdvance]
  );

  const handleToggleStyle = useCallback(
    (kind: ColorSpan["kind"]) => {
      if (!line) return;
      const range = editorRef.current?.getSelectionRange() ?? { from: 0, to: 0 };
      const start = range.to > range.from ? range.from : 0;
      const length = range.to > range.from ? range.to - range.from : draft.length;
      if (length <= 0) return;

      const already = draftStyles.some(
        (s) => s.kind === kind && s.offset === start && s.length === length
      );
      const nextStyles: ColorSpan[] = already
        ? draftStyles.filter(
            (s) => !(s.kind === kind && s.offset === start && s.length === length)
          )
        : [
            ...draftStyles,
            { offset: start, length, color: kind === "rubric" ? "#A92626" : "", kind },
          ];
      setDraftStyles(nextStyles);
      void commit(draftStatus, false, nextStyles);
    },
    [line, draft, draftStyles, draftStatus, commit]
  );

  // Editor & strip shortcuts: Alt+G palette, Alt+R/S/C styles, Enter focus, Ctrl/Cmd+S save, Ctrl/Cmd+Enter verify
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (modalOpen) return;
      if (e.altKey && !e.ctrlKey && !e.metaKey) {
        const lk = e.key.toLowerCase();
        if (lk === "g" || e.code === "KeyG") {
          e.preventDefault();
          setPaletteOpen((v) => !v);
          return;
        }
        if (lk === "r" || e.code === "KeyR") {
          e.preventDefault();
          handleToggleStyle("rubric");
          return;
        }
        if (lk === "s" || e.code === "KeyS") {
          e.preventDefault();
          handleToggleStyle("spaced");
          return;
        }
        if (lk === "c" || e.code === "KeyC") {
          e.preventDefault();
          handleToggleStyle("cs");
          return;
        }
      }
      const el = document.activeElement;
      const isEditable =
        el instanceof HTMLElement &&
        (el.tagName === "INPUT" ||
          el.tagName === "TEXTAREA" ||
          el.tagName === "SELECT" ||
          el.isContentEditable ||
          Boolean(el.closest(".cm-editor")));
      if (!isEditable && line) {
        if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
          e.preventDefault();
          void commit("verified", true);
          return;
        }
        if ((e.metaKey || e.ctrlKey) && (e.key.toLowerCase() === "s" || e.code === "KeyS")) {
          e.preventDefault();
          void commit(draftStatus, false);
          return;
        }
        const isInteractiveControl =
          el instanceof HTMLElement &&
          (el.tagName === "BUTTON" ||
            el.tagName === "A" ||
            el.tagName === "SELECT" ||
            el.getAttribute("role") === "button" ||
            el.getAttribute("role") === "option");
        if (
          e.key === "Enter" &&
          !e.metaKey &&
          !e.ctrlKey &&
          !e.altKey &&
          !e.shiftKey &&
          !isInteractiveControl
        ) {
          e.preventDefault();
          editorRef.current?.focus();
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [modalOpen, line, draftStatus, commit, handleToggleStyle]);

  const optical = line?.hypotheses.find((h) => h.source === "optical");
  const opticalAlt = line?.hypotheses.find((h) => h.source === "optical_alt");
  const vlm = line?.hypotheses.find((h) => h.source === "vlm");
  const comparedSecondary = vlm ?? opticalAlt;

  const diffResult = useMemo(() => {
    if (optical && comparedSecondary && optical.text !== comparedSecondary.text) {
      return computeSideDiff(optical.text, comparedSecondary.text);
    }
    return null;
  }, [optical?.text, comparedSecondary?.text]);

  const statusOptions = useMemo<Array<SelectOption<LineStatus>>>(
    () => [
      { value: "ok", label: t.statusOk, dotColor: "var(--accent)" },
      { value: "low_conf", label: t.statusLowConf, dotColor: "var(--warning)" },
      { value: "disagree", label: t.statusDisagree, dotColor: "var(--rubric)" },
      { value: "verified", label: t.statusVerified, dotColor: "var(--verified)" },
    ],
    [t]
  );

  const cropVersion = useMemo(
    () => (line ? `${line.polygon.map((p) => `${p[0]},${p[1]}`).join(";")}|v${imageVersion}` : `v${imageVersion}`),
    [line?.polygon, imageVersion]
  );

  useEffect(() => {
    const img = cropImgRef.current;
    if (img && img.complete && img.naturalWidth > 0 && img.naturalHeight > 0) {
      setCropNatural({ w: img.naturalWidth, h: img.naturalHeight });
    } else {
      setCropNatural(null);
    }
  }, [pageId, line?.id, cropVersion]);

  const visibleReviewEntries = useMemo(
    () =>
      draftReviewSpans
        .map((sp, idx) => ({ sp, idx }))
        .filter(({ sp }) => showMinorReviews || sp.severity === "letter"),
    [draftReviewSpans, showMinorReviews]
  );

  const targetReviewEntry = useMemo(() => {
    if (activeReview) {
      const hit = visibleReviewEntries.find((e) => e.idx === activeReview.idx);
      if (hit) return hit;
    }
    const atCaret = visibleReviewEntries.find(
      ({ sp }) => cursorPos >= sp.offset && cursorPos <= sp.offset + sp.length
    );
    if (atCaret) return atCaret;
    return (
      visibleReviewEntries.find(({ sp }) => sp.candidates && sp.candidates.length > 0) ??
      visibleReviewEntries[0] ??
      null
    );
  }, [activeReview, visibleReviewEntries, cursorPos]);

  const handleQuickAlternative = useCallback(
    (candIdx: number, bookWide: boolean): boolean => {
      const entry = targetReviewEntry;
      if (!entry) return false;
      const cand = entry.sp.candidates?.[candIdx];
      if (!cand) return false;
      if (bookWide && onResolveReviewWordAcrossBook) {
        const w = draft.slice(entry.sp.offset, entry.sp.offset + entry.sp.length);
        if (!w.trim()) return false;
        void applyReviewAcrossBook(w, cand);
        return true;
      }
      void applyReviewCandidate(entry.idx, cand);
      return true;
    },
    [targetReviewEntry, draft, onResolveReviewWordAcrossBook, applyReviewAcrossBook, applyReviewCandidate]
  );

  const handleQuickDismissReview = useCallback((): boolean => {
    const entry = targetReviewEntry;
    if (!entry) return false;
    void applyReviewCandidate(entry.idx, null);
    return true;
  }, [targetReviewEntry, applyReviewCandidate]);

  const handleCycleReviewSpan = useCallback(
    (dir: 1 | -1) => {
      if (visibleReviewEntries.length === 0) return;
      const curPosIdx = activeReview
        ? visibleReviewEntries.findIndex((e) => e.idx === activeReview.idx)
        : -1;
      const nextListIdx =
        curPosIdx === -1
          ? dir > 0
            ? 0
            : visibleReviewEntries.length - 1
          : (curPosIdx + dir + visibleReviewEntries.length) % visibleReviewEntries.length;
      const chosen = visibleReviewEntries[nextListIdx];
      if (!chosen) return;
      setCursorPos(chosen.sp.offset);
      editorRef.current?.setCursor(chosen.sp.offset);
      window.setTimeout(() => {
        const el = document.querySelector(`[data-review-idx="${chosen.idx}"]`) as HTMLElement | null;
        if (el) {
          const rect = el.getBoundingClientRect();
          setActiveReview({ idx: chosen.idx, left: rect.left, top: rect.top, bottom: rect.bottom });
        } else {
          setActiveReview({
            idx: chosen.idx,
            left: Math.round((window.innerWidth || 900) / 2 - 140),
            top: 200,
            bottom: 240,
          });
        }
      }, 15);
    },
    [visibleReviewEntries, activeReview]
  );

  // Capture-phase bare 1/2/3/0 ONLY when a review popover is actively open & focus is outside editable inputs
  useEffect(() => {
    if (modalOpen || !activeReview) return;
    const onCaptureKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey) return;
      const el = document.activeElement;
      const isEditable =
        el instanceof HTMLElement &&
        (el.tagName === "INPUT" ||
          el.tagName === "TEXTAREA" ||
          el.tagName === "SELECT" ||
          el.isContentEditable ||
          Boolean(el.closest(".cm-editor")));
      if (isEditable) return;
      if (e.key === "1" || e.key === "2" || e.key === "3") {
        const idx = Number.parseInt(e.key, 10) - 1;
        if (handleQuickAlternative(idx, false)) {
          e.preventDefault();
          e.stopPropagation();
        }
      } else if (e.key === "0") {
        if (handleQuickDismissReview()) {
          e.preventDefault();
          e.stopPropagation();
        }
      }
    };
    window.addEventListener("keydown", onCaptureKey, true);
    return () => window.removeEventListener("keydown", onCaptureKey, true);
  }, [modalOpen, activeReview, handleQuickAlternative, handleQuickDismissReview]);

  const wordPrefixState = useMemo(() => {
    if (!draft || cursorPos <= 0 || cursorPos > draft.length) {
      return { start: cursorPos, prefix: "" };
    }
    const nextChar = draft[cursorPos] ?? "";
    if (nextChar && !/[\s.,;:!?«»„“()\[\]—–]/.test(nextChar)) {
      return { start: cursorPos, prefix: "" };
    }
    let start = cursorPos;
    while (start > 0 && !/[\s.,;:!?«»„“()\[\]—–]/.test(draft[start - 1])) {
      start -= 1;
    }
    const prefix = draft.slice(start, cursorPos);
    return { start, prefix };
  }, [draft, cursorPos]);

  useEffect(() => {
    if (wordPrefixState.prefix !== predictiveDismissedAt) {
      setPredictiveDismissedAt(null);
    }
    setPredictiveIdx(0);
  }, [wordPrefixState.prefix]);

  const completions = useMemo<SlavonicCompletionItem[]>(() => {
    if (!autoUtn41) return [];
    const pref = wordPrefixState.prefix;
    if (!pref || pref === predictiveDismissedAt) return [];
    return getSlavonicCompletions(pref, scriptProfile, bookLexicon, 5);
  }, [autoUtn41, wordPrefixState.prefix, predictiveDismissedAt, scriptProfile, bookLexicon]);

  const acceptCompletion = useCallback(
    (item: SlavonicCompletionItem) => {
      if (!item) return;
      editorRef.current?.replaceRange(wordPrefixState.start, cursorPos, item.text);
      setPredictiveIdx(0);
    },
    [wordPrefixState.start, cursorPos]
  );

  const handleAutocompleteKey = useCallback(
    (key: "Tab" | "ArrowDown" | "ArrowUp" | "Escape"): boolean => {
      if (completions.length === 0) return false;
      if (key === "Tab") {
        const chosen = completions[Math.max(0, Math.min(completions.length - 1, predictiveIdx))];
        if (chosen) {
          acceptCompletion(chosen);
          return true;
        }
        return false;
      }
      if (key === "ArrowDown") {
        setPredictiveIdx((prev) => (prev + 1) % completions.length);
        return true;
      }
      if (key === "ArrowUp") {
        setPredictiveIdx((prev) => (prev - 1 + completions.length) % completions.length);
        return true;
      }
      if (key === "Escape") {
        setPredictiveDismissedAt(wordPrefixState.prefix);
        return true;
      }
      return false;
    },
    [completions, predictiveIdx, acceptCompletion, wordPrefixState.prefix]
  );

  const caretFrac = useMemo(() => {
    if (!draft) return 0.5;
    const clampIdx = Math.max(0, Math.min(draft.length - 1, cursorPos > 0 && cursorPos === draft.length ? cursorPos - 1 : cursorPos));
    const cp = line?.char_positions;
    if (cp && cp.length === draft.length) {
      const raw = cp[clampIdx];
      if (Number.isFinite(raw)) {
        return Math.max(0.01, Math.min(0.99, raw));
      }
    }
    return Math.max(0.01, Math.min(0.99, (clampIdx + 0.5) / Math.max(1, draft.length)));
  }, [draft, cursorPos, line?.char_positions]);

  const loupeCharIdx = useMemo(() => {
    if (!draft) return 0;
    if (hoverFrac !== null) {
      return charIndexAtFrac(hoverFrac, draft.length, line?.char_positions);
    }
    return cursorPos;
  }, [draft, hoverFrac, cursorPos, line?.char_positions]);

  const loupeClusterInfo = useMemo(
    () => (draft ? describeGraphemeCluster(draft, loupeCharIdx, lang) : null),
    [draft, loupeCharIdx, lang]
  );

  const utn41Dirty = useMemo(() => hasUtn41OrderIssue(draft), [draft]);

  const handleCropClick = useCallback(
    (e: React.MouseEvent<HTMLDivElement>) => {
      if (!draft) return;
      const img = cropImgRef.current;
      const rect = (img ?? e.currentTarget).getBoundingClientRect();
      if (rect.width <= 4) return;
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      const targetIdx = charIndexAtFrac(frac, draft.length, line?.char_positions);
      setLoupePan({ x: 0, y: 0 });
      setCursorPos(targetIdx);
      editorRef.current?.setCursor(targetIdx);
    },
    [draft, line?.char_positions]
  );

  const handleCropHover = useCallback(
    (e: React.MouseEvent<HTMLDivElement>) => {
      if (!loupeEnabled || !draft) return;
      const img = cropImgRef.current;
      const rect = (img ?? e.currentTarget).getBoundingClientRect();
      if (rect.width <= 4) return;
      const frac = Math.max(0.01, Math.min(0.99, (e.clientX - rect.left) / rect.width));
      setHoverFrac(frac);
    },
    [loupeEnabled, draft]
  );

  const stepLoupeChar = useCallback(
    (delta: -1 | 1) => {
      if (!draft) return;
      const next = Math.max(0, Math.min(draft.length - 1, cursorPos + delta));
      setHoverFrac(null);
      setLoupePan({ x: 0, y: 0 });
      setCursorPos(next);
      editorRef.current?.setCursor(next);
    },
    [draft, cursorPos]
  );

  const stepLoupeZoom = useCallback((dir: -1 | 1) => {
    setLoupeZoom((z) => {
      const idx = LOUPE_ZOOM_STEPS.indexOf(z);
      const nextIdx = Math.max(0, Math.min(LOUPE_ZOOM_STEPS.length - 1, idx + dir));
      return LOUPE_ZOOM_STEPS[nextIdx];
    });
  }, []);

  const isDirty = Boolean(line && draft !== line.text);

  useEffect(() => {
    onDirtyChange?.(isDirty);
  }, [isDirty, onDirtyChange]);

  useEffect(() => {
    return () => {
      onDirtyChange?.(false);
    };
  }, [onDirtyChange]);

  useEffect(() => {
    if (!revertRef) return;
    revertRef.current = () => {
      if (!line) return null;
      const cur = snapshotRef.current;
      const snap: UnsavedDraftSnapshot | null =
        cur && cur.lineId === line.id
          ? { text: cur.draft, status: cur.draftStatus, styles: cur.draftStyles }
          : null;
      setDraft(line.text);
      setDraftStatus(line.status);
      setDraftStyles(line.styles ?? []);
      return snap;
    };
    return () => {
      revertRef.current = null;
    };
  }, [revertRef, line]);

  useEffect(() => {
    if (!restoreDraftRef) return;
    restoreDraftRef.current = (snap: UnsavedDraftSnapshot) => {
      setDraft(snap.text);
      setDraftStatus(snap.status);
      setDraftStyles(snap.styles);
    };
    return () => {
      restoreDraftRef.current = null;
    };
  }, [restoreDraftRef]);

  if (!pageId || !line) {
    return (
      <div className="strip-pane empty" style={{ height: `${heightPx}px` }}>
        <p>{t.emptyStripTitle}</p>
        <button type="button" onClick={onNextFlagged} className="btn-primary">
          <ChevronRight size={15} />
          <span>{t.nextFlaggedBtn}</span>
        </button>
      </div>
    );
  }

  const filterCss = [
    cropContrast ? "contrast(1.45) brightness(1.05)" : "",
    cropInvert ? "invert(1) hue-rotate(180deg)" : "",
  ]
    .filter(Boolean)
    .join(" ");

  const hasBold = draftStyles.some((s) => s.kind === "bold");
  const hasItalic = draftStyles.some((s) => s.kind === "italic");
  const hasSpaced = draftStyles.some((s) => s.kind === "spaced");
  const hasCs = draftStyles.some((s) => s.kind === "cs");
  const rubricCount = draftStyles.filter((s) => s.kind === "rubric").length;
  const hasRubric = rubricCount > 0;
  const onlyRubric = hasRubric && rubricCount === draftStyles.length;
  const styleKindsSummary = Array.from(new Set(draftStyles.map((s) => s.kind))).join(", ");
  const letterReviewCount = draftReviewSpans.filter((s) => s.severity === "letter").length;
  const minorReviewCount = draftReviewSpans.filter((s) => s.severity === "minor").length;
  const activeSpan = activeReview ? draftReviewSpans[activeReview.idx] : undefined;
  const activeWord =
    activeSpan && activeSpan.offset >= 0 && activeSpan.offset + activeSpan.length <= draft.length
      ? draft.slice(activeSpan.offset, activeSpan.offset + activeSpan.length)
      : "";
  const lensW = 288;
  const lensH = 108;
  const naturalAspect = cropNatural && cropNatural.h > 0 ? cropNatural.w / cropNatural.h : 10;
  const zoomedH = Math.round(lensH * loupeZoom);
  const zoomedW = Math.max(lensW, Math.round(zoomedH * naturalAspect));
  const focusFrac = hoverFrac ?? caretFrac;
  const lensLeft = Math.round(lensW / 2 - focusFrac * zoomedW + loupePan.x);
  const lensTop = Math.round((lensH - zoomedH) / 2 + loupePan.y);
  const hasMultipleHypotheses = Boolean(
    (optical && (opticalAlt || vlm)) || (opticalAlt && vlm) || line.status === "disagree"
  );

  return (
    <div ref={stripPaneRef} className="strip-pane" style={{ minHeight: `${heightPx}px` }}>
      <div className="strip-header">
        <div className="strip-meta">
          <div className="pager-group">
            <button
              type="button"
              className="mini-action-btn"
              disabled={lineIndex <= 0}
              onClick={onPrevLine}
              data-tooltip={t.prevLine}
              aria-label={t.prevLine}
            >
              <ChevronLeft size={15} />
            </button>
            <span className="pager-counter mono-num">
              {lineIndex >= 0 ? lineIndex + 1 : 1}/{Math.max(1, totalLines)}
            </span>
            <button
              type="button"
              className="mini-action-btn"
              disabled={lineIndex < 0 || lineIndex >= totalLines - 1}
              onClick={onNextLine}
              data-tooltip={t.nextLine}
              aria-label={t.nextLine}
            >
              <ChevronRight size={15} />
            </button>
          </div>
          <span className="mono-num strip-line-id">{line.id}</span>
          {isDirty && <span className="unsaved-pill">{t.unsavedBadge}</span>}
          <CustomSelect
            size="sm"
            className={`status-select status-${draftStatus}`}
            value={draftStatus}
            options={statusOptions}
            onChange={(st) => {
              setDraftStatus(st);
              void commit(st, false);
            }}
            ariaLabel="Line status"
          />

          {line.conf !== null && (
            <span className="conf-pill mono-num" data-tooltip={`${t.confLabel} ${(line.conf * 100).toFixed(1)}%`}>
              {(line.conf * 100).toFixed(0)}%
            </span>
          )}
          {(letterReviewCount > 0 || minorReviewCount > 0) && (
            <button
              type="button"
              className={
                letterReviewCount > 0
                  ? "review-badge review-badge-letter mono-num"
                  : "review-badge review-badge-minor mono-num"
              }
              onClick={() => minorReviewCount > 0 && onToggleShowMinorReviews?.()}
              data-tooltip={t.reviewSpansBadgeTitle}
            >
              {letterReviewCount > 0 && (
                <span>
                  {t.reviewSpansLetterShort}: {letterReviewCount}
                </span>
              )}
              {minorReviewCount > 0 && (
                <span>
                  {letterReviewCount > 0 ? " · " : ""}
                  {t.reviewSpansMinorShort}: {minorReviewCount}
                  {!showMinorReviews ? " (скрыто)" : ""}
                </span>
              )}
            </button>
          )}
          {draftStyles.length > 0 &&
            (onlyRubric ? (
              <span className="rubric-pill mono-num">
                {t.rubricCount}: {rubricCount}
              </span>
            ) : (
              <span className="style-pill mono-num" data-tooltip={styleKindsSummary}>
                {t.stylesCount}: {draftStyles.length}
              </span>
            ))}
          {line.lexical_edits && line.lexical_edits.length > 0 && (
            <button
              ref={lexicalBtnRef}
              type="button"
              className={showLexicalEdits ? "mini-action-btn active" : "mini-action-btn"}
              aria-expanded={showLexicalEdits}
              onClick={() =>
                setShowLexicalEdits((v) => {
                  const next = !v;
                  if (next) setPaletteOpen(false);
                  return next;
                })
              }
              data-tooltip={t.lexicalEditsTitle}
            >
              <RotateCcw size={12} />
              <span>
                {t.lexicalEditsToggle}: {line.lexical_edits.length}
              </span>
            </button>
          )}
          {!hasMultipleHypotheses && optical && draft !== optical.text && (
            <button
              type="button"
              className="mini-action-btn strip-reset-ocr-btn"
              onClick={() => setDraft(optical.text)}
              data-tooltip={`${t.resetToOcrTip}${optical.model_id ? ` · ${optical.model_id}` : ""}`}
            >
              <RotateCcw size={12} />
              <span>{t.resetToOcrBtn}</span>
            </button>
          )}
        </div>

        <div className="strip-tools">
          <div className="strip-tool-group">
            <button
              type="button"
              className={cropScale !== 1 ? "mini-action-btn active" : "mini-action-btn"}
              onClick={() =>
                setCropScale((s) => (s === 1 ? 1.5 : s === 1.5 ? 2 : 1))
              }
              data-tooltip={t.cropZoom}
            >
              <ZoomIn size={14} />
              <span className="mono-num">{cropScale}×</span>
            </button>
            <button
              type="button"
              className={cropContrast ? "mini-action-btn active" : "mini-action-btn"}
              onClick={() => setCropContrast((v) => !v)}
              data-tooltip={t.cropContrast}
              aria-label={t.cropContrast}
            >
              <Contrast size={14} />
            </button>
            <button
              type="button"
              className={cropInvert ? "mini-action-btn active" : "mini-action-btn"}
              onClick={() => setCropInvert((v) => !v)}
              data-tooltip={t.cropInvert}
              aria-label={t.cropInvert}
            >
              <MoonStar size={14} />
            </button>
            <button
              type="button"
              className={loupeEnabled ? "mini-action-btn active" : "mini-action-btn"}
              onClick={() => setLoupeEnabled((v) => !v)}
              data-tooltip={t.loupeToggleTitle}
              aria-label={t.loupeToggleTitle}
            >
              <ScanSearch size={14} />
            </button>
          </div>

          <div className="strip-tool-group">
            <button
              type="button"
              className={hasBold ? "mini-action-btn active" : "mini-action-btn"}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => handleToggleStyle("bold")}
              data-tooltip={t.styleBoldToggle}
              aria-label={t.styleBoldToggle}
            >
              <strong>B</strong>
            </button>
            <button
              type="button"
              className={hasItalic ? "mini-action-btn active" : "mini-action-btn"}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => handleToggleStyle("italic")}
              data-tooltip={t.styleItalicToggle}
              aria-label={t.styleItalicToggle}
            >
              <em>I</em>
            </button>
            <button
              type="button"
              className={hasSpaced ? "mini-action-btn active" : "mini-action-btn"}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => handleToggleStyle("spaced")}
              data-tooltip={t.styleSpacedToggle}
              aria-label={t.styleSpacedToggle}
            >
              <span>S↔</span>
            </button>
            <button
              type="button"
              className={hasCs ? "mini-action-btn active" : "mini-action-btn"}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => handleToggleStyle("cs")}
              data-tooltip={t.styleCsToggle}
              aria-label={t.styleCsToggle}
            >
              <span>{t.styleCsShort}</span>
            </button>
            <button
              type="button"
              className={hasRubric ? "mini-action-btn rubric-active" : "mini-action-btn"}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => handleToggleStyle("rubric")}
              data-tooltip={t.rubricToggleTip}
              aria-label={t.rubricToggleTip}
            >
              <Highlighter size={14} />
            </button>
          </div>

          <div className="strip-tool-group">
            <button
              type="button"
              className={autoUtn41 ? "mini-action-btn active" : "mini-action-btn"}
              onClick={() =>
                setAutoUtn41((v) => {
                  const next = !v;
                  localStorage.setItem("typolith_auto_utn41", next ? "1" : "0");
                  return next;
                })
              }
              data-tooltip={t.utn41ToggleTitle}
            >
              <Sparkles size={13} />
              <span>UTN</span>
            </button>
            <button
              ref={paletteBtnRef}
              type="button"
              className={paletteOpen ? "mini-action-btn active" : "mini-action-btn"}
              aria-expanded={paletteOpen}
              onClick={() =>
                setPaletteOpen((v) => {
                  const next = !v;
                  if (next) setShowLexicalEdits(false);
                  return next;
                })
              }
              data-tooltip={t.paletteToggleTitle}
            >
              <Keyboard size={14} />
              <span>{t.paletteToggle}</span>
            </button>
            <button
              type="button"
              onClick={onNextFlagged}
              className="mini-action-btn"
              data-tooltip={t.jumpFlaggedTitle}
            >
              <ChevronRight size={14} />
              <span>{t.jumpFlaggedShort}</span>
            </button>
          </div>
        </div>
      </div>

      <div className="strip-image-row">
        <div className="strip-image-box">
          <div
            className="strip-image-stage"
            onClick={handleCropClick}
            onMouseMove={handleCropHover}
            onMouseLeave={() => setHoverFrac(null)}
            data-tooltip={loupeEnabled ? t.loupeClickHint : undefined}
          >
            <img
              ref={cropImgRef}
              src={lineCropUrl(pageId, line.id, 8, cropVersion)}
              alt={line.id}
              onLoad={(e) => {
                const img = e.currentTarget;
                if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                  setCropNatural({ w: img.naturalWidth, h: img.naturalHeight });
                }
              }}
              style={{
                maxWidth: cropScale === 1 ? "100%" : "none",
                maxHeight: cropScale === 1 ? "52px" : undefined,
                height: cropScale === 1 ? "auto" : `${Math.round(52 * cropScale)}px`,
                filter: filterCss || undefined,
              }}
            />
            {loupeEnabled && draft.length > 0 && (
              <span
                className="strip-caret-guide"
                style={{ left: `${(caretFrac * 100).toFixed(2)}%` }}
                aria-hidden="true"
              />
            )}
            {loupeEnabled && hoverFrac !== null && (
              <span
                className="strip-hover-guide"
                style={{ left: `${(hoverFrac * 100).toFixed(2)}%` }}
                aria-hidden="true"
              />
            )}
          </div>
        </div>
      </div>

      <div className="strip-editor-row">
        <CodeMirrorLineEditor
          ref={editorRef}
          value={draft}
          styles={draftStyles}
          reviewSpans={draftReviewSpans}
          showMinorReviews={showMinorReviews}
          autoUtn41={autoUtn41}
          onChange={setDraft}
          onCursorChange={setCursorPos}
          onSave={() => void commit(draftStatus, false)}
          onConfirmAndNext={() => void commit("verified", true)}
          onPickOptical={() => {
            if (optical) setDraft(optical.text);
          }}
          onPickVlm={() => {
            if (comparedSecondary) setDraft(comparedSecondary.text);
          }}
          onNextFlagged={onNextFlagged}
          onPrevLine={onPrevLine}
          onNextLine={onNextLine}
          onToggleStyle={handleToggleStyle}
          onQuickAlternative={handleQuickAlternative}
          onQuickDismissReview={handleQuickDismissReview}
          onCycleReviewSpan={handleCycleReviewSpan}
          onAutocompleteKey={handleAutocompleteKey}
          onClickReviewSpan={(idx, rect) => {
            setActiveReview((prev) => (prev?.idx === idx ? null : { idx, ...rect }));
          }}
        />
        <div className="strip-actions-inline">
          <button
            type="button"
            disabled={saving}
            onClick={() => void commit(draftStatus, false)}
            className="tb-btn"
            data-tooltip={t.saveLineTip}
          >
            <span>{t.saveBtn}</span>
          </button>
          <button
            type="button"
            disabled={saving}
            onClick={() => void commit("verified", true)}
            className="btn-confirm"
            data-tooltip={t.confirmLineTip}
          >
            <CheckCircle2 size={15} />
            <span>{t.confirmBtnShort}</span>
          </button>
        </div>
      </div>

      {completions.length > 0 && (
        <div className="predictive-bar" role="listbox" aria-label="Slavonic completions">
          {completions.map((item, idx) => {
            const tag =
              item.source === "nomina"
                ? t.predictiveNominaTag
                : item.source === "book"
                ? t.predictiveBookTag
                : t.predictiveLetterTag;
            return (
              <button
                key={`${item.text}-${item.source}`}
                type="button"
                role="option"
                aria-selected={idx === predictiveIdx}
                className={idx === predictiveIdx ? "predictive-item active" : "predictive-item"}
                onMouseDown={(e) => {
                  e.preventDefault();
                  acceptCompletion(item);
                }}
              >
                <span className="archival-text">{item.text}</span>
                <span className="predictive-tag">{tag}</span>
              </button>
            );
          })}
          <span className="predictive-hint">{t.predictiveHint}</span>
        </div>
      )}

      {activeReview && activeSpan && (
        <div
          className="review-popover"
          style={{
            left: `${Math.max(12, Math.min((typeof window !== "undefined" ? window.innerWidth : 1000) - 340, activeReview.left))}px`,
            top: `${Math.max(12, Math.min((typeof window !== "undefined" ? window.innerHeight : 800) - 140, activeReview.bottom + 6))}px`,
          }}
        >
          <div className="review-popover-head">
            <span className="archival-text review-span-word">{activeWord}</span>
            <button
              type="button"
              className="mini-action-btn"
              onClick={() => setActiveReview(null)}
              aria-label="Close"
            >
              <X size={13} />
            </button>
          </div>
          {activeSpan.candidates && activeSpan.candidates.length > 0 ? (
            <div className="review-popover-cands">
              {activeSpan.candidates.map((cand, cIdx) => (
                <span key={cand} className="review-cand-group">
                  <button
                    type="button"
                    disabled={saving}
                    className="review-cand-btn"
                    data-tooltip={t.reviewApplyCandidateTitle}
                    onClick={() => void applyReviewCandidate(activeReview.idx, cand)}
                  >
                    {cIdx < 3 && <kbd className="review-kbd">{cIdx + 1}</kbd>}
                    <span>{cand}</span>
                  </button>
                  {onResolveReviewWordAcrossBook && activeWord && (
                    <button
                      type="button"
                      disabled={saving}
                      className="review-book-btn"
                      data-tooltip={t.reviewApplyAllBookTitle}
                      onClick={() => void applyReviewAcrossBook(activeWord, cand)}
                    >
                      {t.reviewApplyAllBookShort}
                    </button>
                  )}
                </span>
              ))}
            </div>
          ) : (
            <span className="review-popover-head">{t.reviewNoCandidates}</span>
          )}
          <div className="review-popover-actions">
            <button
              type="button"
              disabled={saving}
              className="review-dismiss-btn"
              data-tooltip={t.reviewDismissTitle}
              onClick={() => void applyReviewCandidate(activeReview.idx, null)}
            >
              <kbd className="review-kbd">0</kbd>
              <Check size={12} />
              <span>{t.reviewKeepAsIs}</span>
            </button>
            {onResolveReviewWordAcrossBook && activeWord && (
              <button
                type="button"
                disabled={saving}
                className="review-dismiss-btn"
                data-tooltip={t.reviewKeepAllBookTitle}
                onClick={() => void applyReviewAcrossBook(activeWord, null)}
              >
                <CheckCircle2 size={12} />
                <span>{t.reviewKeepAllBook}</span>
              </button>
            )}
          </div>
        </div>
      )}

      {visibleReviewEntries.length > 0 && (
        <div className="review-suggestions-bar">
          <span className="hyp-tag">{t.reviewSuggestionsHeading}:</span>
          {visibleReviewEntries.map(({ sp, idx }) => {
            const wordSlice =
              sp.offset >= 0 && sp.offset + sp.length <= draft.length
                ? draft.slice(sp.offset, sp.offset + sp.length)
                : "";
            if (!wordSlice) return null;
            const isTarget = targetReviewEntry?.idx === idx;
            return (
              <span
                key={`${sp.offset}-${idx}`}
                className={`${sp.severity === "minor" ? "review-span-chip minor" : "review-span-chip"}${isTarget ? " is-active" : ""}`}
              >
                <span className="archival-text review-span-word">{wordSlice}</span>
                {sp.candidates && sp.candidates.length > 0 && (
                  <>
                    <span aria-hidden="true">→</span>
                    {sp.candidates.map((cand, cIdx) => (
                      <button
                        key={cand}
                        type="button"
                        disabled={saving}
                        className="review-cand-btn"
                        data-tooltip={t.reviewApplyCandidateTitle}
                        onClick={() => void applyReviewCandidate(idx, cand)}
                      >
                        {isTarget && cIdx < 3 && <kbd className="review-kbd">{cIdx + 1}</kbd>}
                        <span>{cand}</span>
                      </button>
                    ))}
                  </>
                )}
                <button
                  type="button"
                  disabled={saving}
                  className="review-dismiss-btn"
                  data-tooltip={t.reviewDismissTitle}
                  onClick={() => void applyReviewCandidate(idx, null)}
                >
                  {isTarget && <kbd className="review-kbd">0</kbd>}
                  <Check size={12} />
                </button>
              </span>
            );
          })}
          <button
            type="button"
            className="mini-action-btn"
            onClick={() => handleCycleReviewSpan(1)}
            data-tooltip={t.reviewShortcutHint}
          >
            <span>{t.reviewNextSpanBtn}</span>
          </button>
        </div>
      )}

      {hasMultipleHypotheses && (optical || opticalAlt || vlm) && (
        <div className="hypotheses">
          {line.status === "disagree" && (
            <div className="disagree-badge">
              {vlm ? t.disagreeHeading : opticalAlt ? t.disagreeHeadingDual : t.disagreeHeadingCascade}
            </div>
          )}
          {optical && (
            <button
              type="button"
              className="hyp-pill"
              onClick={() => setDraft(optical.text)}
              data-tooltip={optical.model_id ? `Alt+1 · ${optical.model_id}` : "Alt+1"}
            >
              <span className="hyp-tag">
                {t.opticalLabel}
                {optical.model_id ? ` (${optical.model_id})` : ""}:
              </span>{" "}
              <span className="archival-text">
                {diffResult
                  ? diffResult.left.map((seg, i) => (
                      <span key={i} className={seg.changed ? "diff-hl-opt" : undefined}>
                        {seg.text}
                      </span>
                    ))
                  : optical.text}
              </span>
            </button>
          )}
          {opticalAlt && (
            <button
              type="button"
              className="hyp-pill hyp-pill-alt"
              onClick={() => setDraft(opticalAlt.text)}
              data-tooltip={`${vlm ? "" : "Alt+2 · "}${opticalAlt.model_id ?? t.opticalAltLabel}${
                opticalAlt.conf !== null ? ` · ${(opticalAlt.conf * 100).toFixed(1)}%` : ""
              }`}
            >
              <span className="hyp-tag">
                {t.opticalAltLabel}
                {opticalAlt.model_id ? ` (${opticalAlt.model_id})` : ""}:
              </span>{" "}
              <span className="archival-text">
                {diffResult && !vlm
                  ? diffResult.right.map((seg, i) => (
                      <span key={i} className={seg.changed ? "diff-hl-vlm" : undefined}>
                        {seg.text}
                      </span>
                    ))
                  : opticalAlt.text}
              </span>
            </button>
          )}
          {vlm && (
            <button
              type="button"
              className="hyp-pill hyp-pill-vlm"
              onClick={() => setDraft(vlm.text)}
              data-tooltip={vlm.model_id ? `Alt+2 · ${vlm.model_id}` : "Alt+2"}
            >
              <span className="hyp-tag">
                {t.vlmLabel}
                {vlm.model_id ? ` (${vlm.model_id})` : ""}:
              </span>{" "}
              <span className="archival-text">
                {diffResult
                  ? diffResult.right.map((seg, i) => (
                      <span key={i} className={seg.changed ? "diff-hl-vlm" : undefined}>
                        {seg.text}
                      </span>
                    ))
                  : vlm.text}
              </span>
            </button>
          )}
        </div>
      )}

      {loupeEnabled &&
        floatingCoords.loupe &&
        createPortal(
          <div
            className="char-loupe-floating"
            data-typolith-portal="true"
            style={floatingCoords.loupe}
          >
            <div className="char-loupe-head">
              <div className="char-loupe-head-left">
                <span className="char-loupe-title">{t.loupeToggle}</span>
                <button
                  type="button"
                  className="mini-action-btn"
                  disabled={!draft || cursorPos <= 0}
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => stepLoupeChar(-1)}
                  data-tooltip={t.loupePrevChar}
                  aria-label={t.loupePrevChar}
                >
                  <ChevronLeft size={13} />
                </button>
                <button
                  type="button"
                  className="mini-action-btn"
                  disabled={!draft || cursorPos >= Math.max(0, draft.length - 1)}
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => stepLoupeChar(1)}
                  data-tooltip={t.loupeNextChar}
                  aria-label={t.loupeNextChar}
                >
                  <ChevronRight size={13} />
                </button>
              </div>
              <div className="char-loupe-controls">
                <button
                  type="button"
                  className="mini-action-btn"
                  disabled={loupeZoom === LOUPE_ZOOM_STEPS[0]}
                  onClick={() => stepLoupeZoom(-1)}
                  data-tooltip={t.loupeZoomOut}
                  aria-label={t.loupeZoomOut}
                >
                  <Minus size={12} />
                </button>
                <span className="char-loupe-zoom-val mono-num">{loupeZoom}×</span>
                <button
                  type="button"
                  className="mini-action-btn"
                  disabled={loupeZoom === LOUPE_ZOOM_STEPS[LOUPE_ZOOM_STEPS.length - 1]}
                  onClick={() => stepLoupeZoom(1)}
                  data-tooltip={t.loupeZoomIn}
                  aria-label={t.loupeZoomIn}
                >
                  <Plus size={12} />
                </button>
                {(loupeZoom !== 1 || loupePan.x !== 0 || loupePan.y !== 0) && (
                  <button
                    type="button"
                    className="mini-action-btn"
                    onClick={() => {
                      setLoupeZoom(1);
                      setLoupePan({ x: 0, y: 0 });
                    }}
                    data-tooltip={t.loupeResetView}
                    aria-label={t.loupeResetView}
                  >
                    <RotateCcw size={12} />
                  </button>
                )}
                <button
                  type="button"
                  className="mini-action-btn"
                  onClick={() => setLoupeEnabled(false)}
                  aria-label={t.modalClose}
                >
                  <X size={13} />
                </button>
              </div>
            </div>
            <div
              className={loupeDragging ? "char-loupe-lens is-dragging" : "char-loupe-lens"}
              onWheel={(e) => {
                e.preventDefault();
                stepLoupeZoom(e.deltaY < 0 ? 1 : -1);
              }}
              onMouseDown={(e) => {
                if (e.button !== 0) return;
                e.preventDefault();
                loupeDragRef.current = {
                  startX: e.clientX,
                  startY: e.clientY,
                  origX: loupePan.x,
                  origY: loupePan.y,
                };
                setLoupeDragging(true);
              }}
            >
              <img
                src={lineCropUrl(pageId, line.id, 8, cropVersion)}
                alt=""
                draggable={false}
                style={{
                  position: "absolute",
                  width: `${zoomedW}px`,
                  height: `${zoomedH}px`,
                  left: `${lensLeft}px`,
                  top: `${lensTop}px`,
                  maxWidth: "none",
                  filter: filterCss || undefined,
                }}
              />
              <span className="char-loupe-crosshair" />
            </div>
            <div className="char-loupe-meta">
              {loupeClusterInfo ? (
                <>
                  <div className="char-loupe-top">
                    <span className="char-loupe-glyph archival-text">{loupeClusterInfo.cluster}</span>
                    {utn41Dirty && (
                      <button
                        type="button"
                        className="utn41-fix-pill"
                        onClick={() => setDraft(normalizeUtn41(draft))}
                        data-tooltip={t.loupeFixUtn41Title}
                      >
                        {t.loupeFixUtn41}
                      </button>
                    )}
                  </div>
                  <div className="char-loupe-codes">
                    {loupeClusterInfo.parts.map((part, idx) => (
                      <span key={`${part.codepoint}-${idx}`} className="char-loupe-code-chip">
                        <span className="mono-num">{part.codepoint}</span> {part.name}
                      </span>
                    ))}
                  </div>
                </>
              ) : (
                <span className="muted char-loupe-empty">{t.loupeEmptyChar}</span>
              )}
              <div className="char-loupe-hint">{t.loupeDragHint}</div>
            </div>
          </div>,
          document.body
        )}

      {paletteOpen &&
        floatingCoords.palette &&
        createPortal(
          <div
            ref={palettePopoverRef}
            className="strip-floating-popover palette-popover"
            data-typolith-portal="true"
            style={floatingCoords.palette}
          >
            <div className="strip-popover-head">
              <div className="strip-popover-title-row">
                <Keyboard size={14} />
                <span>{t.paletteToggle}</span>
                <kbd className="review-kbd">Alt+G</kbd>
              </div>
              <button
                type="button"
                className="mini-action-btn"
                onClick={() => setPaletteOpen(false)}
                aria-label={t.modalClose}
              >
                <X size={13} />
              </button>
            </div>
            <div className="strip-popover-body">
              <GraphemePalette
                compact
                scriptProfile={scriptProfile}
                lang={lang}
                onInsert={(snippet) =>
                  autoUtn41
                    ? editorRef.current?.insertWithUtn41(snippet)
                    : editorRef.current?.insertText(snippet)
                }
              />
            </div>
          </div>,
          document.body
        )}

      {showLexicalEdits &&
        line.lexical_edits &&
        line.lexical_edits.length > 0 &&
        floatingCoords.lexical &&
        createPortal(
          <div
            ref={lexicalPopoverRef}
            className="strip-floating-popover lexical-popover"
            data-typolith-portal="true"
            style={floatingCoords.lexical}
          >
            <div className="strip-popover-head">
              <div className="strip-popover-title-row">
                <RotateCcw size={13} />
                <span>{t.lexicalEditsHeading}</span>
              </div>
              <div className="strip-popover-head-actions">
                {onRevertLexicalEdit && line.lexical_edits.length > 1 && (
                  <button
                    type="button"
                    className="mini-action-btn"
                    disabled={saving}
                    onClick={() => void onRevertLexicalEdit(line.id)}
                  >
                    <RotateCcw size={12} />
                    <span>{t.lexicalEditRevertAll}</span>
                  </button>
                )}
                <button
                  type="button"
                  className="mini-action-btn"
                  onClick={() => setShowLexicalEdits(false)}
                  aria-label={t.modalClose}
                >
                  <X size={13} />
                </button>
              </div>
            </div>
            <div className="strip-popover-body lexical-edits-bar">
              {line.lexical_edits.map((ed, idx) => {
                const srcLabel =
                  ed.source === "doc_prior"
                    ? t.lexicalSourceDocPrior
                    : ed.source === "lm"
                    ? t.lexicalSourceLm
                    : t.lexicalSourceLexicon;
                return (
                  <span key={`${ed.offset}-${idx}`} className="lex-edit-pill">
                    <span className="lex-edit-src">{srcLabel}</span>
                    <span className="archival-text lex-edit-orig">{ed.original}</span>
                    <span aria-hidden="true">→</span>
                    <span className="archival-text lex-edit-repl">{ed.replacement}</span>
                    {onRevertLexicalEdit && (
                      <button
                        type="button"
                        className="lex-edit-revert-btn"
                        disabled={saving}
                        onClick={() => void onRevertLexicalEdit(line.id, idx)}
                      >
                        <RotateCcw size={12} />
                        <span>{t.lexicalEditRevert}</span>
                      </button>
                    )}
                  </span>
                );
              })}
            </div>
          </div>,
          document.body
        )}

    </div>
  );
}
