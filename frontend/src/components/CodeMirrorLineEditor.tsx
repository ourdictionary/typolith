import {
  defaultKeymap,
  history,
  historyKeymap,
} from "@codemirror/commands";
import { EditorState, RangeSetBuilder, StateEffect, StateField } from "@codemirror/state";
import { Decoration, type DecorationSet, EditorView, keymap, placeholder as cmPlaceholder } from "@codemirror/view";
import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";
import type { ColorSpan, ReviewSpan } from "../types";
import { normalizeClusterAtCursor } from "../utils/slavonicInput";

export interface CodeMirrorLineEditorHandle {
  insertText: (snippet: string) => void;
  insertWithUtn41: (snippet: string) => void;
  replaceRange: (from: number, to: number, insert: string) => void;
  setCursor: (pos: number) => void;
  focus: () => void;
  getSelectionRange: () => { from: number; to: number };
}

interface CodeMirrorLineEditorProps {
  value: string;
  styles?: ColorSpan[];
  reviewSpans?: ReviewSpan[];
  showMinorReviews?: boolean;
  autoUtn41?: boolean;
  placeholder?: string;
  onChange: (nextValue: string) => void;
  onCursorChange?: (pos: number) => void;
  onSave: () => void;
  onConfirmAndNext: () => void;
  onPickOptical: () => void;
  onPickVlm: () => void;
  onNextFlagged: () => void;
  onPrevLine?: () => void;
  onNextLine?: () => void;
  onToggleStyle?: (kind: ColorSpan["kind"]) => void;
  onQuickAlternative?: (index: number, bookWide: boolean) => boolean;
  onQuickDismissReview?: () => boolean;
  onCycleReviewSpan?: (dir: 1 | -1) => void;
  onAutocompleteKey?: (key: "Tab" | "ArrowDown" | "ArrowUp" | "Escape") => boolean;
  onClickReviewSpan?: (
    spanIndex: number,
    anchorRect: { left: number; top: number; bottom: number }
  ) => void;
}

const setStyleSpansEffect = StateEffect.define<ColorSpan[]>();
const setReviewSpansEffect = StateEffect.define<{ spans: ReviewSpan[]; showMinor: boolean }>();

function buildStyleDecorations(docLength: number, spans: ColorSpan[]): DecorationSet {
  const ranges: Array<{ from: number; to: number; kind: ColorSpan["kind"] }> = [];
  for (const s of spans) {
    if (!s || s.length <= 0) continue;
    const from = Math.max(0, Math.min(docLength, s.offset));
    const to = Math.max(0, Math.min(docLength, s.offset + s.length));
    if (to > from) {
      ranges.push({ from, to, kind: s.kind });
    }
  }
  ranges.sort((a, b) => (a.from !== b.from ? a.from - b.from : a.to - b.to));
  const builder = new RangeSetBuilder<Decoration>();
  for (const r of ranges) {
    builder.add(r.from, r.to, Decoration.mark({ class: `cm-span-${r.kind}` }));
  }
  return builder.finish();
}

function buildReviewDecorations(
  docLength: number,
  spans: ReviewSpan[],
  showMinor: boolean
): DecorationSet {
  const ranges: Array<{ idx: number; from: number; to: number; severity: ReviewSpan["severity"] }> = [];
  for (let idx = 0; idx < spans.length; idx++) {
    const s = spans[idx];
    if (!s || s.length <= 0) continue;
    if (s.severity === "minor" && !showMinor) continue;
    const from = Math.max(0, Math.min(docLength, s.offset));
    const to = Math.max(0, Math.min(docLength, s.offset + s.length));
    if (to > from) {
      ranges.push({ idx, from, to, severity: s.severity });
    }
  }
  ranges.sort((a, b) => (a.from !== b.from ? a.from - b.from : a.to - b.to));
  const builder = new RangeSetBuilder<Decoration>();
  for (const r of ranges) {
    builder.add(
      r.from,
      r.to,
      Decoration.mark({
        class: r.severity === "letter" ? "cm-review-letter" : "cm-review-minor",
        attributes: { "data-review-idx": String(r.idx) },
      })
    );
  }
  return builder.finish();
}

const styleSpansField = StateField.define<DecorationSet>({
  create() {
    return Decoration.none;
  },
  update(decos, tr) {
    let next = tr.docChanged ? decos.map(tr.changes) : decos;
    for (const ef of tr.effects) {
      if (ef.is(setStyleSpansEffect)) {
        next = buildStyleDecorations(tr.state.doc.length, ef.value);
      }
    }
    return next;
  },
  provide: (f) => EditorView.decorations.from(f),
});

const reviewSpansField = StateField.define<DecorationSet>({
  create() {
    return Decoration.none;
  },
  update(decos, tr) {
    let next = tr.docChanged ? decos.map(tr.changes) : decos;
    for (const ef of tr.effects) {
      if (ef.is(setReviewSpansEffect)) {
        next = buildReviewDecorations(
          tr.state.doc.length,
          ef.value.spans,
          ef.value.showMinor
        );
      }
    }
    return next;
  },
  provide: (f) => EditorView.decorations.from(f),
});

export const CodeMirrorLineEditor = forwardRef<
  CodeMirrorLineEditorHandle,
  CodeMirrorLineEditorProps
>(function CodeMirrorLineEditor(
  {
    value,
    styles,
    reviewSpans,
    showMinorReviews = true,
    autoUtn41 = false,
    placeholder = "Unicode transcription...",
    onChange,
    onCursorChange,
    onSave,
    onConfirmAndNext,
    onPickOptical,
    onPickVlm,
    onNextFlagged,
    onPrevLine,
    onNextLine,
    onToggleStyle,
    onQuickAlternative,
    onQuickDismissReview,
    onCycleReviewSpan,
    onAutocompleteKey,
    onClickReviewSpan,
  },
  ref
) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const viewRef = useRef<EditorView | null>(null);
  const suppressingExternalRef = useRef(false);

  const callbacksRef = useRef({
    autoUtn41,
    onChange,
    onCursorChange,
    onSave,
    onConfirmAndNext,
    onPickOptical,
    onPickVlm,
    onNextFlagged,
    onPrevLine,
    onNextLine,
    onToggleStyle,
    onQuickAlternative,
    onQuickDismissReview,
    onCycleReviewSpan,
    onAutocompleteKey,
    onClickReviewSpan,
  });
  callbacksRef.current = {
    autoUtn41,
    onChange,
    onCursorChange,
    onSave,
    onConfirmAndNext,
    onPickOptical,
    onPickVlm,
    onNextFlagged,
    onPrevLine,
    onNextLine,
    onToggleStyle,
    onQuickAlternative,
    onQuickDismissReview,
    onCycleReviewSpan,
    onAutocompleteKey,
    onClickReviewSpan,
  };

  const applySnippetToView = (view: EditorView, snippet: string, useUtn41: boolean) => {
    const { from, to } = view.state.selection.main;
    const curDoc = view.state.doc.toString();
    const nextRaw = curDoc.slice(0, from) + snippet + curDoc.slice(to);
    const nextAnchor = from + snippet.length;
    if (useUtn41) {
      const res = normalizeClusterAtCursor(nextRaw, nextAnchor);
      if (res.text !== nextRaw) {
        view.dispatch({
          changes: { from: 0, to: curDoc.length, insert: res.text },
          selection: { anchor: res.cursorPos },
        });
        view.focus();
        return;
      }
    }
    view.dispatch({
      changes: { from, to, insert: snippet },
      selection: { anchor: nextAnchor },
    });
    view.focus();
  };

  useEffect(() => {
    if (!hostRef.current) return;

    const customKeys = keymap.of([
      {
        key: "Mod-Enter",
        run: () => {
          callbacksRef.current.onConfirmAndNext();
          return true;
        },
      },
      {
        key: "Mod-s",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onSave();
          return true;
        },
      },
      {
        key: "Mod-b",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onToggleStyle?.("bold");
          return true;
        },
      },
      {
        key: "Mod-i",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onToggleStyle?.("italic");
          return true;
        },
      },
      {
        key: "Alt-s",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onToggleStyle?.("spaced");
          return true;
        },
      },
      {
        key: "Alt-c",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onToggleStyle?.("cs");
          return true;
        },
      },
      {
        key: "Alt-r",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onToggleStyle?.("rubric");
          return true;
        },
      },
      {
        key: "Alt-1",
        preventDefault: true,
        run: () => {
          if (callbacksRef.current.onQuickAlternative?.(0, false)) return true;
          callbacksRef.current.onPickOptical();
          return true;
        },
      },
      {
        key: "Alt-2",
        preventDefault: true,
        run: () => {
          if (callbacksRef.current.onQuickAlternative?.(1, false)) return true;
          callbacksRef.current.onPickVlm();
          return true;
        },
      },
      {
        key: "Alt-3",
        preventDefault: true,
        run: () => Boolean(callbacksRef.current.onQuickAlternative?.(2, false)),
      },
      {
        key: "Shift-Alt-1",
        preventDefault: true,
        run: () => Boolean(callbacksRef.current.onQuickAlternative?.(0, true)),
      },
      {
        key: "Shift-Alt-2",
        preventDefault: true,
        run: () => Boolean(callbacksRef.current.onQuickAlternative?.(1, true)),
      },
      {
        key: "Shift-Alt-3",
        preventDefault: true,
        run: () => Boolean(callbacksRef.current.onQuickAlternative?.(2, true)),
      },
      {
        key: "Alt-0",
        preventDefault: true,
        run: () => Boolean(callbacksRef.current.onQuickDismissReview?.()),
      },
      {
        key: "F7",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onCycleReviewSpan?.(1);
          return true;
        },
      },
      {
        key: "Shift-F7",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onCycleReviewSpan?.(-1);
          return true;
        },
      },
      {
        key: "Tab",
        run: () => Boolean(callbacksRef.current.onAutocompleteKey?.("Tab")),
      },
      {
        key: "ArrowDown",
        run: () => Boolean(callbacksRef.current.onAutocompleteKey?.("ArrowDown")),
      },
      {
        key: "ArrowUp",
        run: () => Boolean(callbacksRef.current.onAutocompleteKey?.("ArrowUp")),
      },
      {
        key: "F8",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onNextFlagged();
          return true;
        },
      },
      {
        key: "Alt-ArrowUp",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onPrevLine?.();
          return true;
        },
      },
      {
        key: "Alt-ArrowDown",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onNextLine?.();
          return true;
        },
      },
      {
        key: "Alt-ArrowLeft",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onPrevLine?.();
          return true;
        },
      },
      {
        key: "Alt-ArrowRight",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onNextLine?.();
          return true;
        },
      },
      {
        key: "Escape",
        run: (view) => {
          if (callbacksRef.current.onAutocompleteKey?.("Escape")) return true;
          view.contentDOM.blur();
          return true;
        },
      },
    ]);

    const theme = EditorView.theme({
      "&": {
        border: "1px solid var(--border-strong)",
        borderRadius: "var(--radius-md)",
        backgroundColor: "var(--surface-input)",
        color: "var(--ink-primary)",
        fontSize: "var(--editor-font-size, 22px)",
        transition: "border-color 120ms ease, box-shadow 120ms ease",
      },
      "&.cm-focused": {
        outline: "none",
        borderColor: "var(--accent)",
        boxShadow: "0 0 0 3px var(--accent-soft)",
      },
      ".cm-content": {
        fontFamily: "var(--font-archival)",
        padding: "11px 14px",
        minHeight: "56px",
        caretColor: "var(--accent)",
      },
      ".cm-line": {
        lineHeight: "1.6",
      },
      ".cm-placeholder": {
        color: "var(--ink-muted)",
      },
      ".cm-selectionBackground, ::selection": {
        backgroundColor: "var(--accent-soft) !important",
      },
    });

    const state = EditorState.create({
      doc: value,
      extensions: [
        styleSpansField,
        reviewSpansField,
        customKeys,
        history(),
        keymap.of([...defaultKeymap, ...historyKeymap]),
        EditorView.lineWrapping,
        cmPlaceholder(placeholder),
        theme,
        EditorView.domEventHandlers({
          keydown(event, view) {
            if (event.altKey && !event.ctrlKey && !event.metaKey) {
              const code = event.code;
              if (code === "Digit1") {
                event.preventDefault();
                if (!callbacksRef.current.onQuickAlternative?.(0, event.shiftKey)) {
                  if (!event.shiftKey) callbacksRef.current.onPickOptical();
                }
                return true;
              }
              if (code === "Digit2") {
                event.preventDefault();
                if (!callbacksRef.current.onQuickAlternative?.(1, event.shiftKey)) {
                  if (!event.shiftKey) callbacksRef.current.onPickVlm();
                }
                return true;
              }
              if (code === "Digit3") {
                event.preventDefault();
                return Boolean(callbacksRef.current.onQuickAlternative?.(2, event.shiftKey));
              }
              if (code === "Digit0" && !event.shiftKey) {
                event.preventDefault();
                return Boolean(callbacksRef.current.onQuickDismissReview?.());
              }
              if (callbacksRef.current.autoUtn41 && !event.shiftKey) {
                const diacriticByCode: Record<string, string> = {
                  Quote: "\u0301",
                  Backquote: "\u0300",
                  Comma: "\u0486",
                  KeyT: "\u0483",
                  KeyP: "\u0487",
                  Digit6: "\u0311",
                };
                const mark = diacriticByCode[code];
                if (mark) {
                  event.preventDefault();
                  applySnippetToView(view, mark, true);
                  return true;
                }
              }
            }
            return false;
          },
          click(event) {
            const target = (event.target as HTMLElement | null)?.closest?.(
              "[data-review-idx]"
            ) as HTMLElement | null;
            if (!target) return false;
            const rawIdx = target.getAttribute("data-review-idx");
            const idx = rawIdx !== null ? Number.parseInt(rawIdx, 10) : Number.NaN;
            if (!Number.isFinite(idx) || idx < 0) return false;
            const rect = target.getBoundingClientRect();
            callbacksRef.current.onClickReviewSpan?.(idx, {
              left: rect.left,
              top: rect.top,
              bottom: rect.bottom,
            });
            return false;
          },
        }),
        EditorView.updateListener.of((update) => {
          if (update.docChanged && !suppressingExternalRef.current) {
            callbacksRef.current.onChange(update.state.doc.toString());
          }
          if ((update.selectionSet || update.docChanged) && !suppressingExternalRef.current) {
            callbacksRef.current.onCursorChange?.(update.state.selection.main.head);
          }
        }),
      ],
    });

    const view = new EditorView({
      state,
      parent: hostRef.current,
    });
    view.dispatch({
      effects: [
        setStyleSpansEffect.of(styles ?? []),
        setReviewSpansEffect.of({ spans: reviewSpans ?? [], showMinor: showMinorReviews }),
      ],
    });
    viewRef.current = view;

    return () => {
      view.destroy();
      viewRef.current = null;
    };
  }, [placeholder]);

  useEffect(() => {
    const view = viewRef.current;
    if (!view) return;
    const current = view.state.doc.toString();
    if (current !== value) {
      suppressingExternalRef.current = true;
      view.dispatch({
        changes: { from: 0, to: current.length, insert: value },
      });
      suppressingExternalRef.current = false;
    }
    view.dispatch({
      effects: [
        setStyleSpansEffect.of(styles ?? []),
        setReviewSpansEffect.of({ spans: reviewSpans ?? [], showMinor: showMinorReviews }),
      ],
    });
  }, [value, styles, reviewSpans, showMinorReviews]);

  useImperativeHandle(
    ref,
    () => ({
      insertText(snippet: string) {
        const view = viewRef.current;
        if (!view) return;
        applySnippetToView(view, snippet, false);
      },
      insertWithUtn41(snippet: string) {
        const view = viewRef.current;
        if (!view) return;
        applySnippetToView(view, snippet, true);
      },
      replaceRange(from: number, to: number, insert: string) {
        const view = viewRef.current;
        if (!view) return;
        const len = view.state.doc.length;
        const safeFrom = Math.max(0, Math.min(len, from));
        const safeTo = Math.max(safeFrom, Math.min(len, to));
        view.dispatch({
          changes: { from: safeFrom, to: safeTo, insert },
          selection: { anchor: safeFrom + insert.length },
        });
        view.focus();
      },
      setCursor(pos: number) {
        const view = viewRef.current;
        if (!view) return;
        const len = view.state.doc.length;
        const safePos = Math.max(0, Math.min(len, pos));
        view.dispatch({
          selection: { anchor: safePos },
          scrollIntoView: true,
        });
        view.focus();
      },
      focus() {
        viewRef.current?.focus();
      },
      getSelectionRange() {
        const view = viewRef.current;
        if (!view) return { from: 0, to: 0 };
        const { from, to } = view.state.selection.main;
        return { from, to };
      },
    }),
    []
  );

  return <div ref={hostRef} className="cm-line-host" />;
});
