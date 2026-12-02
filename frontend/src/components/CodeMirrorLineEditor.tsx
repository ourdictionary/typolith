import {
  defaultKeymap,
  history,
  historyKeymap,
} from "@codemirror/commands";
import { EditorState } from "@codemirror/state";
import { EditorView, keymap, placeholder as cmPlaceholder } from "@codemirror/view";
import { forwardRef, useEffect, useImperativeHandle, useRef } from "react";

export interface CodeMirrorLineEditorHandle {
  insertText: (snippet: string) => void;
  focus: () => void;
  getSelectionRange: () => { from: number; to: number };
}

interface CodeMirrorLineEditorProps {
  value: string;
  placeholder?: string;
  onChange: (nextValue: string) => void;
  onSave: () => void;
  onConfirmAndNext: () => void;
  onPickOptical: () => void;
  onPickVlm: () => void;
  onNextFlagged: () => void;
  onPrevLine?: () => void;
  onNextLine?: () => void;
}

export const CodeMirrorLineEditor = forwardRef<
  CodeMirrorLineEditorHandle,
  CodeMirrorLineEditorProps
>(function CodeMirrorLineEditor(
  {
    value,
    placeholder = "Unicode transcription...",
    onChange,
    onSave,
    onConfirmAndNext,
    onPickOptical,
    onPickVlm,
    onNextFlagged,
    onPrevLine,
    onNextLine,
  },
  ref
) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const viewRef = useRef<EditorView | null>(null);
  const suppressingExternalRef = useRef(false);

  const callbacksRef = useRef({
    onChange,
    onSave,
    onConfirmAndNext,
    onPickOptical,
    onPickVlm,
    onNextFlagged,
    onPrevLine,
    onNextLine,
  });
  callbacksRef.current = {
    onChange,
    onSave,
    onConfirmAndNext,
    onPickOptical,
    onPickVlm,
    onNextFlagged,
    onPrevLine,
    onNextLine,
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
        key: "Alt-1",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onPickOptical();
          return true;
        },
      },
      {
        key: "Alt-2",
        preventDefault: true,
        run: () => {
          callbacksRef.current.onPickVlm();
          return true;
        },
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
        customKeys,
        history(),
        keymap.of([...defaultKeymap, ...historyKeymap]),
        EditorView.lineWrapping,
        cmPlaceholder(placeholder),
        theme,
        EditorView.updateListener.of((update) => {
          if (update.docChanged && !suppressingExternalRef.current) {
            callbacksRef.current.onChange(update.state.doc.toString());
          }
        }),
      ],
    });

    const view = new EditorView({
      state,
      parent: hostRef.current,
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
  }, [value]);

  useImperativeHandle(
    ref,
    () => ({
      insertText(snippet: string) {
        const view = viewRef.current;
        if (!view) return;
        const { from, to } = view.state.selection.main;
        view.dispatch({
          changes: { from, to, insert: snippet },
          selection: { anchor: from + snippet.length },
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
